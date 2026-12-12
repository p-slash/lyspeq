#include <unordered_map>
#include <sys/resource.h>

#include <gsl/gsl_errno.h>

#include "qu3d/optimal_qu3d.hpp"
#include "qu3d/cosmology_3d.hpp"

#include "core/global_numbers.hpp"
#include "core/mpi_manager.hpp"
#include "core/progress.hpp"
#include "mathtools/stats.hpp"
#include <gsl/gsl_integration.h>
#include "io/logger.hpp"

namespace specifics {
    double MIN_RA = 0, MAX_RA = 0, MIN_DEC = 0, MAX_DEC = 0;
    double MIN_KPERP = 0, MIN_KZ = 0;
}

const double deg2rad = MY_PI / 180.0, rad2deg = 1.0 / deg2rad;
// Assume 2-4 threads will not encounter race conditions
int RINTERP_NTHREADS = 3;


#define KMAX_EDGE bins::KBAND_EDGES[bins::NUMBER_OF_K_BANDS]

/* Timing map */
std::unordered_map<std::string, std::pair<int, double>> timings{
    {"rInterp", std::make_pair(0, 0.0)}, {"interp", std::make_pair(0, 0.0)},
    {"CGD", std::make_pair(0, 0.0)}, {"mDeriv", std::make_pair(0, 0.0)},
    {"mDerivBD", std::make_pair(0, 0.0)},
    {"mCov", std::make_pair(0, 0.0)}, {"PPcomp", std::make_pair(0, 0.0)},
    {"GenGauss", std::make_pair(0, 0.0)}, {"mIpH", std::make_pair(0, 0.0)},
    {"cgdIpH", std::make_pair(0, 0.0)}, {"Marg", std::make_pair(0, 0.0)}
};

/* Internal variables */
/* Peak resident set size of this process in MB. */
double peakRssMB() {
    struct rusage usage;
    getrusage(RUSAGE_SELF, &usage);
    #ifdef __APPLE__
    return usage.ru_maxrss / (1024.0 * 1024.0);  // bytes
    #else
    return usage.ru_maxrss / 1024.0;  // kilobytes
    #endif
}

const fidcosmo::FlatLCDM *cosmo;
std::unique_ptr<fidcosmo::ArinyoP3DModel> p3d_model;
std::unique_ptr<ioh::ContMargFile> ioh::continuumMargFileHandler;

bool verbose = true, CONT_MARG_ENABLED = false;
constexpr bool INPLACE_FFT = true;

// Binning functions for Pell(k)
namespace bins {
    int NUMBER_OF_MULTIPOLES = 0, NUMBER_OF_P_BANDS = 0, N_KNPELL = 0;
    double DK_BIN = 0;
    bool BINNING_IS_TOPHAT = true, USE_PP_DERIVATIVES = false;
    std::function<void(double, double, double, double*)> pellBinningFunction;
    std::function<double(int, double)> getBinWeight;
    inline double knpower(double k) {
        return N_KNPELL == 0 ? 1.0 : fast_pow(k, N_KNPELL);
    }

    // The following binning functions assume you have checked for boundary!
    void _tophat_binning(double val, double kt, double mu, double *output) {
        int ik = (kt - KBAND_EDGES[0]) / DK_BIN;

        val /= knpower(kt);
        for (int ell = 0; ell < NUMBER_OF_MULTIPOLES; ++ell)
            output[ik + ell * NUMBER_OF_K_BANDS] += val * legendre(2 * ell, mu);
    }

    void _triangular_binning(double val, double kt, double mu, double *output) {
        int ik, ik2;
        double bin1_weight, bin2_weight;

        ik = (kt - KBAND_EDGES[0]) / DK_BIN;

        if (kt > KBAND_CENTERS[ik])
            ik2 = std::min(NUMBER_OF_K_BANDS - 1, ik + 1);
        else
            ik2 = std::max(0, ik - 1);

        bin2_weight = fabs(kt - KBAND_CENTERS[ik]) / DK_BIN;
        bin1_weight = 1.0 - bin2_weight;

        val /= knpower(kt);
        for (int ell = 0; ell < NUMBER_OF_MULTIPOLES; ++ell) {
            double val_ellmu = val * legendre(2 * ell, mu);
            output[ik  + ell * NUMBER_OF_K_BANDS] += val_ellmu * bin1_weight;
            output[ik2 + ell * NUMBER_OF_K_BANDS] += val_ellmu * bin2_weight;
        }
    }

    inline void _tophat_binning_k(double val, double kt, double *output) {
        int ik = (kt - KBAND_EDGES[0]) / DK_BIN;
        output[ik] += val / knpower(kt);
    }

    inline void _triangular_binning_k(double val, double kt, double *output) {
        int ik = (kt - KBAND_EDGES[0]) / DK_BIN, ik2;
        if (kt > KBAND_CENTERS[ik])
            ik2 = std::min(NUMBER_OF_K_BANDS - 1, ik + 1);
        else
            ik2 = std::max(0, ik - 1);

        double bin2_weight = fabs(kt - KBAND_CENTERS[ik]) / DK_BIN;
        val /= knpower(kt);
        output[ik]  += val * (1.0 - bin2_weight);
        output[ik2] += val * bin2_weight;
    }

    double _tophat_binweight(int ik, double kt) {
        const double kcenter = KBAND_CENTERS[ik];
        double t = fabs(kt - kcenter);
        if (t < (DK_BIN / 2))
            return 1.0 / knpower(kt);

        return 0.0;
    }

    double _triangular_binweight(int ik, double kt) {
        const double kcenter = KBAND_CENTERS[ik];
        double iknpower = 1.0 / knpower(kt);
        bool is_last_k_bin = ik == (NUMBER_OF_K_BANDS - 1),
             is_first_k_bin = ik == 0;

        if (is_last_k_bin && (kt > kcenter))
            return iknpower;
        else if (is_first_k_bin && (kt < kcenter))
            return iknpower;
        else
            return iknpower * (1.0 - fabs(kt - kcenter) / DK_BIN);
    }

    std::vector<std::vector<double>> getBinKnots();

    void setBinningFunctions(int j, int m_pellkm) {
        BINNING_IS_TOPHAT = j == 0;
        N_KNPELL = m_pellkm;
        LOG::LOGGER.STD("Setting Pell(k) binning function to %s. "
                        "Estimating k^%d Pell(k).\n",
                        BINNING_IS_TOPHAT ? "tophat" : "triangular", N_KNPELL);
        if (BINNING_IS_TOPHAT) {
            pellBinningFunction = _tophat_binning;
            getBinWeight = _tophat_binweight;
        }
        else {
            pellBinningFunction = _triangular_binning;
            getBinWeight = _triangular_binweight;
        }
        if (USE_PP_DERIVATIVES) {
            /* Short/long split mirrors the covariance: the PP table
               carries W(k) (1 - exp(-k^2 R_L^2)) (compact in r, like xi_S),
               the mesh carries W(k) exp(-k^2 R_L^2). */
            const double rl = p3d_model->getLongScale();
            LOG::LOGGER.STD("Caching short-range PP derivatives for %d "
                            "multipoles and %d k-bands (R_L = %.2f).\n",
                            NUMBER_OF_MULTIPOLES, NUMBER_OF_K_BANDS, rl);
            auto shortKernel = [rl](int ik, double k) {
                double x = k * rl;
                return getBinWeight(ik, k) * (-std::expm1(-x * x));
            };
            p3d_model->setupDerivTable(
                NUMBER_OF_MULTIPOLES, shortKernel, getBinKnots());
        }
    }

    void getKBinMinMax(int ik, double &kmin, double &kmax) {
        if (BINNING_IS_TOPHAT) {
            kmin = KBAND_EDGES[ik];
            kmax = KBAND_EDGES[ik + 1];
        }
        else {
            kmin = std::max(KBAND_CENTERS[ik] - DK_BIN, KBAND_EDGES[0]);
            kmax = std::min(KBAND_CENTERS[ik] + DK_BIN, KMAX_EDGE);
        }
    }

    /* Support of each band kernel split where getBinWeight is not smooth:
       tophat {kmin, kmax}; triangular {kmin, kcenter, kmax}. */
    std::vector<std::vector<double>> getBinKnots() {
        std::vector<std::vector<double>> knots(NUMBER_OF_K_BANDS);
        for (int ik = 0; ik < NUMBER_OF_K_BANDS; ++ik) {
            double kmin, kmax;
            getKBinMinMax(ik, kmin, kmax);
            if (BINNING_IS_TOPHAT)
                knots[ik] = {kmin, kmax};
            else
                knots[ik] = {kmin, KBAND_CENTERS[ik], kmax};
        }
        return knots;
    }
}


#ifdef DEBUG
void CHECK_ISNAN(double *mat, int size, std::string msg) {
    if (std::any_of(mat, mat + size, [](double x) { return std::isnan(x); }))
        throw std::runtime_error(std::string("NAN in ") + msg);
    // std::string line = std::string("No nans in ") + msg + '\n';
    // DEBUG_LOG(line.c_str());
}


void logCosmoDist() {
    DEBUG_LOG("getComovingDist:");
    for (int i = 0; i < 10; ++i) {
        double z1 = 2.95 + i * 0.2;
        DEBUG_LOG(" chi(%.3f) = %.3f", z1 - 1, cosmo->getComovingDist(z1));
    }
    DEBUG_LOG("\n");
}


void logCosmoHubble() {
    DEBUG_LOG("getHubble:");
    for (int i = 0; i < 10; ++i) {
        double z1 = 2.95 + i * 0.2;
        DEBUG_LOG(" H(%.3f) = %.3f", z1 - 1, cosmo->getHubble(z1));
    }
    DEBUG_LOG("\n");
}


void logPmodel() {
    DEBUG_LOG("P3dModel:");
    const double kz = 0.01;
    for (int i = 0; i < 10; ++i) {
        double k = 0.02 + i * 0.02;
        DEBUG_LOG(
            " P3d(kperp=%.2f, kz=%.2f) = %.2f",
            k, kz, p3d_model->interp2d_pL.evaluate(k, kz));
    }
    DEBUG_LOG("\n");
    DEBUG_LOG("VarLss: %.5e\n", p3d_model->getVarLss());
}
#else
#define CHECK_ISNAN(X, Y, Z)
void logCosmoDist() {};
void logCosmoHubble() {};
void logPmodel() {};
#endif


void logTimings() {
    LOG::LOGGER.STD("Total time statistics:\n");
    for (const auto &[key, value] : timings)
        LOG::LOGGER.STD(
            "%s: %.2e mins / %d calls\n",
            key.c_str(), value.second, value.first);
    LOG::LOGGER.STD("Peak RSS: %.0f MB\n", peakRssMB());
}


inline bool hasConverged(
        double norm, double base, double tolerance, double drate=0
) {
    double rel_norm = norm / base;

    if (verbose)
        LOG::LOGGER.STD(
            "    Current ||r|| / ||b|| = %.3e / %.3e = %.3e. "
            "Conjugate Gradient converges when this is < %.2e\n",
            norm, base, rel_norm, tolerance);

    if (verbose && drate > 0)
        LOG::LOGGER.STD("    Smoothed descent rate is %.3f.\n", drate);

    return (norm < 1e-2 * tolerance) || (rel_norm < tolerance);
}


void _rotateToCentroid(std::vector<std::unique_ptr<CosmicQuasar>> &quasars) {
    double u[] = {0, 0, 0};
    Vec3 mean_vec;

    #pragma omp parallel for num_threads(8) reduction(+:u[:3])
    for (const auto &qso : quasars)
        for (int axis = 0; axis < 3; ++axis)
            u[axis] += qso->vec.r[axis];

    for (int axis = 0; axis < 3; ++axis)
        u[axis] /= quasars.size();

    mean_vec.setVector(u);

    LOG::LOGGER.STD(
        "Rotating to the central pointing (theta(dec): %.4f (%.4f), phi: %.4f) deg\n",
        mean_vec.theta * rad2deg, 90.0 - mean_vec.theta * rad2deg, mean_vec.phi * rad2deg);

    const auto rot_mat = Vec3::getRotationMatrix(mean_vec);
    #pragma omp parallel for num_threads(8)
    for (auto &qso : quasars)
        #ifdef USE_SPHERICAL_DIST
        qso->vec.rotate(rot_mat);
        #else
        qso->vec.setAngles(qso->vec.theta - mean_vec.theta, qso->vec.phi - mean_vec.phi);
        #endif
}


double _setCosmologicalCoordinates(
    std::vector<std::unique_ptr<CosmicQuasar>> &quasars
) {
    double sum_chi_weights = 0, sum_weights = 0;

    #pragma omp parallel for num_threads(8) reduction(+:sum_chi_weights, sum_weights)
    for (const auto &qso : quasars)
        qso->getSumRadialDistance(cosmo, sum_chi_weights, sum_weights);

    sum_chi_weights /= sum_weights;

    LOG::LOGGER.STD("Effective radial distance is %.3f Mpc/h.\n", sum_chi_weights);
    if (p3d_model->growth_off)
        LOG::LOGGER.STD("Note that redshift evolution is turned OFF.\n");

    #pragma omp parallel for num_threads(8)
    for (auto &qso : quasars)
        qso->setComovingDistances(p3d_model.get(), sum_chi_weights);

    return sum_chi_weights;
}

void _setSpectroMeanParams(
        const std::vector<std::unique_ptr<CosmicQuasar>> &quasars
) {
    double mean_sigma = 0, mean_delta_r = 0;
    for (const auto &qso : quasars) {
        double sigma, delta_r;
        qso->getSpectroWindowParams(cosmo, sigma, delta_r);
        mean_sigma += sigma;
        mean_delta_r += delta_r;
    }

    mean_sigma /= quasars.size();
    mean_delta_r /= quasars.size();

    LOG::LOGGER.STD(
        "Mean spectro window params: s=%.2f Mpc/h and Delta r=%.2f Mpc/h.\n",
        mean_sigma, mean_delta_r);
    p3d_model->setSpectroParams(mean_sigma, mean_delta_r);
    if (p3d_model->spectro_off)
        LOG::LOGGER.STD("Note that spectrograph correction is turned OFF.\n");
}


void Qu3DEstimator::_readOneDeltaFile(const std::string &fname) {
    qio::PiccaFile pFile(fname);
    int number_of_spectra = pFile.getNumberSpectra();
    std::vector<std::unique_ptr<CosmicQuasar>> local_quasars;
    local_quasars.reserve(number_of_spectra);

    for (int i = 0; i < number_of_spectra; ++i) {
        try {
            local_quasars.push_back(
                std::make_unique<CosmicQuasar>(&pFile, i + 1));
        } catch (std::exception& e) {
            #ifdef VERBOSE
            std::ostringstream fpath;
            fpath << fname << '[' << i + 1 << ']';
            LOG::LOGGER.ERR(
                "%s. Filename %s.\n", e.what(), fpath.str().c_str());
            #endif
        }
    }

    pFile.closeFile();

    if (local_quasars.empty())
        return;

    #pragma omp critical
    {
        quasars.reserve(quasars.size() + local_quasars.size());
        std::move(std::begin(local_quasars), std::end(local_quasars),
                  std::back_inserter(quasars));
    }
}


void Qu3DEstimator::_readQSOFiles(
        const std::string &flist, const std::string &findir
) {
    double t1 = mytime::timer.getTime(), t2 = 0;
    std::vector<std::string> filepaths;

    LOG::LOGGER.STD("Read delta files.\n");
    qio::PiccaFile::use_cache = false;

    int number_of_files = ioh::readList(flist.c_str(), filepaths);

    std::vector<long> targetid_to_remove;
    std::string fname_t2ig = config.get("Targetids2Ignore");
    if (!fname_t2ig.empty()) {
        ioh::readList(fname_t2ig.c_str(), targetid_to_remove, false);
        LOG::LOGGER.STD("Reading TARGETIDs to remove. There are %zu items.\n",
                        targetid_to_remove.size());
    }

    if (mympi::total_pes > 1) {
        int nrot = mympi::this_pe * number_of_files / mympi::total_pes;
        std::rotate(filepaths.begin(), filepaths.begin() + nrot,
                    filepaths.end());
    }

    #pragma omp parallel for num_threads(8)
    for (auto &fq : filepaths) {
        fq.insert(0, findir);  // Add parent directory to file path
        _readOneDeltaFile(fq);
    }

    if (quasars.empty())
        throw std::runtime_error("No spectrum in queue. Check files & redshift range.");

    if (!targetid_to_remove.empty()) {
        int nerased = std::erase_if(quasars, [&targetid_to_remove](auto &qso) {
            long id = qso->qFile->id;
            auto it = std::find(
                targetid_to_remove.cbegin(), targetid_to_remove.cend(), id);
            return it != targetid_to_remove.cend();
        });
        LOG::LOGGER.STD("Removed %d quasars using TARGETID list.\n", nerased);
    }

    _rotateToCentroid(quasars);
    effective_chi = _setCosmologicalCoordinates(quasars);
    _setSpectroMeanParams(quasars);

    t2 = mytime::timer.getTime();

    int max_qN = 0;
    #pragma omp parallel for reduction(+:num_all_pixels) reduction(max:max_qN)
    for (auto &qso : quasars) {
        // Dropping pixels with ivar=0 after setting spectro parameters may
        // help with better estimation of spectro window parameters. Also,
        // these pixels do not contribute to the signal and may cause numerical
        // issues in some cases.
        if (!test_gaussian_field)
            qso->dropIvar0Pixels();
        num_all_pixels += qso->N;
        max_qN = std::max(qso->N, max_qN);
    }

    CosmicQuasar::allocCcov(max_qN * max_qN);
    CosmicQuasar::allocRrmat(max_qN * max_qN);

    LOG::LOGGER.STD(
        "There are %d quasars and %ld number of pixels. "
        "Reading QSO files took %.2f m.\n",
        quasars.size(), num_all_pixels, t2 - t1);
}


void Qu3DEstimator::_calculateBoxDimensions(float L[3], float xyz0[3]) {
    float lxmin = 1e15, lymin = 1e15, lzmin = 1e15,
          lxmax = -1e15, lymax = -1e15, lzmax = -1e15;

    #pragma omp parallel for reduction(min:lxmin, lymin, lzmin) \
                             reduction(max:lxmax, lymax, lzmax)
    for (auto it = quasars.cbegin(); it != quasars.cend(); ++it) {
        const CosmicQuasar *qso = it->get();        
        lxmin = std::min(lxmin, std::min(qso->r[0], qso->r[3 * qso->N - 3]));
        lxmax = std::max(lxmax, std::max(qso->r[0], qso->r[3 * qso->N - 3]));

        lymin = std::min(lymin, std::min(qso->r[1], qso->r[3 * qso->N - 2]));
        lymax = std::max(lymax, std::max(qso->r[1], qso->r[3 * qso->N - 2]));

        lzmin = std::min(lzmin, std::min(qso->r[2], qso->r[3 * qso->N - 1]));
        lzmax = std::max(lzmax, std::max(qso->r[2], qso->r[3 * qso->N - 1]));
    }

    L[0] = lxmax - lxmin;
    L[1] = lymax - lymin;
    L[2] = lzmax - lzmin;
    xyz0[0] = lxmin;
    xyz0[1] = lymin;
    xyz0[2] = lzmin;
}


void Qu3DEstimator::_setupMesh(double radius, double minboxlength) {
    double t1 = mytime::timer.getTime(), t2 = 0, extra_l = 0;

    _calculateBoxDimensions(mesh.length, mesh.xyz0);
    LOG::LOGGER.STD(
        "Initial box dimensions are as follows: "
        "L = (%.0f, %.0f, %.0f) Mpc/h, XYZ0 = (%.0f, %.0f, %.0f) Mpc/h.\n",
        mesh.length[0], mesh.length[1], mesh.length[2],
        mesh.xyz0[0], mesh.xyz0[1], mesh.xyz0[2]);

    mesh.ngrid[0] = config.getInteger("NGRID_X");
    mesh.ngrid[1] = config.getInteger("NGRID_Y");
    mesh.ngrid[2] = config.getInteger("NGRID_Z");

    auto padMesh = [this](double dL, int a) {
        mesh.length[a] += dL;
        mesh.xyz0[a] -= dL / 2.0;
    };

    double dx = mesh.length[0] / mesh.ngrid[0],
           dy = mesh.length[1] / mesh.ngrid[1],
           dz = mesh.length[2] / mesh.ngrid[2];

    #ifdef USE_SPHERICAL_DIST
    if (true) {
    #else
    double delta_rad = specifics::MAX_RA - specifics::MIN_RA - 2 * MY_PI;
    if (fabs(delta_rad) > (2 * MY_PI * DOUBLE_EPSILON)) {
    #endif
        mesh.disablePeriodicityX();
        padMesh(std::max(10.0 * dx, minboxlength - mesh.length[0]), 0);
    }

    padMesh(std::max(10.0 * dy, minboxlength - mesh.length[1]), 1);
    padMesh(std::max(10.0 * dz, minboxlength - mesh.length[2]), 2);
    dx = mesh.length[0] / mesh.ngrid[0];
    dy = mesh.length[1] / mesh.ngrid[1];

    double dyl = dx - dy;
    if (dyl > 0) {
        dyl *= mesh.ngrid[1];
        padMesh(dyl, 1);
    }
    else {
        dyl = fabs(dyl) * mesh.ngrid[0];
        padMesh(dyl, 0);
    }

    if (config.getInteger("MatchCellSizeOfZToXY") > 0) {
        dx = mesh.length[0] / mesh.ngrid[0];
        dy = mesh.length[1] / mesh.ngrid[1];
        dz = mesh.length[2] / mesh.ngrid[2];
        double dzl = (dx + dy) / 2 - dz;

        if (dzl > 0) {
            dzl *= mesh.ngrid[2];
            LOG::LOGGER.STD(
                "Automatically padding z axis to match cell length in x & y "
                "directions by %.3f /h.\n", dzl);
            padMesh(dzl, 2);
        }
    }
    
    LOG::LOGGER.STD(
        "Final box dimensions are as follows: "
        "L = (%.0f, %.0f, %.0f) Mpc/h, XYZ0 = (%.0f, %.0f, %.0f) Mpc/h.\n",
        mesh.length[0], mesh.length[1], mesh.length[2],
        mesh.xyz0[0], mesh.xyz0[1], mesh.xyz0[2]);

    mesh.construct(INPLACE_FFT);

    LOG::LOGGER.STD("Mesh cell dimensions are as follows: "
                    "dx = (%.3f, %.3f, %.3f) Mpc/h.\n",
                    mesh.dx[0], mesh.dx[1], mesh.dx[2]);
    bool kNyquist_ok = true;
    for (int a = 0; a < 3; ++a) {
        double kNyquist = 0.75 * MY_PI / mesh.dx[a];
        if (kNyquist < KMAX_EDGE) {
            LOG::LOGGER.STD(
                "0.75 Nyquist frequency (%.3f) < KMAX_EDGE (%.3f) in %c-axis. "
                "Increase NGRID_%c or decrease KMAX_EDGE.\n",
                kNyquist, KMAX_EDGE, 'x' + a, 'X' + a);
            kNyquist_ok = false;
        }
    }
    if (!kNyquist_ok)
        throw std::runtime_error("Nyquist frequency is below KMAX_EDGE.");

    // Shift coordinates of quasars
    LOG::LOGGER.STD("Shifting quasar locations to center the mesh.\n");
    #pragma omp parallel for
    for (auto &qso : quasars) {
        for (int i = 0; i < qso->N; ++i) {
            qso->r[0 + 3 * i] -= mesh.xyz0[0];
            qso->r[1 + 3 * i] -= mesh.xyz0[1];
            qso->r[2 + 3 * i] -= mesh.xyz0[2];
        }
    }

    t2 = mytime::timer.getTime();
    LOG::LOGGER.STD("Mesh construct took %.2f m.\n", t2 - t1);
}


void Qu3DEstimator::_constructMap() {
    double t1 = mytime::timer.getTime(), t2 = 0;

    #pragma omp parallel for
    for (auto &qso : quasars)
        qso->findGridPoints(mesh);

    t2 = mytime::timer.getTime();
    LOG::LOGGER.STD("findGridPoints took %.2f m.\n", t2 - t1);

    LOG::LOGGER.STD("Sorting quasars by mininum NGP index.\n");
    std::sort(
        quasars.begin(), quasars.end(), [](const auto &q1, const auto &q2) {
            if (q1->min_x_idx == q2->min_x_idx)
                return q1->qFile->id < q2->qFile->id;

            return q1->min_x_idx < q2->min_x_idx; }
    );

    t1 = mytime::timer.getTime();
    LOG::LOGGER.STD("Sorting took %.2f m. Peak RSS: %.0f MB.\n",
                    t1 - t2, peakRssMB());
}


void Qu3DEstimator::_findNeighbors() {
    /* Assumes radius is multiplied by factor. Finds, for each quasar, the
       quasars with a lower TARGETID that have at least one pixel pair
       closer than radius. Each pair is stored once.

       1. Bucket sightline directions on a sky grid. Two pixels at chi1, chi2
          separated by angle theta satisfy r >= 2 chi_min sin(theta / 2), so
          only directions with chord <= radius / chi_min can be neighbours
          (equirectangular: angular separation <= radius / radial).
       2. Exact pixel-pair test with early exit (CosmicQuasar::isNeighbor). */
    /* This is only called on the root process */
    assert (mympi::this_pe == 0);
    double t1 = mytime::timer.getTime(), t2 = 0;
    const double radius2 = radius * radius;
    const int nq = quasars.size();

    std::vector<std::array<double, 3>> pts(nq);
    double chi_min = std::numeric_limits<double>::max();
    #pragma omp parallel for reduction(min:chi_min)
    for (int i = 0; i < nq; ++i) {
        const CosmicQuasar *qso = quasars[i].get();
        chi_min = std::min(chi_min, static_cast<double>(qso->chi[0]));
        #ifdef USE_SPHERICAL_DIST
        pts[i] = {qso->vec.r[0], qso->vec.r[1], qso->vec.r[2]};
        #else
        pts[i] = {qso->vec.phi, qso->vec.theta, 0};
        #endif
    }

    #ifdef USE_SPHERICAL_DIST
    const double cell_size = radius / chi_min;
    #else
    const double cell_size = radius / effective_chi;
    #endif
    nbrsearch::SkyGrid grid(pts, cell_size);

    t2 = mytime::timer.getTime();
    LOG::LOGGER.STD("  Sky grid with %zu cells (cell size %.3e) took %.2f m.\n",
                    grid.numCells(), cell_size, t2 - t1);

    size_t num_candidates = 0, num_pairs = 0;
    #pragma omp parallel for schedule(dynamic, 4) \
                             reduction(+:num_candidates, num_pairs)
    for (int i = 0; i < nq; ++i) {
        CosmicQuasar *qso = quasars[i].get();
        const long id = qso->qFile->id;
        std::vector<const CosmicQuasar*> nbrs;

        grid.forEachNear(pts[i], [&](int j) {
            const CosmicQuasar *q = quasars[j].get();
            if (q->qFile->id >= id)  return;
            ++num_candidates;
            if (qso->isNeighbor(q, radius2, effective_chi))
                nbrs.push_back(q);
        });

        std::sort(nbrs.begin(), nbrs.end(), CompareCosmicQuasarPtr<CosmicQuasar>());
        nbrs.shrink_to_fit();
        num_pairs += nbrs.size();
        qso->neighbors = std::move(nbrs);
    }

    double mean_num_neighbors = double(num_pairs) / nq;
    double t3 = mytime::timer.getTime();
    LOG::LOGGER.STD(
        "  Tested %zu candidate pairs, kept %zu (%.1f%%) in %.2f m.\n",
        num_candidates, num_pairs,
        100.0 * num_pairs / std::max<size_t>(num_candidates, 1), t3 - t2);
    LOG::LOGGER.STD(
        "_findNeighbors took %.2f m. Average number of neighbors: %.3f. "
        "Peak RSS: %.0f MB.\n", t3 - t1, mean_num_neighbors, peakRssMB());

    if (mean_num_neighbors == 0)
        throw std::runtime_error("No neighbors detected even though PP is enabled.");

    _saveNeighbors();
}


void Qu3DEstimator::_saveNeighbors() {
    /* This is only called on the root process */
    assert (mympi::this_pe == 0);

    int status = 0;

    std::string out_fname = "!" + process::FNAME_BASE + "-quasar-neighbors.fits";
    auto fitsfile_ptr = ioh::create_unique_fitsfile_ptr(out_fname);
    fitsfile *fits_file = fitsfile_ptr.get();

    /* define the name, datatype, and physical units for columns */
    int ncolumns = 2;
    #pragma GCC diagnostic push
    #pragma GCC diagnostic ignored "-Wwrite-strings"
    char *column_names[] = {"TARGETID", "NEIGHBORS"};
    char *column_types[] = {"1K", "1PK"};
    char *column_units[] = { "", ""};
    #pragma GCC diagnostic pop

    fits_create_tbl(fits_file, BINARY_TBL, quasars.size(), ncolumns,
                    column_names, column_types, column_units, "NEIGHBORS",
                    &status);
    ioh::checkFitsStatus(status);

    // fits_write_key(
    //     fits_file, TDOUBLE, "RA", &qso->angles[0], nullptr, &status);
    // fits_write_key(
    //     fits_file, TDOUBLE, "DEC", &qso->angles[1], nullptr, &status);
    // fits_write_key(
    //     fits_file, TDOUBLE, "MEAN_SNR", &qso->qFile->snr, nullptr, &status);
    // fits_write_key(fits_file, TINT, "NUM_NEIG", &nmbrs, nullptr, &status);

    int irow = 1;
    for (const auto &qso : quasars) {
        int n = qso->neighbors.size(), i = 0;
        if (n == 0)
            continue;
        auto nbrs = std::make_unique<long[]>(n);
        for (const CosmicQuasar* q : qso->neighbors) {
            nbrs[i] = q->qFile->id;  ++i;
        }
        fits_write_col(fits_file, TLONGLONG, 1, irow, 1, 1, &qso->qFile->id, &status);
        fits_write_col(fits_file, TLONGLONG, 2, irow, 1, n, nbrs.get(), &status);
        ioh::checkFitsStatus(status);
        ++irow;
    }

    LOG::LOGGER.STD("Neighbors cache saved as %s\n", out_fname.c_str());
}

void Qu3DEstimator::_readNeighbors(const std::string &neighbors_file) {
    double t1 = mytime::timer.getTime(), t2 = 0;
    int status = 0, hdutype;
    fitsfile *fits_file = nullptr;
    long nrows;

    std::unordered_map<long, const CosmicQuasar*> targetid_pointer_map;
    std::unordered_map<long, std::vector<long>> targetid_neighbors_map;
    for (const auto &qso : quasars)
        targetid_pointer_map[qso->qFile->id] = qso.get();

    #pragma GCC diagnostic push
    #pragma GCC diagnostic ignored "-Wwrite-strings"
    fits_open_extlist(&fits_file, neighbors_file.c_str(), READONLY,
                     "NEIGHBORS", &hdutype, &status);
    #pragma GCC diagnostic pop

    ioh::checkFitsStatus(status);
    if (hdutype != BINARY_TBL)
        throw std::runtime_error("HDU type is not BINARY!");

    fits_get_num_rows(fits_file, &nrows, &status);
    for (long i = 1; i <= nrows; ++i) {
        long nelem = 0, offset, targetid;
        fits_read_col(fits_file, TLONGLONG, 1, i, 1, 1,
                      nullptr, &targetid, nullptr, &status);
        fits_read_descript(fits_file, 2, i, &nelem, &offset, &status);
        // printf("targetid, nelem, offset: %ld, %ld, %ld\n",
        //        targetid, nelem, offset);
        if (nelem == 0)  continue;

        targetid_neighbors_map[targetid].resize(nelem);
        fits_read_col(fits_file, TLONGLONG, 2, i, 1, nelem,
                      nullptr, targetid_neighbors_map[targetid].data(),
                      nullptr, &status);
    }
    fits_close_file(fits_file, &status);
    ioh::checkFitsStatus(status);

    double mean_num_neighbors = 0;
    size_t num_missing = 0;
    for (auto &qso : quasars) {
        auto &nbrs = qso->neighbors;
        nbrs.clear();
        for (const long &t : targetid_neighbors_map[qso->qFile->id]) {
            auto it = targetid_pointer_map.find(t);
            if (it == targetid_pointer_map.end()) { ++num_missing;  continue; }
            nbrs.push_back(it->second);
        }
        std::sort(nbrs.begin(), nbrs.end(), CompareCosmicQuasarPtr<CosmicQuasar>());
        nbrs.erase(std::unique(nbrs.begin(), nbrs.end()), nbrs.end());
        nbrs.shrink_to_fit();
        mean_num_neighbors += nbrs.size();
    }

    if (num_missing > 0)
        LOG::LOGGER.STD("WARNING: %zu neighbors in the cache are not among the "
                        "loaded quasars and were skipped.\n", num_missing);

    mean_num_neighbors /= quasars.size();
    t2 = mytime::timer.getTime();
    LOG::LOGGER.STD(
        "_readNeighbors took %.2f m. Average number of neighbors: %.3f\n",
        t2 - t1, mean_num_neighbors);
}


void Qu3DEstimator::_createRmatFiles(const std::string &prefix) {
    double t1 = mytime::timer.getTime(), t2 = 0;
    LOG::LOGGER.STD("Calculating R_D matrices for continuum marginalization. ");
    ioh::continuumMargFileHandler = std::make_unique<ioh::ContMargFile>(
            process::TMP_FOLDER, prefix);

    std::vector<int> q_fidx;
    std::vector<long> q_ids;
    size_t nquasars = quasars.size();

    if (mympi::this_pe == 0) {
        ioh::continuumMargFileHandler->openAllWriters();

        #pragma omp parallel for schedule(static, 8)
        for (auto &qso : quasars)
            qso->constructMarginalization(specifics::CONT_LOGLAM_MARG_ORDER);

        ioh::continuumMargFileHandler->closeAllWriters();

        q_fidx.reserve(nquasars);  q_ids.reserve(nquasars);
        for (auto it = quasars.cbegin(); it != quasars.cend(); ++it) {
            q_fidx.push_back((*it)->fidx);  q_ids.push_back((*it)->qFile->id);
        }
    }
    else {
        q_fidx.resize(nquasars);  q_ids.resize(nquasars);
    }

    mympi::barrier();
    mympi::bcast(q_fidx.data(), nquasars);
    mympi::bcast(q_ids.data(), nquasars);
    for (size_t i = 0; i < nquasars; ++i) {
        if (quasars[i]->qFile->id != q_ids[i])
            LOG::LOGGER.ERR("Quasars do no align!!!\n");
        quasars[i]->fidx = q_fidx[i];
    }

    ioh::continuumMargFileHandler->openAllReaders();
    t2 = mytime::timer.getTime();
    LOG::LOGGER.STD("It took %.2f m.\n", t2 - t1);
}


void Qu3DEstimator::_openResultsFile() {
    result_file = std::make_unique<ioh::Qu3dFile>(
        process::FNAME_BASE, mympi::this_pe);

    p3d_model->write(result_file.get());

    double *k_grid = raw_power.get(),
           *pfid_grid = raw_bias.get();

    for (int imu = 0; imu < bins::NUMBER_OF_MULTIPOLES; ++imu) {
        for (int ik = 0; ik < bins::NUMBER_OF_K_BANDS; ++ik) {
            size_t i = ik + bins::NUMBER_OF_K_BANDS * imu;
            k_grid[i] = bins::KBAND_CENTERS[ik];
            pfid_grid[i] = p3d_model->evalP3dL(k_grid[i], imu);
        }
    }

    result_file->write(k_grid, bins::NUMBER_OF_P_BANDS, "K");
    result_file->write(pfid_grid, bins::NUMBER_OF_P_BANDS, "PFID");
    result_file->flush();
    std::fill_n(k_grid, bins::NUMBER_OF_P_BANDS, 0);
    std::fill_n(pfid_grid, bins::NUMBER_OF_P_BANDS, 0);
}


Qu3DEstimator::Qu3DEstimator(ConfigFile &configg) : config(configg) {
    config.addDefaults(qu3d_default_parameters);

    specifics::MIN_RA = config.getDouble("MinimumRa") * deg2rad;
    specifics::MAX_RA = config.getDouble("MaximumRa") * deg2rad;
    specifics::MIN_DEC = config.getDouble("MinimumDec") * deg2rad;
    specifics::MAX_DEC = config.getDouble("MaximumDec") * deg2rad;
    specifics::MIN_KPERP = config.getDouble("MinimumKperp");
    specifics::MIN_KZ = std::max(0.0, config.getDouble("MinimumKlos"));
    double minboxlength = config.getDouble("MinBoxLength");

    LOG::LOGGER.STD(
        "Sky cut: RA %.3f-%.3f & DEC %.3f-%.3f in radians.\n",
        specifics::MIN_RA, specifics::MAX_RA,
        specifics::MIN_DEC, specifics::MAX_DEC);

    num_all_pixels = 0;
    std::string
        flist = config.get("FileNameList"),
        findir = config.get("FileInputDir"),
        seed = config.get("Seed") + std::to_string(mympi::this_pe),
        unique_prefix = config.get("UniquePrefixTmp");

    if (flist.empty())
        throw std::invalid_argument("Must pass FileNameList.");
    if (findir.empty())
        throw std::invalid_argument("Must pass FileInputDir.");

    if (findir.back() != '/')
        findir += '/';

    pp_enabled = config.getInteger("TurnOnPpCovariance") > 0;
    max_conj_grad_steps = config.getInteger("MaxConjGradSteps");
    predeconvolve_cic_window = config.getInteger("DeconvolveCICWindow") > 0;
    int use_tsc_interpolation = config.getInteger("UseTscInterpolation") > 0;
    RINTERP_NTHREADS = config.getInteger("ReverseInterpolationThreadNum");
    max_monte_carlos = config.getInteger("MaxMonteCarlos");
    mock_grid_res_factor = config.getInteger("MockGridResolutionFactor");
    test_gaussian_field = config.getInteger("TestGaussianField") > 0;
    pade_order = config.getInteger("PadeOrder");
    tolerance = config.getDouble("ConvergenceTolerance");
    mc_tol = tolerance;
    absolute_tolerance = config.getInteger("AbsoluteTolerance") > 0;
    specifics::DOWNSAMPLE_FACTOR = config.getInteger("DownsampleFactor");
    radius = config.getDouble("LongScale");
    rscale_factor = config.getDouble("ScaleFactor");
    mixture_factor_for_as = std::clamp(
        config.getDouble("MixtureFactorForAs"), 0.0, 1.0);

    // if (rscale_factor > fidcosmo::ArinyoP3DModel::MAX_R_FACTOR)
    //     throw std::invalid_argument(
    //         "ScaleFactor cannot exceed "
    //         + std::to_string(fidcosmo::ArinyoP3DModel::MAX_R_FACTOR));

    total_bias_enabled = config.getInteger("EstimateTotalBias") > 0;
    total_bias_direct_enabled = config.getInteger("EstimateTotalBiasDirectly") > 0;
    noise_bias_enabled = config.getInteger("EstimateNoiseBias") > 0;
    fisher_direct_enabled = config.getInteger("EstimateFisherDirectly") > 0;
    max_eval_enabled = config.getInteger("EstimateMaxEigenValues") > 0;
    bins::NUMBER_OF_MULTIPOLES = config.getInteger("NumberOfMultipoles");
    shrink_factor_for_sqrt = config.getDouble("ShrinkFactorForSqrt");
    CONT_MARG_ENABLED = specifics::CONT_LOGLAM_MARG_ORDER > -1;

    if (CONT_MARG_ENABLED && unique_prefix.empty())
        throw std::invalid_argument("Need UniquePrefixTmp when marginalizing.");

    seed_generator = std::make_unique<std::seed_seq>(seed.begin(), seed.end());
    _initRngs(seed_generator.get());

    p3d_model = std::make_unique<fidcosmo::ArinyoP3DModel>(config);
    cosmo = p3d_model->getCosmoPtr();
    logCosmoDist(); logCosmoHubble(); 

    bins::NUMBER_OF_P_BANDS = bins::NUMBER_OF_K_BANDS * bins::NUMBER_OF_MULTIPOLES;
    bins::DK_BIN = bins::KBAND_CENTERS[1] - bins::KBAND_CENTERS[0];
    bins::FISHER_SIZE = bins::NUMBER_OF_P_BANDS * bins::NUMBER_OF_P_BANDS;

    raw_power = std::make_unique<double[]>(bins::NUMBER_OF_P_BANDS);
    filt_power = std::make_unique<double[]>(bins::NUMBER_OF_P_BANDS);
    raw_bias = std::make_unique<double[]>(bins::NUMBER_OF_P_BANDS);
    filt_bias = std::make_unique<double[]>(bins::NUMBER_OF_P_BANDS);
    fisher = std::make_unique<double[]>(bins::FISHER_SIZE);
    covariance = std::make_unique<double[]>(bins::FISHER_SIZE);

    _readQSOFiles(flist, findir);

    LOG::LOGGER.STD("Calculating cosmology model.\n");
    p3d_model->construct();
    p3d_model->calcVarLss(pp_enabled);
    LOG::LOGGER.STD(
        "VarLSS: %.3e. Var1dT: %.3e. Var1dS: %.3e. Var1dL: %.3e.\n",
        p3d_model->getVarLss(), p3d_model->getVar1dT(),
        p3d_model->getVar1dS(), p3d_model->getVar1dL());
    logPmodel();
    bins::USE_PP_DERIVATIVES = config.getInteger("UsePpDerivatives") > 0;
    bins::setBinningFunctions(
        config.getInteger("PowerSpectrumBinningMethod"),
        config.getInteger("EstimateKtoNPower"));

    use_yamamoto = config.getInteger("UseYamamotoDerivatives") > 0;
    #ifndef USE_SPHERICAL_DIST
    if (use_yamamoto) {
        LOG::LOGGER.STD("UseYamamotoDerivatives is ignored: the equirectangular "
                        "projection already has the line of sight along z.\n");
        use_yamamoto = false;
    }
    #endif
    if (use_yamamoto) {
        yamamoto = std::make_unique<yama::YamamotoBianchiTerms>(bins::NUMBER_OF_MULTIPOLES);
        LOG::LOGGER.STD("Using Yamamoto derivatives on the mesh. "
                        "Number of FFTs: %d\n", yamamoto->getNumFfts());
    }

    _openResultsFile();

    if (use_tsc_interpolation)
        mesh.useTscInterpolation();

    _setupMesh(radius, minboxlength);
    _constructMap();
    radius *= rscale_factor;

    std::string neighbors_file = config.get("NeighborsCache");
    if (pp_enabled) {
        if (mympi::this_pe == 0) {
            if (neighbors_file.empty())  _findNeighbors();
            else  _readNeighbors(neighbors_file);
        }
        mympi::barrier();
        if (mympi::this_pe != 0)  {
            if (neighbors_file.empty())
                neighbors_file = "!" + process::FNAME_BASE + "-quasar-neighbors.fits";
            _readNeighbors(neighbors_file);
        }
        mympi::barrier();
    }

    bool end_imm = (test_gaussian_field && (mock_grid_res_factor > 1));
    if (CONT_MARG_ENABLED && !end_imm)
        _createRmatFiles(unique_prefix);
    
    /* PP derivatives make the estimator cross-sightline only: the
       long-range mesh part must have its within-sightline pairs removed. */
    if ((config.getInteger("SubtractBDDerivatives") > 0)
            || bins::USE_PP_DERIVATIVES)
        constructDerivTableBD();
    
    if (use_yamamoto) {
        /* Keep it here in case neighbor search, or other operations, require excessive memory. */
        LOG::LOGGER.STD("Constructing another mesh for Yamamoto moments.\n");
        mesh_ya.copy(mesh);
        mesh_ya.construct(INPLACE_FFT);
    }
}

void Qu3DEstimator::reverseInterpolate(RealField3D &m) {
    double dt = mytime::timer.getTime();
    m.zero_field_x();

    #pragma omp parallel for num_threads(RINTERP_NTHREADS)
    for (const auto &qso : quasars) {
        for (int i = 0; i < qso->N; ++i)
            m.reverseInterpolate(qso->r.get() + 3 * i, qso->in[i]);
    }

    dt = mytime::timer.getTime() - dt;
    ++timings["rInterp"].first;
    timings["rInterp"].second += dt;
}


void Qu3DEstimator::reverseInterpolateZ(RealField3D &m) {
    double dt = mytime::timer.getTime();
    m.zero_field_x();

    #pragma omp parallel for num_threads(RINTERP_NTHREADS)
    for (const auto &qso : quasars) {
        for (int i = 0; i < qso->N; ++i)
            m.reverseInterpolate(
                qso->r.get() + 3 * i, qso->in[i] * qso->growth[i]);
    }

    dt = mytime::timer.getTime() - dt;
    ++timings["rInterp"].first;
    timings["rInterp"].second += dt;
}


void Qu3DEstimator::reverseInterpolateIsig(RealField3D &m) {
    double dt = mytime::timer.getTime();
    m.zero_field_x();

    #pragma omp parallel for num_threads(RINTERP_NTHREADS)
    for (const auto &qso : quasars) {
        for (int i = 0; i < qso->N; ++i)
            m.reverseInterpolate(qso->r.get() + 3 * i, qso->in_isig[i]);
    }

    dt = mytime::timer.getTime() - dt;
    ++timings["rInterp"].first;
    timings["rInterp"].second += dt;
}


void Qu3DEstimator::reverseInterpolateLosYamamoto(
        RealField3D &m, const std::array<int, 3> &powers
) {
    /* Every pixel of a quasar shares its line of sight, which is the
       quasar's unit vector (observer at the origin before the mesh shift). */
    double dt = mytime::timer.getTime();
    m.zero_field_x();

    #pragma omp parallel for num_threads(RINTERP_NTHREADS)
    for (const auto &qso : quasars) {
        const double w = yama::getHatWeight(qso->vec.r, powers);
        for (int i = 0; i < qso->N; ++i)
            m.reverseInterpolate(qso->r.get() + 3 * i, w * qso->in[i]);
    }

    dt = mytime::timer.getTime() - dt;
    ++timings["rInterp"].first;
    timings["rInterp"].second += dt;
}


void Qu3DEstimator::multMeshComp() {
    double t1 = mytime::timer.getTime(), t2 = 0;

    reverseInterpolateIsig(mesh);
    mesh.convolvePk(p3d_model->interp2d_pL, predeconvolve_cic_window);

    double dt = mytime::timer.getTime();
    // Interpolate and Weight by isig
    #pragma omp parallel for
    for (auto &qso : quasars)
        qso->interpMesh2Out(mesh);

    t2 = mytime::timer.getTime();
    ++timings["interp"].first;
    timings["interp"].second += t2 - dt;

    if (verbose)
        LOG::LOGGER.STD("    multMeshComp took %.2f s.\n", 60.0 * (t2 - t1));
}


void Qu3DEstimator::multParticleComp(bool neighbors_only) {
    double t1 = mytime::timer.getTime(), dt = 0;

    #pragma omp parallel for schedule(dynamic, 4)
    for (auto &qso : quasars)
        qso->multCovNeighbors(p3d_model.get(), effective_chi, !neighbors_only);

    dt = mytime::timer.getTime() - t1;
    ++timings["PPcomp"].first;
    timings["PPcomp"].second += dt;

    if (verbose)
        LOG::LOGGER.STD("    multParticleComp took %.2f s.\n", 60.0 * dt);
}

void Qu3DEstimator::multiplyCovVector(bool mesh_enabled) {
    /* Multiply each quasar's *in pointer and save to *out pointer.
       (I + R^-1/2 N^-1/2 G^1/2 S G^1/2 N^-1/2 R^-1/2) z = out
    */
    double dt = mytime::timer.getTime();

    // Multiply out with marg. matrix if enabled
    // Multiply out with isig
    // Evolve with redshift growth
    if (CONT_MARG_ENABLED) {
        #pragma omp parallel for schedule(static, 8)
        for (auto &qso : quasars)
            qso->setInIsigWithMarg();

        ioh::continuumMargFileHandler->rewind();
        ++timings["Marg"].first;
        timings["Marg"].second += mytime::timer.getTime() - dt;
    }
    else {
        #pragma omp parallel for
        for (auto &qso : quasars)
            qso->setInIsigNoMarg();
    }

    // Add long wavelength mode to Cy
    if (mesh_enabled) {
        multMeshComp();
    }
    else {
        #pragma omp parallel for
        for (auto &qso : quasars)
            std::fill_n(qso->out, qso->N, 0);
    }

    if (pp_enabled)
        multParticleComp();

    // Evolve out with redshift growth
    // Multiply out with isig (These are saved to in_isig)
    // Multiply out with marg. matrix if enabled
    // Add I.y to out
    if (CONT_MARG_ENABLED) {
        double tm1 = mytime::timer.getTime();

        #pragma omp parallel for schedule(static, 8)
        for (auto &qso : quasars) {
            for (int i = 0; i < qso->N; ++i)
                qso->out[i] *= qso->isig[i] * qso->growth[i];

            qso->multInputWithMarg(qso->out);  // output is in_isig
            std::swap(qso->out, qso->in_isig);

            #pragma omp simd
            for (int i = 0; i < qso->N; ++i)
                qso->out[i] += qso->in[i];
        }
        ioh::continuumMargFileHandler->rewind();
        ++timings["Marg"].first;
        timings["Marg"].second += mytime::timer.getTime() - tm1;
    }
    else {
        #pragma omp parallel for
        for (auto &qso : quasars) {
            for (int i = 0; i < qso->N; ++i) {
                qso->out[i] *= qso->isig[i] * qso->growth[i];
                qso->out[i] += qso->in[i];
            }
        }
    }

    dt = mytime::timer.getTime() - dt;
    ++timings["mCov"].first;
    timings["mCov"].second += dt;
}


double Qu3DEstimator::updateY(double residual_norm2, bool check_curvature) {
    double t1 = mytime::timer.getTime(), t2 = 0;

    double pTCp = 0, norm_p = 0, norm_Cp = 0,
           alpha = 0, new_residual_norm = 0;

    /* Multiply C x search into Cy => C. p(in) = out*/
    updateYMatrixVectorFunction();

    // Get pT . C . p
    #pragma omp parallel for reduction(+:pTCp, norm_p, norm_Cp)
    for (const auto &qso : quasars) {
        norm_p += myQsoDot(qso, in, in);
        norm_Cp += myQsoDot(qso, out, out);
        pTCp += myQsoDot(qso, in, out);
    }

    if (pTCp <= 0) {
        LOG::LOGGER.ERR("Negative pTCp = %.9e (All), ", pTCp);
        dumpSearchDirection();

        pTCp = 0;
        verbose = false;
        multMeshComp();
        #pragma omp parallel for reduction(+:pTCp, alpha)
        for (auto &qso : quasars) {
            for (int i = 0; i < qso->N; ++i)
                qso->out[i] *= qso->isig[i] * qso->growth[i];
            pTCp += myQsoDot(qso, in, out);
            alpha += myQsoDot(qso, in, in);
        }

        LOG::LOGGER.ERR("pTp = %.9e, pTS_Lp = %.9e, ", alpha, pTCp);
        pTCp = 0;
        #pragma omp parallel for schedule(dynamic, 4) reduction(+:pTCp)
        for (auto &qso : quasars) {
            std::fill_n(qso->out, qso->N, 0);
            qso->multCovNeighbors(p3d_model.get(), effective_chi);
            for (int i = 0; i < qso->N; ++i)
                qso->out[i] *= qso->isig[i] * qso->growth[i];
            pTCp += myQsoDot(qso, in, out);
        }

        LOG::LOGGER.ERR("pTS_Sp = %.9e.\n", pTCp);
        return 0;
    }

    // Zero Curvature check
    norm_p = 1e-14 * sqrt(norm_p * norm_Cp);
    if (check_curvature && (pTCp < norm_p))  return -1.0;

    alpha = residual_norm2 / pTCp;

    /* Update y in the search direction, restore qso->in
       Update residual */
    #pragma omp parallel for reduction(+:new_residual_norm)
    for (auto &qso : quasars) {
        /* in is search.get() */
        cblas_daxpy(qso->N, alpha, qso->in, 1, qso->y.get(), 1);
        cblas_daxpy(qso->N, -alpha, qso->out, 1, qso->residual.get(), 1);

        new_residual_norm += myQsoDot(qso, residual.get(), residual.get());
    }

    t2 = mytime::timer.getTime() - t1;
    if (verbose)
        LOG::LOGGER.STD("    updateY took %.2f s.\n", 60.0 * t2);

    return sqrt(new_residual_norm);
}


bool Qu3DEstimator::calculateExactResidual(
        double &true_residual_norm, double threshold
) {
    if (verbose)  LOG::LOGGER.STD("    Exact calculation of residuals. ");
    bool init_verbose = verbose;
    verbose = false;

    for (auto &qso : quasars)
        qso->in = qso->y.get();

    updateYMatrixVectorFunction();

    true_residual_norm = 0;
    double drift_norm = 0;

    #pragma omp parallel for reduction(+:true_residual_norm, drift_norm)
    for (auto &qso : quasars) {
        for (int i = 0; i < qso->N; ++i) {
            double r = qso->truth[i] - qso->out[i];
            qso->out[i] = qso->residual[i] - r;
            qso->residual[i] = r;
        }

        true_residual_norm += myQsoDot(qso, residual.get(), residual.get());
        drift_norm += myQsoDot(qso, out, out);
        qso->in = qso->search.get();
    }
    true_residual_norm = sqrt(true_residual_norm);
    drift_norm = sqrt(drift_norm) / true_residual_norm;
    bool restart = drift_norm > threshold;

    verbose = init_verbose;

    if (verbose)
        LOG::LOGGER.STD("Drift: %.2e. %s\n", drift_norm,
            restart ? "RESTARTING!!!" : "Continuing...");

    return restart;
}


template <BDScale scale>
std::function<
    void(std::unique_ptr<CosmicQuasar> &qso, const double *in, double *o)
> Qu3DEstimator::getPreconditioner(double mp, double s) {
    std::function<void(
        std::unique_ptr<CosmicQuasar> &qso, const double *in, double *o
    )> preconditioner;

    fidcosmo::ArinyoP3DModel *p = p3d_model.get();
    preconditioner = [p, mp, s](
            std::unique_ptr<CosmicQuasar> &qso,
            const double *input, double *output
    ) {
        qso->multInvCov<scale>(p, input, output, mp, s);
    };

    return preconditioner;
}


std::function<
    void(std::unique_ptr<CosmicQuasar> &qso, const double *in, double *o)
> Qu3DEstimator::getBDPreconditioner() {
    /* Without CG (max_conj_grad_steps <= 0), the block-diagonal total
       covariance is the model itself. With CG, it preconditions
       multiplyCovVector, which has no short-scale part without PP. */
    if (pp_enabled || max_conj_grad_steps <= 0)
        return getPreconditioner<BDScale::Total>();
    return getPreconditioner<BDScale::Large>();
}


void Qu3DEstimator::preconditionerSolution() {
    double dt = mytime::timer.getTime();

    if (CONT_MARG_ENABLED) {
        /* Marginalize, initial guess, marginalize */
        #pragma omp parallel for schedule(static, 8)
        for (auto &qso : quasars) {
            double *rrmat = qso->multInputWithMarg(qso->truth);
            qso->multInvCov<BDScale::Total>(p3d_model.get(), qso->in_isig, qso->search.get());
            cblas_dsymv(CblasRowMajor, CblasUpper, qso->N, 1.0,
                        rrmat, qso->N, qso->search.get(), 1,
                        0, qso->in, 1);
            qso->multIsigInVector();
        }
        ioh::continuumMargFileHandler->rewind();
        ++timings["Marg"].first;
        timings["Marg"].second += mytime::timer.getTime() - dt;
    }
    else {
        #pragma omp parallel for schedule(dynamic, 4)
        for (auto &qso : quasars) {
            qso->multInvCov<BDScale::Total>(p3d_model.get(), qso->truth, qso->in);
            qso->multIsigInVector();
        }
    }

    ++timings["CGD"].first;
    timings["CGD"].second += mytime::timer.getTime() - dt;
}


void Qu3DEstimator::conjugateGradientDescent() {
    /* Assumes truth is already multiplied by N^-1/2 */
    if (max_conj_grad_steps <= 0) {
        preconditionerSolution();
        return;
    }

    static auto convergence_file = std::make_unique<ioh::Qu3dFile>(
        process::FNAME_BASE + "-convergence-" + std::to_string(mympi::this_pe),
        0);

    double dt = mytime::timer.getTime();
    int niter = 1;
    bool restart = false;

    double init_residual_norm = 0, old_residual_prec = 0,
           new_residual_norm = 0, truth_norm = 0;

    std::vector<double> conv_vec;
    conv_vec.reserve(max_conj_grad_steps + 1);
    updateYMatrixVectorFunction = [this]() { this->multiplyCovVector(); };

    auto calculateDescentRate = [&conv_vec](int window=10) {
        if (conv_vec.size() < 2) return 0.0;

        size_t i0 = (conv_vec.size() > window) ? conv_vec.size() - window : 1;

        double sum = 0.0, weights = 0.0;
        for (size_t i = i0; i < conv_vec.size(); ++i) {
            if (conv_vec[i] < 0)  continue;
            double w = (i - i0 + 1.0);
            sum += exp(-log(conv_vec[i]) / i) * w;
            weights += w;
        }
        return sum / weights;
    };

    if (verbose)
        LOG::LOGGER.STD("  Entered conjugateGradientDescent.\n");
    
    auto preconditioner = getBDPreconditioner();

    if (CONT_MARG_ENABLED) {
        /* Marginalize. Then, initial guess */
        #pragma omp parallel for schedule(static, 8)
        for (auto &qso : quasars) {
            qso->multInputWithMarg(qso->truth);
            std::swap(qso->truth, qso->in_isig);
            preconditioner(qso, qso->truth, qso->in);
        }
        ioh::continuumMargFileHandler->rewind();
        ++timings["Marg"].first;
        timings["Marg"].second += mytime::timer.getTime() - dt;
    }
    else {
        /* Initial guess */
        #pragma omp parallel for schedule(dynamic, 4)
        for (auto &qso : quasars)
            preconditioner(qso, qso->truth, qso->in);
    }

    multiplyCovVector();

    #pragma omp parallel for schedule(dynamic, 4) reduction(+:init_residual_norm, old_residual_prec, truth_norm)
    for (auto &qso : quasars) {
        for (int i = 0; i < qso->N; ++i)
            qso->residual[i] = qso->truth[i] - qso->out[i];

        // Only search is multiplied until endconjugateGradientDescent
        qso->in = qso->search.get();

        // set search = InvCov . residual
        preconditioner(qso, qso->residual.get(), qso->in);

        init_residual_norm += myQsoDot(qso, residual.get(), residual.get());
        old_residual_prec += myQsoDot(qso, residual.get(), in);
        truth_norm += myQsoDot(qso, truth, truth);
    }

    init_residual_norm = sqrt(init_residual_norm);
    truth_norm = std::max(sqrt(truth_norm), init_residual_norm);
    conv_vec.push_back(init_residual_norm);
    if (absolute_tolerance) truth_norm = 1;

    if (hasConverged(init_residual_norm, truth_norm, tolerance))
        goto endconjugateGradientDescent;

    for (; niter <= max_conj_grad_steps; ++niter) {
        restart = false;
        new_residual_norm = updateY(old_residual_prec);
        restart = new_residual_norm == -1;

        if (restart && verbose)
            LOG::LOGGER.STD("    WARNING: Flat curvature. Restarting.\n");

        if (niter % 100 == 0)
            restart |= calculateExactResidual(new_residual_norm);

        conv_vec.push_back(new_residual_norm / truth_norm);
        double descent_rate = calculateDescentRate();
        bool end_iter = hasConverged(
            new_residual_norm, truth_norm, tolerance, descent_rate);

        if (end_iter)
            goto endconjugateGradientDescent;

        double new_residual_prec = 0;
        // Calculate InvCov . residual into out
        #pragma omp parallel for schedule(dynamic, 4) reduction(+:new_residual_prec)
        for (auto &qso : quasars) {
            // set z (out) = InvCov . residual
            preconditioner(qso, qso->residual.get(), qso->out);
            new_residual_prec += myQsoDot(qso, residual.get(), out);
        }

        double beta = restart ? 0 : new_residual_prec / old_residual_prec;
        old_residual_prec = new_residual_prec;

        // New direction using preconditioned z = InvCov . residual
        #pragma omp parallel for
        for (auto &qso : quasars) {
            #pragma omp simd
            for (int i = 0; i < qso->N; ++i)
                qso->search[i] = beta * qso->search[i] + qso->out[i];
        }
    }

endconjugateGradientDescent:
    if (verbose)
        LOG::LOGGER.STD(
            "  conjugateGradientDescent finished in %d iterations.\n", niter);

    if (CONT_MARG_ENABLED) {
        double tm1 = mytime::timer.getTime();

        #pragma omp parallel for schedule(static, 8)
        for (auto &qso : quasars) {
            qso->in = qso->y.get();
            qso->multInputWithMarg(qso->in);
            std::copy_n(qso->in_isig, qso->N, qso->in);
            qso->multIsigInVector();
        }
        ioh::continuumMargFileHandler->rewind();
        ++timings["Marg"].first;
        timings["Marg"].second += mytime::timer.getTime() - tm1;
    }
    else {
        #pragma omp parallel for
        for (auto &qso : quasars) {
            qso->in = qso->y.get();
            qso->multIsigInVector();
        }
    }

    ++timings["CGD"].first;
    convergence_file->write(conv_vec.data(), conv_vec.size(),
                            "CGD-" + std::to_string(timings["CGD"].first));
    convergence_file->flush();
    dt = mytime::timer.getTime() - dt;
    timings["CGD"].second += dt;
}


void Qu3DEstimator::multDerivMatrixVec(int i) {
    static size_t
    mesh_kz_max = std::min(
        size_t(ceil(KMAX_EDGE / mesh.k_fund[2])), mesh.ngrid_kz),
    mesh_kz_min = ceil(specifics::MIN_KZ / mesh.k_fund[2]);

    double t1 = mytime::timer.getTime();
    int imu = i / bins::NUMBER_OF_K_BANDS, ik = i % bins::NUMBER_OF_K_BANDS;
    double kmin, kmax;
    bins::getKBinMinMax(ik, kmin, kmax);

    std::function<double(double)> legendre_w;
    switch (imu) {
    case 0: legendre_w = legendre0; break;
    case 1: legendre_w = legendre2; break;
    case 2: legendre_w = legendre4; break;
    case 3: legendre_w = legendre6; break;
    default: legendre_w = std::bind(legendre, 2 * imu, std::placeholders::_1);
    }

    #pragma omp parallel for schedule(dynamic, 4)
    for (size_t jxy = 0; jxy < mesh.ngrid_xy; ++jxy) {
        size_t jj = mesh.ngrid_kz * jxy;

        std::fill_n(mesh.field_k.get() + jj, mesh.ngrid_kz, 0);

        double kx, ky;
        double kperp = mesh.getKperpFromIperp(jxy, kx, ky);

        if (fabs(kx) < specifics::MIN_KPERP || fabs(ky) < specifics::MIN_KPERP)
            continue;
        if (kperp >= kmax)
            continue;

        kperp *= kperp;
        for (size_t jz = mesh_kz_min; jz < mesh_kz_max; ++jz) {
            if (jz == 0 && jxy == 0)
                continue;

            double kz = jz * mesh.k_fund[2], kt = sqrt(kz * kz + kperp);

            if (kt < kmin)  continue;
            else if (kt >= kmax)  break;

            double mu = kz / kt,
                   alpha = bins::getBinWeight(ik, kt) * legendre_w(mu);
            /* These are handled before in estimateFisherDirect
                     * mesh.invtotalvol
                     * p3d_model->getSpectroWindow2(kz)
                     * mesh.iasgn_window_xy2[jxy]
                     * mesh.iasgn_window_z2[jz]; */

            #ifdef RL_COMP_DERIV
            kt *= radius / rscale_factor;
            alpha *= exp(-kt * kt);
            #endif
            mesh.field_k[jj + jz] = alpha * mesh_rnd.field_k[jj + jz]; 
        }
    }

    mesh.rawFftK2X();

    if (!deriv_bd_table.empty()) {
        // Will need the input +- 1 x growth here which is in residual
        #pragma omp parallel for schedule(dynamic, 4)
        for (auto &qso : quasars)
            qso->subtractDerivBDFromTruthIsig(mesh, deriv_bd_table, i);
    }
    else {
        #pragma omp parallel for
        for (auto &qso : quasars)
            qso->interpMesh2TruthIsig(mesh);
    }

    ++timings["mDerivMatVec"].first;
    timings["mDerivMatVec"].second += mytime::timer.getTime() - t1;
}


void Qu3DEstimator::multiplyDerivVectorsMesh(
       double *lout, const RealField3D *other
) {
    // Assumes lout is filled with zeros.
    static size_t
    mesh_kz_max = std::min(
        size_t(ceil(KMAX_EDGE / mesh.k_fund[2])), mesh.ngrid_kz),
    mesh_kz_min = ceil(specifics::MIN_KZ / mesh.k_fund[2]);

    static auto _spectroWindow2 = [this]() {
        auto ptr = std::make_unique<double[]>(mesh.ngrid_kz);
        for (size_t i = 0; i < mesh.ngrid_kz; ++i) {
            ptr[i] = p3d_model->getSpectroWindow2(i * mesh.k_fund[2]);
        }
        return ptr;
    }();

    /* save C^-1 . v (in) into mesh  & FFT */
    reverseInterpolate(mesh);
    mesh.rawFftX2K();

    std::function<double(size_t, size_t)> my_norm = RealField3D::getNormFunc(
        &mesh, other, predeconvolve_cic_window);

    // With PP derivatives, the mesh carries only the long-range part.
    const double rl2 = bins::USE_PP_DERIVATIVES
        ? p3d_model->getLongScale() * p3d_model->getLongScale() : 0.0;

    const int nmax = bins::NUMBER_OF_P_BANDS;
    #pragma omp parallel for reduction(+:lout[:nmax]) schedule(dynamic, 4)
    for (size_t jxy = 0; jxy < mesh.ngrid_xy; ++jxy) {
        double kx, ky;
        double kperp = mesh.getKperpFromIperp(jxy, kx, ky);

        if ((fabs(kx) < specifics::MIN_KPERP) || (fabs(ky) < specifics::MIN_KPERP))
            continue;
        if (kperp >= KMAX_EDGE)
            continue;

        kperp *= kperp;
        for (size_t jz = mesh_kz_min; jz < mesh_kz_max; ++jz) {
            if ((jz == 0) && (jxy == 0))
                continue;

            double kz = jz * mesh.k_fund[2], kt2 = kz * kz + kperp,
                   kt = sqrt(kt2), mu;
            if (kt < bins::KBAND_EDGES[0])  continue;
            if (kt >= KMAX_EDGE)  break;

            mu = kz / kt;
            double val = (1.0 + (jz != 0)) * my_norm(jxy, jz) * _spectroWindow2[jz]
                         * exp(-kt2 * rl2);
            bins::pellBinningFunction(val, kt, mu, lout);
        }
    }

    cblas_dscal(bins::NUMBER_OF_P_BANDS, mesh.invtotalvol, lout, 1);
}

void Qu3DEstimator::multiplyDerivVectorsMeshYamamoto(double *lout) {
    /* P_ell(k) += sum_n L_{2ell, 2n} Re[A_0(k) A_2n*(k)], where
       A_2n(k) = sum_{|p| = 2n} (2n)! / (p1! p2! p3!) khat^p FFT[xhat^p f](k).
       Explicitly:
        const int n = 2 * n1;
        Calculate the A_n(k) term
        Add to P_l(k) = C_{l, n} A_n(k) for each l
        e.g. P_0(k) = |A_0(k)|, P_2(k) -= 0.5 |A_0(k)|, P_4(k) += 0.375 |A_0(k)|
        P_2(k) += 1.5 |A_0(k)A_2*(k)|, P_4(k) -= 3.75 |A_0(k)A_2*(k)|
             P_ell(k) += C_{ell, n} |A_0(k) A_n*(k)| for each ell >= n

        The A_n(k) = sum_{n123 = 0}^{n} (n! / (n1! n2! n3!))
                      * kx^(n1) ky^(n2) kz^(n3)
                      * FFT(x^{n1} y^{n2} z^{n3} Field())
     */
    static size_t
    mesh_kz_max = std::min(
        size_t(ceil(KMAX_EDGE / mesh.k_fund[2])), mesh.ngrid_kz),
    mesh_kz_min = ceil(specifics::MIN_KZ / mesh.k_fund[2]);
    const int nk = bins::NUMBER_OF_K_BANDS;

    static auto _spectroWindow2 = [this]() {
        auto ptr = std::make_unique<double[]>(mesh.ngrid_kz);
        for (size_t i = 0; i < mesh.ngrid_kz; ++i)
            ptr[i] = p3d_model->getSpectroWindow2(i * mesh.k_fund[2]);
        return ptr;
    }();
    static auto kz_power = std::make_unique<double[]>(mesh_kz_max);

    /* A_0(k) */
    reverseInterpolate(mesh);
    mesh.rawFftX2K();

    const double rl2 = bins::USE_PP_DERIVATIVES
        ? p3d_model->getLongScale() * p3d_model->getLongScale() : 0.0;

    /* Copy the unweighted A_0 into mesh_ya: it is the n = 0 moment.
       Then fold the term-independent factors into A_0 in place (Hermitian
       double count, spectrograph window, long-range split, assignment
       window). mesh.field_k holds w A_0 after this, not A_0. */
    #pragma omp parallel for schedule(dynamic, 4)
    for (size_t jxy = 0; jxy < mesh.ngrid_xy; ++jxy) {
        // Must cover the same ranges as kbin loop reads below.
        const double kperp = mesh.getKperpFromIperp(jxy),
                     kperp2 = kperp * kperp;
        if (kperp >= KMAX_EDGE)
            continue;
        const size_t jj = mesh.ngrid_kz * jxy;
        std::copy_n(mesh.field_k.get() + jj, mesh_kz_max,
                    mesh_ya.field_k.get() + jj);

        for (size_t jz = 0; jz < mesh_kz_max; ++jz) {
            const double kz = jz * mesh.k_fund[2];
            double w = (1.0 + (jz != 0)) * _spectroWindow2[jz];
            if (rl2 != 0)
                w *= exp(-(kz * kz + kperp2) * rl2);
            if (predeconvolve_cic_window)
                w *= mesh.iasgn_window_xy2[jxy] * mesh.iasgn_window_z2[jz];
            mesh.field_k[jj + jz] *= w;
        }
    }

    /* One sweep over the k-ball for a term: lk[ik] += binned
       Re[w A_0(k) FFT[xhat^p f]*(k)] coeff khat^p, with no mu dependence
       (the Legendre coefficients are applied after binning). bin_k is a
       lambda, so each binning choice gets its own instantiation with the
       binning call inlined instead of an indirect call per mode.

       khat^p = kx^p0 ky^p1 kz^p2 (k^2)^-n with |p| = 2n: kx^p0 ky^p1 is
       constant along a row, kz^p2 depends only on jz (tabulated once per
       term), and (k^2)^-n needs no pow per mode. */
    std::vector<double> kz_pow(mesh_kz_max);
    auto sweepTerm = [&](
            auto bin_k, const std::array<int, 3> &p, double coeff, double *lk
    ) {
        const int n = (p[0] + p[1] + p[2]) / 2;
        for (size_t jz = 0; jz < mesh_kz_max; ++jz)
            kz_pow[jz] = coeff * fast_pow(jz * mesh.k_fund[2], p[2]);
        const double *kzp = kz_pow.data();

        #pragma omp parallel for reduction(+:lk[:nk]) schedule(dynamic, 4)
        for (size_t jxy = 0; jxy < mesh.ngrid_xy; ++jxy) {
            double kx, ky;
            const double kperp = mesh.getKperpFromIperp(jxy, kx, ky);

            if ((fabs(kx) < specifics::MIN_KPERP) || (fabs(ky) < specifics::MIN_KPERP))
                continue;
            if (kperp >= KMAX_EDGE)
                continue;

            const double kperp2 = kperp * kperp,
                         kxy_pow = fast_pow(kx, p[0]) * fast_pow(ky, p[1]);
            const size_t jj = mesh.ngrid_kz * jxy;

            for (size_t jz = mesh_kz_min; jz < mesh_kz_max; ++jz) {
                if ((jz == 0) && (jxy == 0))
                    continue;

                const double kz = jz * mesh.k_fund[2],
                             kt2 = kz * kz + kperp2,
                             kt = sqrt(kt2);
                if (kt < bins::KBAND_EDGES[0])  continue;
                if (kt >= KMAX_EDGE)  break;

                // coeff khat^p
                const double ikt2 = 1.0 / kt2;
                double hat = kxy_pow * kzp[jz];
                for (int m = 0; m < n; ++m)
                    hat *= ikt2;

                const auto &a = mesh.field_k[jj + jz],
                           &f = mesh_ya.field_k[jj + jz];

                // Re[w A_0(k) FFT[xhat^p f]*(k)]
                const double val = hat
                    * (a.real() * f.real() + a.imag() * f.imag());
                bin_k(val, kt, lk);
            }
        }
    };

    auto tophat_k = [](double val, double kt, double *o) {
        bins::_tophat_binning_k(val, kt, o); };
    auto triangular_k = [](double val, double kt, double *o) {
        bins::_triangular_binning_k(val, kt, o); };

    std::vector<double> lout_k(nk);
    for (int n1 = 0; n1 < bins::NUMBER_OF_MULTIPOLES; ++n1) {
        const yama::Terms &terms = yamamoto->getTerms(n1);
        const int nterms = terms.powers.size();
        std::fill(lout_k.begin(), lout_k.end(), 0);
        double *lk_ptr = lout_k.data();

        for (int t = 0; t < nterms; ++t) {
            const auto &p = terms.powers[t];
            const double coeff = terms.multinomialCoeffs[t];

            // FFT[xhat^p f]
            if (n1 > 0) {
                reverseInterpolateLosYamamoto(mesh_ya, p);
                mesh_ya.rawFftX2K();
            }

            if (bins::BINNING_IS_TOPHAT)
                sweepTerm(tophat_k, p, coeff, lk_ptr);
            else
                sweepTerm(triangular_k, p, coeff, lk_ptr);
        }

        // L_{2ell, 2n} = 0 for ell < n
        for (int ell = n1; ell < bins::NUMBER_OF_MULTIPOLES; ++ell)
            cblas_daxpy(nk, terms.legendreCoeffs[ell], lk_ptr, 1,
                        lout + ell * nk, 1);
    }

    cblas_dscal(bins::NUMBER_OF_P_BANDS, mesh.invtotalvol, lout, 1);
}


void Qu3DEstimator::multiplyDerivVectors(
        double *o1, double *o2, double *lout, const RealField3D *other
) {
    /* Adds current results into o1 (+=). If o2 is nullptr, the operations is
       directly performed on o1. Otherwise, current results first saved into
       a local array, then o1 += lout, and o2 += lout * lout.

       If you pass lout != nullptr, current results are saved into this array.
       !!!Changes qso->in in-place!
    */
    static auto _lout = std::make_unique<double[]>(bins::NUMBER_OF_P_BANDS);
    if (lout == nullptr)
        lout = (o2 == nullptr) ? o1 : _lout.get();

    std::fill_n(lout, bins::NUMBER_OF_P_BANDS, 0);

    double dt = mytime::timer.getTime();

    // Evolve with Z
    #pragma omp parallel for
    for (auto &qso : quasars) {
        #pragma omp simd
        for (int i = 0; i < qso->N; ++i)
            qso->in[i] *= qso->growth[i];
    }

    /* Mesh part first: it rescales lout and subtracts the within-sightline
       pairs. With PP derivatives, it is the long-range part only. */
    if (use_yamamoto) {
        if (other != nullptr)
            throw std::runtime_error(
                "Yamamoto derivatives are not implemented for bilinear "
                "(other != nullptr) products.");
        multiplyDerivVectorsMeshYamamoto(lout);
    }
    else {
        multiplyDerivVectorsMesh(lout, other);
    }

    // Subtract the same-sightline contributions: Cross-forest estimator if
    // MaxConjGradSteps is 0 (BlockDiagonal Solution)
    if (!deriv_bd_table.empty())
        subtractDerivBD(lout);

    /* Short-range part between different sightlines. */
    if (bins::USE_PP_DERIVATIVES) {
        const int nmax = bins::NUMBER_OF_P_BANDS;
        #pragma omp parallel for reduction(+:lout[:nmax]) schedule(dynamic, 1)
        for (auto &qso : quasars)
            qso->multPpDerivative(p3d_model.get(), lout);
    }

    if (o2 != nullptr) {
        for (int i = 0; i < bins::NUMBER_OF_P_BANDS; ++i) {
            o1[i] += lout[i];
            o2[i] += lout[i] * lout[i];
        }
    }

    dt = mytime::timer.getTime() - dt;
    ++timings["mDeriv"].first;
    timings["mDeriv"].second += dt;
}


void Qu3DEstimator::subtractDerivBD(double *mesh_estimate) {
    static auto _lout = std::make_unique<double[]>(bins::NUMBER_OF_P_BANDS);
    double dt = mytime::timer.getTime();
    double *lout = _lout.get();
    std::fill_n(lout, bins::NUMBER_OF_P_BANDS, 0);

    /* Sum the pair histograms of all quasars, then contract with the table
       once: the contraction is linear and the same for every quasar. This
       streams the table once instead of once per quasar. */
    const int nr = deriv_bd_table.nodes();
    std::vector<double> Hsum(nr, 0.0);
    double *H = Hsum.data();

    #pragma omp parallel for reduction(+:H[:nr]) schedule(dynamic, 4)
    for (auto &qso : quasars)
        qso->histogramBD(deriv_bd_table, H);

    // BD pairs use mu = 1, so their histogram is common to every ell; zero
    // h_stride prevents contract() from offsetting H by ell * nodes().
    deriv_bd_table.contract(H, 0, 0, nr - 1, lout);
    cblas_dscal(bins::NUMBER_OF_P_BANDS, 1.0 / (2.0 * MY_PI * MY_PI), lout, 1);

    for (int i = 0; i < bins::NUMBER_OF_P_BANDS; ++i)
        mesh_estimate[i] -= lout[i];

    dt = mytime::timer.getTime() - dt;
    ++timings["mDerivBD"].first;
    timings["mDerivBD"].second += dt;
}


void Qu3DEstimator::estimatePower() {
    LOG::LOGGER.STD("Calculating power spectrum.\n");
    /* calculate Cinv . delta into y */
    conjugateGradientDescent();

    LOG::LOGGER.STD("  Multiplying with derivative matrices.\n");
    /* Evolve with Z, save C^-1 . v (in) into mesh  & FFT */
    multiplyDerivVectors(raw_power.get(), nullptr);

    result_file->write(raw_power.get(), bins::NUMBER_OF_P_BANDS, "FPOWER");
    result_file->flush();
    logTimings();
}


void Qu3DEstimator::filter() {
    if (mympi::this_pe != 0)
        return;

    std::copy_n(fisher.get(), bins::FISHER_SIZE, covariance.get());
    mxhelp::LAPACKE_InvertMatrixLU(covariance.get(), bins::NUMBER_OF_P_BANDS);
    cblas_dgemv(
        CblasRowMajor, CblasNoTrans, bins::NUMBER_OF_P_BANDS, bins::NUMBER_OF_P_BANDS,
        0.5, covariance.get(), bins::NUMBER_OF_P_BANDS,
        raw_power.get(), 1,
        0, filt_power.get(), 1);

    cblas_dgemv(
        CblasRowMajor, CblasNoTrans, bins::NUMBER_OF_P_BANDS, bins::NUMBER_OF_P_BANDS,
        0.5, covariance.get(), bins::NUMBER_OF_P_BANDS,
        raw_bias.get(), 1,
        0, filt_bias.get(), 1);
}


std::string _getFname(std::string x) {
    std::ostringstream buffer(process::FNAME_BASE, std::ostringstream::ate);
    buffer << x << '_' << mympi::this_pe << ".txt";
    return buffer.str();
}


void Qu3DEstimator::write() {
    if (mympi::this_pe != 0)
        return;

    std::string fname = _getFname("_p3d");
    FILE *toWrite = ioh::open_file(fname.c_str(), "w");

    specifics::printBuildSpecifics(toWrite);
    config.writeConfig(toWrite);

    fprintf(toWrite,
        "# -----------------------------------------------------------------\n"
        "# File Template\n# Nk\n"
        "# kperp | kz | P3D | e_P3D | Pfid | d | b | Fd | Fb\n"
        "# Nk     : Number of k bins\n"
        "# k      : k bin [h Mpc^-1]\n"
        "# l      : Multipole\n"
        "# P3D    : Estimated P3D [h^-3 Mpc^3]\n"
        "# e_P3D  : Gaussian error in estimated P3D [h^-3 Mpc^3]\n"
        "# d      : Power estimate before noise (b) subtracted [h^-3 Mpc^3]\n"
        "# b      : Noise estimate [h^-3 Mpc^3]\n"
        "# Fd     : d before Fisher\n"
        "# Fb     : b before Fisher\n"
        "# -----------------------------------------------------------------\n"
    );

    // if (damping_pair.first)
    //     fprintf(toWrite, "# Damped: True\n");
    // else
    //     fprintf(toWrite, "# Damped: False\n");

    // fprintf(toWrite, "# Damping constant: %.3e\n", damping_pair.second);
    fprintf(toWrite, "# %d\n", bins::NUMBER_OF_K_BANDS);
    fprintf(
        toWrite,
        "%14s %s %14s %14s %14s %14s %14s %14s\n", 
        "k", "l", "P3D", "e_P3D", "d", "b", "Fd", "Fb");

    for (int imu = 0; imu < bins::NUMBER_OF_MULTIPOLES; ++imu) {
        for (int ik = 0; ik < bins::NUMBER_OF_K_BANDS; ++ik) {
            size_t i = ik + bins::NUMBER_OF_K_BANDS * imu;
            int l = 2 * imu;
            double k = bins::KBAND_CENTERS[ik],
                   P3D = filt_power[i] - filt_bias[i],
                   e_P3D = sqrt(covariance[i * (bins::NUMBER_OF_P_BANDS + 1)]),
                   d = filt_power[i],
                   b = filt_bias[i],
                   Fd = raw_power[i],
                   Fb = raw_bias[i];
            fprintf(toWrite,
                    "%14e %d %14e %14e %14e %14e %14e %14e\n", 
                    k, l, P3D, e_P3D, d, b, Fd, Fb);
        }
    }

    fclose(toWrite);
    LOG::LOGGER.STD("P3D estimate saved as %s.\n", fname.c_str());

    fname = _getFname("_fisher");
    mxhelp::fprintfMatrix(
        fname.c_str(), fisher.get(),
        bins::NUMBER_OF_P_BANDS, bins::NUMBER_OF_P_BANDS);

    LOG::LOGGER.STD("Fisher matrix saved as %s.\n", fname.c_str());
}


#include "qu3d/optimal_qu3d_mc.cpp"
#include "qu3d/optimal_qu3d_extra.cpp"
