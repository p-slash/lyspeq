#ifndef COSMIC_QUASAR_H
#define COSMIC_QUASAR_H

#include <algorithm>
#include <cassert>
#include <cmath>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <memory>

#include "mathtools/matrix_helper.hpp"
#include "core/omp_manager.hpp"
#include "io/logger.hpp"
#include "io/qso_file.hpp"
#include "mathtools/real_field_3d.hpp"
#include "mathtools/vec3.hpp"

#include "qu3d/cosmology_3d.hpp"
#include "qu3d/contmarg_file.hpp"

// The shift of RA to have continous regions in the sky (for eBOSS: 1.0)
constexpr double ra_shift = 0.0;

namespace specifics {
    extern double MIN_RA, MAX_RA, MIN_DEC, MAX_DEC;
    static int DOWNSAMPLE_FACTOR;
}

template <class T>
struct CompareCosmicQuasarPtr {
    bool operator()(const T *lhs, const T *rhs) const {
        return lhs->qFile->id < rhs->qFile->id;
    }
};

#define myQsoDot(Q, X, Y) cblas_ddot(Q->N, Q->X, 1, Q->Y, 1);

class CosmicQuasar {
private:
    double _quasar_dist;
public:
    std::unique_ptr<qio::QSOFile> qFile;
    int N, fidx;
    /* qFile->wave becomes 1 + z */
    /* Cov . in = out, out should be compared to truth for inversion. */
    double *isig, *in, *out, *truth, *in_isig, *sc_eta;
    Vec3 vec;
    std::unique_ptr<float[]> r, chi;
    std::unique_ptr<double[]> y, Cy, residual, search, y_isig,
                              sod_cinv_eta, growth;
    std::unique_ptr<double[]> _rrmat, _icov;

    std::set<size_t> grid_indices;
    std::set<const CosmicQuasar*, CompareCosmicQuasarPtr<CosmicQuasar>> neighbors;
    size_t min_x_idx;

    CosmicQuasar(const qio::PiccaFile *pf, int hdunum) {
        qFile = std::make_unique<qio::QSOFile>(pf, hdunum);
        N = 0;

        qFile->readParameters();

        if (qFile->snr < specifics::MIN_SNR_CUT) {
            std::ostringstream err_msg;
            err_msg << "CosmicQuasar::CosmicQuasar::Low SNR in TARGETID "
                    << qFile->id;
            throw std::runtime_error(err_msg.str());
        }

        /* Will be reset in _shiftByMedianDec in optimal_qu3d.cpp */
        vec.setAngles(MY_PI / 2.0 - qFile->dec, qFile->ra + ra_shift);

        if ((vec.phi > specifics::MAX_RA) || (vec.phi < specifics::MIN_RA)) {
            std::ostringstream err_msg;
            err_msg << "CosmicQuasar::CosmicQuasar::Outside RA range in TARGETID "
                    << qFile->id;
            throw std::runtime_error(err_msg.str());
        }

        if ((qFile->dec > specifics::MAX_DEC) || (qFile->dec < specifics::MIN_DEC)) {
            std::ostringstream err_msg;
            err_msg << "CosmicQuasar::CosmicQuasar::Outside DEC range in TARGETID "
                    << qFile->id;
            throw std::runtime_error(err_msg.str());
        }

        qFile->readData();
        int num_outliers = qFile->maskOutliers();
        if (num_outliers > 0)
            LOG::LOGGER.STD(
                "WARNING::CosmicQuasar::CosmicQuasar::"
                "Found %d outlier pixels in %d.\n",
                num_outliers, qFile->id);

        qFile->cutBoundary(bins::Z_LOWER_EDGE, bins::Z_UPPER_EDGE);

        if (qFile->realSize() < 20) {
            std::ostringstream err_msg;
            err_msg << "CosmicQuasar::CosmicQuasar::No pixels in TARGETID "
                    << qFile->id;
            throw std::runtime_error(err_msg.str());
        }

        // Convert wave to 1 + z
        std::for_each(
            qFile->wave(), qFile->wave() + qFile->size(), [](double &ld) {
                ld = ld / LYA_REST;
            }
        );

        if (specifics::DOWNSAMPLE_FACTOR > 1)
            qFile->downsample(specifics::DOWNSAMPLE_FACTOR);

        N = qFile->size();
        isig = qFile->ivar();

        r = std::make_unique<float[]>(3 * N);
        chi = std::make_unique<float[]>(N);
        y = std::make_unique<double[]>(N);
        y_isig = std::make_unique<double[]>(N);
        Cy = std::make_unique<double[]>(N);
        residual = std::make_unique<double[]>(N);
        search = std::make_unique<double[]>(N);
        sod_cinv_eta = std::make_unique<double[]>(N);
        growth = std::make_unique<double[]>(N);

        // Convert to inverse sigma and weight deltas
        for (int i = 0; i < N; ++i) {
            isig[i] = sqrt(isig[i]);
            qFile->delta()[i] *= isig[i];
        }

        in = y.get();
        in_isig = y_isig.get();
        truth = qFile->delta();
        out = Cy.get();
        sc_eta = sod_cinv_eta.get();
    }
    CosmicQuasar(CosmicQuasar &&rhs) = delete;
    CosmicQuasar(const CosmicQuasar &rhs) = delete;
    void allocRmatAndCovMatrices() {
        _rrmat = std::make_unique<double[]>(N * N);
        _icov = std::make_unique<double[]>(N * N);
    }

    void project(double varlss, int order) {
        /* Assumes isig is ivar. */
        assert(order < 2 && order >= 0);

        double sum_weights = 0.0, mean_delta = 0.0;
        auto weights = std::make_unique<double[]>(N);
        auto log_lambda = std::make_unique<double[]>(N);

        for (int i = 0; i < N; ++i) {
            weights[i] = isig[i] / (1.0 + isig[i] * varlss * growth[i] * growth[i]);
            sum_weights += weights[i];
            mean_delta += truth[i] * weights[i];
        }

        mean_delta /= sum_weights;
        if (order == 0) {
            for (int i = 0; i < N; ++i)
                truth[i] -= mean_delta;
            return;
        }

        double mean_log_lambda = 0.0;
        for (int i = 0; i < N; ++i) {
            log_lambda[i] = log10(qFile->wave()[i]);
            mean_log_lambda += weights[i] * log_lambda[i];
        }
        mean_log_lambda /= sum_weights;
        for (int i = 0; i < N; ++i)
            log_lambda[i] -= mean_log_lambda;

        double sum_weights_ll = 0.0, mean_delta_ll = 0.0;
        for (int i = 0; i < N; ++i) {
            sum_weights_ll += weights[i] * log_lambda[i] * log_lambda[i];
            mean_delta_ll += weights[i] * log_lambda[i] * truth[i];
        }
        mean_delta_ll /= sum_weights_ll;

        for (int i = 0; i < N; ++i)
            truth[i] -= mean_delta + mean_delta_ll * log_lambda[i];
    }

    void write(fitsfile *fits_file) {
        /* Assumes isig is ivar. */
        int status = 0;
        constexpr int ncolumns = 3;
        #pragma GCC diagnostic push
        #pragma GCC diagnostic ignored "-Wwrite-strings"
        char *column_names[] = {"LAMBDA", "DELTA", "IVAR"};
        char *column_types[] = {"1D", "1D", "1D"};
        char *column_units[] = { "\0", "\0", "\0"};
        #pragma GCC diagnostic pop

        auto a_lambda = std::make_unique<double[]>(N);
        std::transform(
            qFile->wave(), qFile->wave() + N, a_lambda.get(),
            [](double ld) { return ld * LYA_REST; }
        );

        fits_create_tbl(
            fits_file, BINARY_TBL, N, ncolumns, column_names, column_types,
            column_units, std::to_string(qFile->id).c_str(), &status);
        ioh::checkFitsStatus(status);
        // Header keys
        fits_write_key(
            fits_file, TLONG, "TARGETID", &qFile->id, nullptr, &status);
        fits_write_key(
            fits_file, TDOUBLE, "Z", &qFile->z_qso, nullptr, &status);
        fits_write_key(
            fits_file, TDOUBLE, "RA", &qFile->ra, nullptr, &status);
        fits_write_key(
            fits_file, TDOUBLE, "DEC", &qFile->dec, nullptr, &status);
        fits_write_key(
            fits_file, TDOUBLE, "MEANRESO", &qFile->R_kms, nullptr, &status);
        fits_write_key(
            fits_file, TDOUBLE, "MEANSNR", &qFile->snr, nullptr, &status);
        ioh::checkFitsStatus(status);
        // Data
        fits_write_col(
            fits_file, TDOUBLE, 1, 1, 1, N, a_lambda.get(), &status);
        fits_write_col(
            fits_file, TDOUBLE, 2, 1, 1, N, truth, &status);
        fits_write_col(
            fits_file, TDOUBLE, 3, 1, 1, N, isig, &status);
        ioh::checkFitsStatus(status);
    }

    void setComovingDistances(
            const fidcosmo::ArinyoP3DModel *p3d_model, double radial
    ) {
        const fidcosmo::FlatLCDM *cosmo = p3d_model->getCosmoPtr();
        _quasar_dist = cosmo->getComovingDist(qFile->z_qso + 1.0);

        for (int i = 0; i < N; ++i) {
            double z1 = qFile->wave()[i];
            growth[i] = p3d_model->getRedshiftEvolution(z1);
            chi[i] = cosmo->getComovingDist(z1);
            #ifdef USE_SPHERICAL_DIST
            /* Spherical projection */
            r[0 + 3 * i] = chi[i] * vec.r[0];
            r[1 + 3 * i] = chi[i] * vec.r[1];
            r[2 + 3 * i] = chi[i] * vec.r[2];
            #else
            /* Equirectangular projection */
            r[0 + 3 * i] = vec.phi * radial;
            r[1 + 3 * i] = vec.theta * radial;
            r[2 + 3 * i] = chi[i];
            #endif
        }
    }

    void getSpectroWindowParams(
            const fidcosmo::FlatLCDM *cosmo, double &sigma, double &delta_r
    ) {
        /* Spectrograph window function params. Assumes r is set. */
        double mean_z1 = std::accumulate(qFile->wave(), qFile->wave() + N, 0.0) / N,
               Mpch2kms = cosmo->getHubble(mean_z1) / mean_z1;
        sigma = qFile->R_kms / Mpch2kms;
        delta_r = (chi[N - 1] - chi[0]) / (N - 1);
    }

    void dropIvar0Pixels() {
        // Dropping pixels with ivar=0 after setting spectro parameters may
        // help with better estimation of spectro window parameters. Also,
        // these pixels do not contribute to the signal and may cause numerical
        // issues in some cases. This is why this function is not called in
        // the constructor.
        std::vector<int> isig_zero_indices;
        for (int i = 0; i < N; ++i)
            if (isig[i] == 0)
                isig_zero_indices.push_back(i);

        if (isig_zero_indices.empty())
            return;

        int write = 0;
        for (int read = 0; read < N; ++read) {
            if (isig_zero_indices.end() == std::find(
                    isig_zero_indices.begin(), isig_zero_indices.end(),
                    read)
            ) {
                // keep this element
                isig[write] = isig[read];
                truth[write] = truth[read];
                growth[write] = growth[read];
                qFile->wave()[write] = qFile->wave()[read];
                chi[write] = chi[read];
                r[0 + 3 * write] = r[0 + 3 * read];
                r[1 + 3 * write] = r[1 + 3 * read];
                r[2 + 3 * write] = r[2 + 3 * read];
                ++write;
            }
        }
        N -= isig_zero_indices.size();
    }

    void getSumRadialDistance(
            const fidcosmo::FlatLCDM *cosmo,
            double &sum_chi_weights, double &sum_weights
    ) {
        for (int i = 0; i < N; ++i) {
            double ivar = isig[i] * isig[i];
            sum_chi_weights += cosmo->getComovingDist(qFile->wave()[i]) * ivar;
            sum_weights += ivar;
        }
    }

    void setInIsigNoMarg() {
        for (int i = 0; i < N; ++i)
            in_isig[i] = in[i] * isig[i] * growth[i];
    }

    void setInIsigWithMarg() {
        #ifdef DEBUG_IO
        try {
            assert(fidx == myomp::getThreadNum());
        #endif
        // -- core function
            double *rrmat = GL_RMAT[myomp::getThreadNum()].get();
            if (_rrmat)  rrmat = _rrmat.get();
            else  ioh::continuumMargFileHandler->read(N, qFile->id, rrmat);

            cblas_dsymv(CblasRowMajor, CblasUpper, N, 1.0,
                        rrmat, N, in, 1, 0, in_isig, 1);

            for (int i = 0; i < N; ++i)
                in_isig[i] *= isig[i] * growth[i];
        // --
        #ifdef DEBUG_IO
        }
        catch (std::exception& e) {
            LOG::LOGGER.ERR(
                "CosmicQuasar::setInIsigWithMarg::%d-%d::%s\n",
                fidx, myomp::getThreadNum(), e.what());
        }
        #endif
    }

    double* multInputWithMarg(const double *input) {
        /* Output is in_isig */
        #ifdef DEBUG_IO
        try {
            assert(fidx == myomp::getThreadNum());
        #endif
        // -- core function
            double *rrmat = GL_RMAT[myomp::getThreadNum()].get();
            if (_rrmat)  rrmat = _rrmat.get();
            else  ioh::continuumMargFileHandler->read(N, qFile->id, rrmat);
            cblas_dsymv(CblasRowMajor, CblasUpper, N, 1.0,
                        rrmat, N, input, 1, 0, in_isig, 1);
        // --
        #ifdef DEBUG_IO
        }
        catch (std::exception& e) {
            LOG::LOGGER.ERR(
                "CosmicQuasar::multInputWithMarg::%d-%d::%s\n",
                fidx, myomp::getThreadNum(), e.what());
        }
        #endif

        return rrmat;
    }

    void multInvCov(
            const fidcosmo::ArinyoP3DModel *p3d_model,
            const double *input, double *output,
            bool small_scale=false, double alpha=0, double s=1.0
    ) {
        double varlss = p3d_model->getVarLss();
        auto appDiagonalEst = [this, varlss](const double *x_, double *y_) {
            for (int i = 0; i < N; ++i) {
                double isigG = isig[i] * growth[i];
                y_[i] = x_[i] / (1.0 + isigG * isigG * varlss);
            }
        };

        double *ccov = GL_CCOV[myomp::getThreadNum()].get();
        if (small_scale)
            setCov_S(p3d_model, ccov, alpha, s);
        else
            setCov(p3d_model, ccov);

        std::copy_n(input, N, output);
        lapack_int info = LAPACKE_dposv(LAPACK_ROW_MAJOR, 'U', N, 1,
                                        ccov, N, output, 1);
        if (info != 0) {
            LOG::LOGGER.STD("Error in CosmicQuasar::multInvCov::LAPACKE_dposv.\n");
            appDiagonalEst(input, output);
        }
    }

    double multDerivativeBD(
            const DiscreteCubicInterpolation1D *interp
    ) {
        double *ccov = GL_CCOV[myomp::getThreadNum()].get();
        double dia = interp->get()[0];
        for (int i = 0; i < N; ++i) {
            ccov[i * (N + 1)] = dia;
            for (int j = i + 1; j < N; ++j) {
                float rz = chi[j] - chi[i];
                ccov[j + i * N] = interp->evaluate(rz);
            }
        }
        return mxhelp::my_cblas_dsymvdot(in_isig, ccov, search.get(), N);
    }

    void subtractDerivBDFromTruthIsig(
            const RealField3D &mesh, const DiscreteCubicInterpolation1D *interp
    ) {
        for (int i = 0; i < N; ++i)
            truth[i] = mesh.forwardInterpolate(r.get() + 3 * i);

        double *ccov = GL_CCOV[myomp::getThreadNum()].get();
        double dia = interp->get()[0];
        for (int i = 0; i < N; ++i) {
            ccov[i * (N + 1)] = dia;
            for (int j = i + 1; j < N; ++j) {
                float rz = chi[j] - chi[i];
                ccov[j + i * N] = interp->evaluate(rz);
            }
        }
        // Will need the input +- 1 x growth here which is in residual
        cblas_dsymv(CblasRowMajor, CblasUpper, N, -1.0,
                    ccov, N, residual.get(), 1, 1.0, truth, 1);

        for (int i = 0; i < N; ++i)
            truth[i] *= isig[i] * growth[i];

    }

    void cacheCholeskyCov(
            const fidcosmo::ArinyoP3DModel *p3d_model, bool cmarg=false,
            bool small_scale=false, double alpha=0, double s=1.0
    ) {
        double *ccov = _icov.get();
        if (small_scale)  setCov_S(p3d_model, ccov, alpha, s);
        else  setCov(p3d_model, ccov);

        if (cmarg) {
            double di = small_scale ? alpha - 1.0 / s : 1.0;
            for (int i = 0; i < N; ++i)
                ccov[(N + 1) * i] -= di;
            mxhelp::copyUpperToLower(ccov, N);

            cblas_dsymm(
                CblasRowMajor, CblasLeft, CblasUpper,
                N, N, 1., _rrmat.get(), N,
                ccov, N,
                0, GL_CCOV[myomp::getThreadNum()].get(), N);
            cblas_dsymm(
                CblasRowMajor, CblasRight, CblasUpper,
                N, N, 1., _rrmat.get(), N,
                GL_CCOV[myomp::getThreadNum()].get(), N,
                0, ccov, N);

            for (int i = 0; i < N; ++i)
                ccov[(N + 1) * i] += di;
        }

        lapack_int info = LAPACKE_dpotrf(LAPACK_ROW_MAJOR, 'U', N, ccov, N);
        if (info != 0)
            LOG::LOGGER.ERR("Error in CosmicQuasar::cacheCholeskyCov::LAPACKE_dpotrf.\n");
    }

    void solveCachedCholesky(const double *input, double *output) {
        std::copy_n(input, N, output);
        LAPACKE_dpotrs(LAPACK_ROW_MAJOR, 'U', N, 1, _icov.get(), N, output, 1);
    }

    void interpMesh2Out(const RealField3D &mesh) {
        for (int i = 0; i < N; ++i)
            out[i] = mesh.forwardInterpolate(r.get() + 3 * i);
    }

    void interpMesh2TruthIsig(const RealField3D &mesh) {
        for (int i = 0; i < N; ++i)
            truth[i] = isig[i] * growth[i] * mesh.forwardInterpolate(r.get() + 3 * i);
    }

    void interpAddMesh2TruthIsig(const RealField3D &mesh) {
        for (int i = 0; i < N; ++i)
            truth[i] += isig[i] * growth[i] * mesh.forwardInterpolate(r.get() + 3 * i);
    }

    /* overwrite qFile->delta */
    void fillRngNoise(MyRNG &rng) {
        rng.fillVectorNormal(truth, N);
    }

    void blockRandom(MyRNG &rng, const fidcosmo::ArinyoP3DModel *p3d_model) {
        double *ccov = GL_CCOV[myomp::getThreadNum()].get();
        setCov(p3d_model, ccov);
        rng.fillVectorNormal(truth, N);
        LAPACKE_dpotrf(LAPACK_ROW_MAJOR, 'U', N, ccov, N);
        cblas_dtrmv(CblasRowMajor, CblasUpper, CblasNoTrans, CblasNonUnit,
                    N, ccov, N, truth, 1);
    }

    void addBlockRandom(MyRNG &rng, const fidcosmo::ArinyoP3DModel *p3d_model) {
        double *ccov = GL_CCOV[myomp::getThreadNum()].get();

        setCov_S(p3d_model, ccov);
        LAPACKE_dpotrf(LAPACK_ROW_MAJOR, 'U', N, ccov, N);
        /*if (info != 0) {
            LOG::LOGGER.STD("Error in CosmicQuasar::blockRandom::LAPACKE_dpotrf");
        }*/
        rng.fillVectorNormal(sc_eta, N);
        cblas_dtrmv(CblasRowMajor, CblasUpper, CblasNoTrans, CblasNonUnit,
                    N, ccov, N, sc_eta, 1);

        for (int i = 0; i < N; ++i)
            truth[i] += sc_eta[i];
    }

    void multSqrtCov(const fidcosmo::ArinyoP3DModel *p3d_model) {
        /* Multiply 0.25 * A_BD^1/2 *truth and A_BD^1/2 *in.
           *truth is overwritten.
           Uses *out and *in_isig
        */
        double *ccov = GL_CCOV[myomp::getThreadNum()].get(),
               *rrmat = GL_RMAT[myomp::getThreadNum()].get();

        setCov_S(p3d_model, ccov);
        mxhelp::LAPACKE_sym_posdef_sqrt(ccov, N, in_isig, rrmat);
        cblas_dsymv(CblasRowMajor, CblasUpper, N, 1.0,
                    ccov, N, in, 1, 0, out, 1);
        std::copy_n(out, N, in);

        cblas_dsymv(CblasRowMajor, CblasUpper, N, 0.25,
                    ccov, N, truth, 1, 0, out, 1);
        std::swap(truth, out);
    }

    void multIsigInVector() {
        for (int i = 0; i < N; ++i)
            in[i] *= isig[i];
    }

    void findGridPoints(const RealField3D &mesh) {
        min_x_idx = round(r[0] / mesh.dx[0]);
        for (int i = 0; i < N; ++i) {
            min_x_idx = std::min(
                min_x_idx, size_t(round(r[3 * i] / mesh.dx[0])));
            grid_indices.insert(mesh.getNgpIndex(r.get() + 3 * i));
        }
    }

    std::set<size_t> findNeighborPixels(
            const RealField3D &mesh, double radius
    ) {
        std::vector<size_t> neighboring_pixels;
        for (const size_t &i : grid_indices) {
            auto other = mesh.findNeighboringPixels(i, radius);
            neighboring_pixels.reserve(neighboring_pixels.size() + other.size());
            std::move(other.begin(), other.end(),
                      std::back_inserter(neighboring_pixels));
            other.clear();
        }

        std::set<size_t> unique_neighboring_pixels(
            neighboring_pixels.begin(), neighboring_pixels.end());
        return unique_neighboring_pixels;
    }

    void trimNeighbors(
            double radius2, double radial,
            float ratio=0.1, double sep_arcsec=20.0,
            float dist_Mpch=40.0, bool remove_low_overlap=false,
            bool remove_identicals=false
    ) {
        /* Removes neighbors with low overlap and self. Also removes neighbors
        that are suspected be identical. Correct way to tackle identical
        objects would be to coadd them, but this is hard and left for later.
        */
        /* Removes self from neighbors. Self will be treated specially. */
        neighbors.erase(this);

        if (remove_identicals) {
            auto isSameQuasar = [this, &sep_arcsec, &dist_Mpch](
                    const CosmicQuasar* const &q
            ) {
                double sep = acos(vec.cos_angle(q->vec)) * 3600.0 * 180.0 / MY_PI;

                double delta_dis = fabs(_quasar_dist - q->_quasar_dist);
                return (sep < sep_arcsec) && (delta_dis < dist_Mpch);
            };

            std::erase_if(neighbors, isSameQuasar);
        }

        auto lowOverlap =
            [this, &radius2, &radial, &ratio, &remove_low_overlap](
                const CosmicQuasar* const &q
        ) {
            int M = q->N, ninc_i = 0, ninc_j = 0;
            std::set<int> jdxs;

            #ifdef USE_SPHERICAL_DIST
                double cos_sep_m1 = vec.cos_angle(q->vec);
                cos_sep_m1 = 2.0 * (1.0 - cos_sep_m1);
            #else
                double ddec = vec.theta - q->vec.theta,
                       dra = vec.phi - q->vec.phi;
                double rperp2 = radial * radial * (ddec * ddec + dra * dra);
                if (rperp2 > radius2)
                    return true;
                float rz_max = sqrt(radius2 - rperp2);
            #endif

            for (int i = 0; i < N; ++i) {
                bool _in_i = false;
                for (int j = 0; j < M; ++j) {
                    #ifdef USE_SPHERICAL_DIST
                        double dChi = chi[i] - q->chi[j],
                               eChi = chi[i] * q->chi[j];
                        double r2 = eChi * (dChi * dChi / eChi + cos_sep_m1);

                        if (r2 <= radius2) {
                            jdxs.insert(j);
                            _in_i = true;
                        }
                    #else
                        float rz = fabsf(q->r[3 * j + 2] - r[3 * i + 2]);
                        if (rz < rz_max) {
                            jdxs.insert(j);
                            _in_i = true;
                        }
                    #endif
                }

                if (_in_i)
                    ++ninc_i;
            }

            ninc_j = jdxs.size();
            bool low_overlap = remove_low_overlap;
            low_overlap &= ninc_i < (N * ratio) || ninc_j < (M * ratio);
            low_overlap |= ninc_i == 0;

            return low_overlap;
        };

        std::erase_if(neighbors, lowOverlap);
    }

    void constructMarginalization(int order) {
        /* assumes order >= 0 */
        int nvecs = order + 1;

        double *ccov = GL_CCOV[myomp::getThreadNum()].get(),
               *rrmat = GL_RMAT[myomp::getThreadNum()].get();

        auto Emat = std::make_unique<double[]>(nvecs * nvecs);
        std::vector<std::unique_ptr<double[]>> uvecs(nvecs);
        for (int a = 0; a < nvecs; ++a)
            uvecs[a] = std::make_unique<double[]>(N);

        std::copy_n(isig, N, uvecs[0].get());  // Zeroth order
        for (int a = 1; a < nvecs; ++a)
            for (int i = 0; i < N; ++i)
                uvecs[a][i] = isig[i] * fast_pow(log(qFile->wave()[i]), a);

        for (int a = 0; a < nvecs; ++a)
            mxhelp::normalize_vector(N, uvecs[a].get());

        for (int a = 0; a < nvecs; ++a) {
            for (int b = 0; b < nvecs; ++b) {
                Emat[b + a * nvecs] = cblas_ddot(
                    N, uvecs[a].get(), 1, uvecs[b].get(), 1);

                // if (a == b)
                // assert(fabs(Emat[a * (1 + nvecs)] - 1.0) < DOUBLE_EPSILON);
            }
        }

        mxhelp::LAPACKE_InvertMatrixLU(Emat.get(), nvecs);

        // Get (N + Sigma)^(-1)
        std::fill_n(ccov, N * N, 0);
        for (int i = 0; i < N; ++i)
            ccov[i * (N + 1)] = 1.0;
        for (int a = 0; a < nvecs; ++a)
            for (int b = 0; b < nvecs; ++b)
                cblas_dger(CblasRowMajor, N, N, -1.0 * Emat[b + a * nvecs],
                           uvecs[a].get(), 1, uvecs[b].get(), 1, ccov, N);

        mxhelp::LAPACKE_sym_posdef_sqrt(ccov, N, uvecs[0].get(), rrmat);
        mxhelp::copyUpperToLower(ccov, N);

        ioh::continuumMargFileHandler->write(ccov, N, qFile->id, fidx);
    }

    void setCov(const fidcosmo::ArinyoP3DModel *p3d_model, double *ccov) {
        for (int i = 0; i < N; ++i) {
            double isigG = isig[i] * growth[i];

            ccov[i * (N + 1)] = 1.0 + p3d_model->getVarLss() * isigG * isigG;

            for (int j = i + 1; j < N; ++j) {
                float rz = chi[j] - chi[i];
                double isigG_ij = isigG * isig[j] * growth[j];
                ccov[j + i * N] = p3d_model->evalCorrFunc1dT(rz) * isigG_ij;
            }
        }
    }

    /**
     * @brief Construct the small-scale covariance matrix for this quasar's pixels.
     *
     * This function fills the provided ccov array with the covariance matrix for the quasar's pixels,
     * using a small-scale model ("S"), as defined by the provided cosmological model.
     * The diagonal and off-diagonal elements are set using the 1D small-scale correlation function.
     *
     * @param p3d_model Pointer to the cosmological model providing correlation functions and variances.
     * @param ccov Pointer to a pre-allocated (N x N) array to be filled with the covariance matrix.
     * @param alpha Optional additive constant for the diagonal (default 0).
     * @param s Optional scaling factor for the entire matrix (default 1.0).
     *
     * Diagonal: ccov[i * (N + 1)] = alpha + (1 + Var1dS * isig[i]^2 * growth[i]^2) / s
     * Off-diagonal: ccov[j + i * N] = CorrFunc1dS(chi[j] - chi[i]) * isig[i] * growth[i] * isig[j] * growth[j] / s
     */
    void setCov_S(
            const fidcosmo::ArinyoP3DModel *p3d_model, double *ccov,
            double alpha=0, double s=1.0
    ) {
        for (int i = 0; i < N; ++i) {
            double isigG = isig[i] * growth[i];

            ccov[i * (N + 1)] =
                alpha + (1.0 + p3d_model->getVar1dS() * isigG * isigG) / s;

            for (int j = i + 1; j < N; ++j) {
                float rz = chi[j] - chi[i];
                double isigG_ij = isigG * isig[j] * growth[j];
                ccov[j + i * N] = p3d_model->evalCorrFunc1dS(rz) * isigG_ij / s;
            }
        }
    }

    void setCrossCov(
            const CosmicQuasar *q, const fidcosmo::ArinyoP3DModel *p3d_model,
            double radial, double *ccov
    ) const {
        int M = q->N;

        #ifdef USE_SPHERICAL_DIST
        double cos_sep = vec.cos_angle(q->vec);
        float cos_half = sqrt((1.0 + cos_sep) / 2.0),
              sin_half = sqrt((1.0 - cos_sep) / 2.0);

        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < M; ++j) {
                float rperp = (q->chi[j] + chi[i]) * sin_half,
                      rz = fabsf(q->chi[j] - chi[i]) * cos_half;
                ccov[j + i * M] = p3d_model->evalCorrFunc2dS(rperp, rz);
            }
        }
        #else
        double ddec = vec.theta - q->vec.theta,
               dra = vec.phi - q->vec.phi;
        float rperp = radial * sqrt(ddec * ddec + dra * dra);

        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < M; ++j) {
                float rz = fabsf(q->chi[j] - chi[i]);
                ccov[j + i * M] = p3d_model->evalCorrFunc2dS(rperp, rz);
            }
        }
        #endif
    }

    void multCovNeighbors(
            const fidcosmo::ArinyoP3DModel *p3d_model, double radial,
            bool include_self=true
    ) {
        /* We cannot use symmetry (update neighbor's out with C^T) here
           since it will cause race condition for the neighboring quasar.

        Impossible (self is always included)
        if (neighbors.empty())
            return;

        Single precision ccov (and DiscreteInterpolation2D) does not yield
        significant speed improvement. They result in numerical instability.
        */
        double *ccov = GL_CCOV[myomp::getThreadNum()].get();

        /* Multiply self */
        if (include_self) {
            for (int i = 0; i < N; ++i) {
                ccov[i * (N + 1)] = p3d_model->getVar1dS();

                for (int j = i + 1; j < N; ++j) {
                    float rz = chi[j] - chi[i];
                    ccov[j + i * N] = p3d_model->evalCorrFunc1dS(rz);
                }
            }
            cblas_dsymv(CblasRowMajor, CblasUpper, N, 1.0,
                        ccov, N, in_isig, 1, 1.0, out, 1);
        }

        /* Multiply others */
        for (const CosmicQuasar* q : neighbors) {
            setCrossCov(q, p3d_model, radial, ccov);
            int M = q->N;

            cblas_dgemv(CblasRowMajor, CblasNoTrans, N, M, 2.0,
                        ccov, M, q->in_isig, 1, 1.0, out, 1);
        }
    }

    void multCovNeighborsOnly(
            const fidcosmo::ArinyoP3DModel *p3d_model, double radial
    ) {
        /* See comments in multCovNeighbors. Check for neighbors outside this
           function. */
        double *ccov = GL_CCOV[myomp::getThreadNum()].get();

        for (const CosmicQuasar* q : neighbors) {
            setCrossCov(q, p3d_model, radial, ccov);
            int M = q->N;

            cblas_dgemv(CblasRowMajor, CblasNoTrans, N, M, 2.0,
                        ccov, M, q->in_isig, 1, 1.0, out, 1);
        }
    }

    void setCrossDerivative(
            const CosmicQuasar *q, const fidcosmo::ArinyoP3DModel *p3d_model,
            int ell, int ik, double *ccov
    ) const {
        static const double *kedges = bins::KBAND_EDGES.data();
        int M = q->N;

        #ifdef USE_SPHERICAL_DIST
        float cos_sep = vec.cos_angle(q->vec),
              sin_half2 = std::max(0.0f, (1.0f - cos_sep) / 2.0f),
              cos_half = sqrtf((1.0f + cos_sep) / 2.0f);

        for (int i = 0; i < N; ++i) {
            float a = 4.0f * sin_half2 * chi[i];
            for (int j = 0; j < M; ++j) {
                float dchi = q->chi[j] - chi[i];
                float r = sqrtf(dchi * dchi + a * q->chi[j]) + 1e-10f,
                      rz = fabsf(dchi) * cos_half,
                      mu = rz / r;

                ccov[j + i * M] = legendre(2 * ell, mu) * p3d_model->evalDerivative(
                    ell, r, kedges[ik], kedges[ik + 1]);
            }
        }
        #else
        throw std::runtime_error(
            "CosmicQuasar::setCrossDerivative: Equirectangular projection not implemented yet.");
        #endif
    }

    void multPpDerivative(
            const fidcosmo::ArinyoP3DModel *p3d_model, double *outbins
    ) {
        #ifdef USE_SPHERICAL_DIST
        const int Ntotal = p3d_model->getNtotal();
        const int Nk = p3d_model->getNk();
        // Factor 2 accounts for the symmetric (q, this) pairs.
        constexpr double norm = 2.0 / (2.0 * MY_PI * MY_PI);
        const float rmax = p3d_model->getRmax();
        static auto acc = std::make_unique<double[]>(Ntotal);

        std::fill_n(acc.get(), Ntotal, 0.0);

        for (const CosmicQuasar* q : neighbors) {
            float cos_sep = vec.cos_angle(q->vec),
                  sin_half2 = std::max(0.0f, (1.0f - cos_sep) / 2.0f),
                  cos_half = sqrtf((1.0f + cos_sep) / 2.0f);
            int M = q->N;

            for (int i = 0; i < N; ++i) {
                float a = 4.0f * sin_half2 * chi[i];
                for (int j = 0; j < M; ++j) {
                    float dchi = q->chi[j] - chi[i];
                    float r = sqrtf(dchi * dchi + a * q->chi[j]) + 1e-10f;
                    if (r >= rmax)  continue;

                    float mu = fabsf(dchi) * cos_half / r;
                    p3d_model->accumulateDerivative(
                        r, mu, in[i] * q->in[j], acc.get());
                }
            }
        }

        for (int i = 0; i < Ntotal; ++i)
            outbins[i] += norm * acc[i];
        #else
        throw std::runtime_error(
            "CosmicQuasar::multPpDerivative: Equirectangular projection not implemented yet.");
        #endif
    }

    static void allocCcov(size_t size) {
        GL_CCOV.resize(myomp::getMaxNumThreads());
        for (auto it = GL_CCOV.begin(); it != GL_CCOV.end(); ++it)
            *it = std::make_unique<double[]>(size);
    }

    static void allocRrmat(size_t size) {
        GL_RMAT.resize(myomp::getMaxNumThreads());
        for (auto it = GL_RMAT.begin(); it != GL_RMAT.end(); ++it)
            *it = std::make_unique<double[]>(size);
    }

private:
    inline static std::vector<std::unique_ptr<double[]>> GL_CCOV, GL_RMAT;
};

#endif
