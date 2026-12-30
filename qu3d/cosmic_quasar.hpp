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
#include "qu3d/neighbor_search.hpp"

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
enum class BDScale { Small, Large, Total };
/* 1D CF table of a scale: S small, L = T - S long, T total. */
template <BDScale scale>
static inline const DiscreteCubicInterpolation1D* _whichBDInterp1D(
        const fidcosmo::ArinyoP3DModel *p3d_model
) {
    if constexpr (scale == BDScale::Small)
        return p3d_model->getInterp1D_S();
    else if constexpr (scale == BDScale::Large)
        return p3d_model->getInterp1D_L();
    else {
        static_assert(scale == BDScale::Total, "Unsupported BDScale.");
        return p3d_model->getInterp1D_T();
    }
}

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

    /* Neighbours q with q->qFile->id < qFile->id (each pair is stored once),
       sorted by id so that sums over neighbours are deterministic. */
    std::vector<const CosmicQuasar*> neighbors;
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
                "Found %d outlier pixels in %ld.\n",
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
            const double *rrmat = loadRmat();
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

    const double* multInputWithMarg(const double *input) {
        /* Output is in_isig */
        #ifdef DEBUG_IO
        try {
            assert(fidx == myomp::getThreadNum());
        #endif
        // -- core function
            const double *rrmat = loadRmat();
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

    template <BDScale scale>
    void multInvCov(
            const fidcosmo::ArinyoP3DModel *p3d_model,
            const double *input, double *output,
            double alpha=0, double s=1.0
    ) {
        double *ccov = GL_CCOV[myomp::getThreadNum()].get();
        setCov<scale>(p3d_model, ccov, alpha, s);

        std::copy_n(input, N, output);
        lapack_int info = LAPACKE_dposv(LAPACK_ROW_MAJOR, 'U', N, 1,
                                        ccov, N, output, 1);
        if (info != 0) {
            LOG::LOGGER.ERR(
                "CosmicQuasar::multInvCov::LAPACKE_dposv failed for %ld "
                "with info = %d. Using the diagonal.\n", qFile->id, info);
            const double var = _whichBDInterp1D<scale>(p3d_model)->get()[0];
            for (int i = 0; i < N; ++i) {
                double isigG = isig[i] * growth[i];
                double diag = alpha + (1.0 + var * isigG * isigG) / s;
                output[i] = input[i] / diag;
            }
        }
    }

    /* output = R (I + R S R)^-1 R . input, where A = I + S is the
       within-sightline block (setCov) and R = I - U (U^T U)^-1 U^T projects out
       the continuum templates U = isig x log(1 + z)^a, a = 0..order
       (constructMarginalization). R is not needed, because this is equal to
         W = A^-1 - A^-1 U (U^T A^-1 U)^-1 U^T A^-1.
       order < 0 means W = A^-1. */
    template <BDScale scale>
    void multInvCovExactMarg(
            const fidcosmo::ArinyoP3DModel *p3d_model,
            const double *input, double *output, int order
    ) {
        const int nvecs = std::max(0, order + 1), nrhs = nvecs + 1;
        double *ccov = GL_CCOV[myomp::getThreadNum()].get();
        setCov<scale>(p3d_model, ccov);

        /* Orthonormal templates (twice is enough Gram-Schmidt), centered in
           log(1 + z) for stability. The span is the same as U. */
        std::vector<double> U(nvecs * N);
        const double x0 = log(qFile->wave()[N / 2]);
        for (int a = 0; a < nvecs; ++a) {
            double *u = U.data() + a * N;
            for (int i = 0; i < N; ++i)
                u[i] = isig[i] * fast_pow(log(qFile->wave()[i]) - x0, a);
            mxhelp::normalize_vector(N, u);
            /* Doing the projection pass twice helps reduce floating-point
               residuals, improving orthogonality. */
            for (int rep = 0; rep < 2; ++rep) {
                for (int b = 0; b < a; ++b) {
                    const double *v = U.data() + b * N;
                    cblas_daxpy(N, -cblas_ddot(N, v, 1, u, 1), v, 1, u, 1);
                }
                mxhelp::normalize_vector(N, u);
            }
        }

        /* Solve A . X = [input, U]. Row-major, column 0 is the input. */
        std::vector<double> X(N * nrhs);
        for (int i = 0; i < N; ++i) {
            X[i * nrhs] = input[i];
            for (int a = 0; a < nvecs; ++a)
                X[i * nrhs + a + 1] = U[i + a * N];
        }

        lapack_int info = LAPACKE_dposv(LAPACK_ROW_MAJOR, 'U', N, nrhs,
                                        ccov, N, X.data(), nrhs);
        if (info != 0) {
            // Same diagonal as the fallback of blockRandom.
            LOG::LOGGER.ERR(
                "CosmicQuasar::multInvCovExactMarg::LAPACKE_dposv failed for "
                "%ld with info = %d. Using the diagonal.\n", qFile->id, info);
            const double var = _whichBDInterp1D<scale>(p3d_model)->get()[0];
            for (int i = 0; i < N; ++i) {
                double isigG = isig[i] * growth[i];
                double diag = 1.0 + var * isigG * isigG;
                X[i * nrhs] = input[i] / diag;
                for (int a = 0; a < nvecs; ++a)
                    X[i * nrhs + a + 1] = U[i + a * N] / diag;
            }
        }

        cblas_dcopy(N, X.data(), nrhs, output, 1);
        if (nvecs == 0)  return;

        std::vector<double> UtAiU(nvecs * nvecs), coef(nvecs);
        for (int a = 0; a < nvecs; ++a) {
            const double *u = U.data() + a * N;
            coef[a] = cblas_ddot(N, u, 1, X.data(), nrhs);
            for (int b = 0; b < nvecs; ++b)
                UtAiU[b + a * nvecs] =
                    cblas_ddot(N, u, 1, X.data() + b + 1, nrhs);
        }
        info = LAPACKE_dposv(LAPACK_ROW_MAJOR, 'U', nvecs, 1,
                             UtAiU.data(), nvecs, coef.data(), 1);
        if (info != 0)
            throw std::runtime_error(
                "CosmicQuasar::multInvCovExactMarg: singular templates.");
        for (int a = 0; a < nvecs; ++a)
            cblas_daxpy(N, -coef[a], X.data() + a + 1, nrhs, output, 1);
    }

    /* Within-sightline (BD) pair histogram. Every pair (i, j) on this
       sightline has mu = 1, so P_2ell(mu) = 1 and one histogram in r serves
       all multipoles. Adds sum_ij in_i in_j w(r_ij) into H (size T.nodes()),
       so that the BD derivative is
           outbins[ell * Nk + ik] = T.contract(H) / (2 pi^2).
       The contraction is linear and the same for every quasar, so callers
       sum H over quasars and contract once (Qu3DEstimator::subtractDerivBD).
       in is multiplied by growth in multiplyDerivVectors. */
    void histogramBD(const RadialDerivTable &T, double *H) const {
        double w[4];

        // Diagonal: r = 0 lands on node 0 with weights (1, 0, 0, 0).
        for (int i = 0; i < N; ++i)
            H[0] += in[i] * in[i];

        // Off-diagonal: (i, j) and (j, i). chi is sorted, so r >= 0.
        for (int i = 0; i < N; ++i) {
            const double ci = 2.0 * in[i];
            for (int j = i + 1; j < N; ++j) {
                const double r = chi[j] - chi[i], c = ci * in[j];
                double *h = H + T.weights(r, w);
                h[0] += c * w[0];
                h[1] += c * w[1];
                h[2] += c * w[2];
                h[3] += c * w[3];
            }
        }
    }

    /* truth = isig * growth * (forwardInterpolate(mesh) - D_jj . residual),
       where D_jj is the within-sightline derivative matrix of band jj:
       D_ij = T(ell, ik, |chi_i - chi_j|) / (2 pi^2).
       residual holds the input +- 1 x growth. */
    void subtractDerivBDFromTruthIsig(
            const RealField3D &mesh, const RadialDerivTable &T, int jj
    ) {
        constexpr double norm = 1.0 / (2.0 * MY_PI * MY_PI);
        const int ell = jj / T.nk(), ik = jj % T.nk();
        const double *res = residual.get();

        for (int i = 0; i < N; ++i)
            truth[i] = mesh.forwardInterpolate(r.get() + 3 * i);

        const double dia = norm * T.eval(ell, ik, 0);
        for (int i = 0; i < N; ++i) {
            truth[i] -= dia * res[i];
            for (int j = i + 1; j < N; ++j) {
                const double c = norm * T.eval(ell, ik, fabs(chi[j] - chi[i]));
                truth[i] -= c * res[j];
                truth[j] -= c * res[i];
            }
        }

        for (int i = 0; i < N; ++i)
            truth[i] *= isig[i] * growth[i];
    }

    void interpMesh2Out(const RealField3D &mesh) {
        for (int i = 0; i < N; ++i)
            out[i] = mesh.forwardInterpolate(r.get() + 3 * i);
    }
    void accMesh2Out(const RealField3D &mesh) {
        for (int i = 0; i < N; ++i)
            out[i] += mesh.forwardInterpolate(r.get() + 3 * i);
    }

    void interpMesh2TruthIsig(const RealField3D &mesh) {
        for (int i = 0; i < N; ++i)
            truth[i] = isig[i] * growth[i] * mesh.forwardInterpolate(r.get() + 3 * i);
    }

    void interpAddMesh2TruthIsig(const RealField3D &mesh, double w=1.0) {
        for (int i = 0; i < N; ++i)
            truth[i] += w * isig[i] * growth[i] * mesh.forwardInterpolate(r.get() + 3 * i);
    }

    /* overwrite qFile->delta */
    void fillRngNoise(MyRNG &rng) {
        rng.fillVectorNormal(truth, N);
    }

    template <BDScale scale = BDScale::Total>
    void blockRandom(MyRNG &rng, const fidcosmo::ArinyoP3DModel *p3d_model) {
        double *ccov = GL_CCOV[myomp::getThreadNum()].get();
        setCov<scale>(p3d_model, ccov);
        rng.fillVectorNormal(truth, N);
        lapack_int info = LAPACKE_dpotrf(LAPACK_ROW_MAJOR, 'U', N, ccov, N);
        if (info != 0) {
            LOG::LOGGER.ERR(
                "CosmicQuasar::blockRandom::LAPACKE_dpotrf failed for "
                "%ld with info = %d. Using the diagonal.\n", qFile->id, info);
            const double var = _whichBDInterp1D<scale>(p3d_model)->get()[0];
            for (int i = 0; i < N; ++i) {
                double isigG = isig[i] * growth[i];
                truth[i] *= sqrt(1.0 + var * isigG * isigG);
            }
            return;
        }
        cblas_dtrmv(CblasRowMajor, CblasUpper, CblasTrans, CblasNonUnit,
                    N, ccov, N, truth, 1);
    }

    void multSqrtCov(const fidcosmo::ArinyoP3DModel *p3d_model) {
        /* Multiply 0.25 * A_BD^1/2 *truth and A_BD^1/2 *in.
           *truth is overwritten.
           Uses *out and *in_isig
        */
        double *ccov = GL_CCOV[myomp::getThreadNum()].get(),
               *rrmat = GL_RMAT[myomp::getThreadNum()].get();

        setCov<BDScale::Small>(p3d_model, ccov);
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
        /* Only the minimum x index is kept; it orders quasars for locality. */
        min_x_idx = round(r[0] / mesh.dx[0]);
        for (int i = 0; i < N; ++i)
            min_x_idx = std::min(
                min_x_idx, size_t(round(r[3 * i] / mesh.dx[0])));
    }

    /* True if q is a neighbour: at least one pixel pair closer than
       sqrt(radius2). Optionally removes pairs with low overlap or suspected
       identical objects (both off by default). The correct way to tackle
       identical objects would be to coadd them, which is left for later.
       Symmetric in (this, q). */
    bool isNeighbor(
            const CosmicQuasar *q, double radius2, double radial,
            float ratio=0.1, double sep_arcsec=20.0,
            float dist_Mpch=40.0, bool remove_low_overlap=false,
            bool remove_identicals=false
    ) const {
        if (q == this)  return false;

        if (remove_identicals) {
            double sep = acos(vec.cos_angle(q->vec)) * 3600.0 * 180.0 / MY_PI;
            double delta_dis = fabs(_quasar_dist - q->_quasar_dist);
            if ((sep < sep_arcsec) && (delta_dis < dist_Mpch))
                return false;
        }

        const int M = q->N;
        #ifdef USE_SPHERICAL_DIST
            const double cos_sep = vec.cos_angle(q->vec);
            if (!remove_low_overlap)
                return nbrsearch::isNeighborSpherical(
                    chi.get(), N, q->chi.get(), M,
                    cos_sep, radius2);

            const double cos_sep_m1 = 2.0 * (1.0 - cos_sep);
            auto within = [&](int i, int j) {
                return nbrsearch::r2Spherical(chi[i], q->chi[j], cos_sep_m1) <= radius2;
            };
        #else
            double ddec = vec.theta - q->vec.theta,
                   dra = vec.phi - q->vec.phi;
            double rperp2 = radial * radial * (ddec * ddec + dra * dra);
            if (rperp2 > radius2)
                return false;
            const float rz_max = sqrt(radius2 - rperp2);
            if (!remove_low_overlap)
                return nbrsearch::anyPairWithinLos(
                    r.get() + 2, N, q->r.get() + 2, M, rz_max);

            auto within = [&](int i, int j) {
                return fabsf(q->r[3 * j + 2] - r[3 * i + 2]) < rz_max;
            };
        #endif

        int ninc_i = 0, ninc_j = 0;
        nbrsearch::overlapCounts(N, M, within, ninc_i, ninc_j);
        if (ninc_i == 0)  return false;
        return !((ninc_i < (N * ratio)) || (ninc_j < (M * ratio)));
    }

    void getMarginalization(int order) {
        /* assumes order >= 0. Saves the marginalization matrix in GL_CCOV. */
        const int nvecs = order + 1;
        double *ccov = GL_CCOV[myomp::getThreadNum()].get(),
               *rrmat = GL_RMAT[myomp::getThreadNum()].get();
        /* Orthonormal templates (twice is enough Gram-Schmidt), centered in
           log(1 + z) for stability. The span is the same as U. */
        std::vector<double> uvecs(nvecs * N);
        const double x0 = log(qFile->wave()[N / 2]);
        for (int a = 0; a < nvecs; ++a) {
            double *u = uvecs.data() + a * N;
            for (int i = 0; i < N; ++i)
                u[i] = isig[i] * fast_pow(log(qFile->wave()[i]) - x0, a);
            mxhelp::normalize_vector(N, u);
            for (int rep = 0; rep < 2; ++rep) {
                for (int b = 0; b < a; ++b) {
                    const double *v = uvecs.data() + b * N;
                    cblas_daxpy(N, -cblas_ddot(N, v, 1, u, 1), v, 1, u, 1);
                }
                mxhelp::normalize_vector(N, u);
            }
        }
        std::fill_n(ccov, N * N, 0);
        for (int i = 0; i < N; ++i)
            ccov[i * (N + 1)] = 1.0;
        for (int a = 0; a < nvecs; ++a)
            cblas_dsyr(CblasRowMajor, CblasUpper, N, -1.0,
                        uvecs.data() + a * N, 1, ccov, N);
        mxhelp::LAPACKE_sym_posdef_sqrt(ccov, N, uvecs.data(), rrmat);
    }
    void constructMarginalization(int order) {
        /* assumes order >= 0 */
        getMarginalization(order);
        double *ccov = GL_CCOV[myomp::getThreadNum()].get();
        mxhelp::copyUpperToLower(ccov, N);
        ioh::continuumMargFileHandler.write(ccov, N, qFile->id, fidx);
    }

    /* Within-sightline block of (alpha I + s^-1 [I + N^-1/2 G xi G N^-1/2]):
         diagonal:     alpha + (1 + xi(0) isigG_i^2) / s
         off-diagonal: xi(chi_j - chi_i) isigG_i isigG_j / s
       xi(0) is the first value of the table, so the diagonal and the
       off-diagonals come from the same table. Only the upper triangle is
       filled. */
    template <BDScale scale>
    void setCov(
            const fidcosmo::ArinyoP3DModel *p3d_model, double *ccov,
            double alpha=0, double s=1.0
    ) {
        const DiscreteCubicInterpolation1D *interp1d =
            _whichBDInterp1D<scale>(p3d_model);
        const double var = interp1d->get()[0];
        for (int i = 0; i < N; ++i) {
            double isigG = isig[i] * growth[i];

            ccov[i * (N + 1)] =
                alpha + (1.0 + var * isigG * isigG) / s;

            for (int j = i + 1; j < N; ++j) {
                float rz = fastlog2(chi[j] - chi[i]);
                double isigG_ij = isigG * isig[j] * growth[j];
                ccov[j + i * N] = interp1d->evaluate(rz) * isigG_ij / s;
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
        #ifdef USE_SPHERICAL_DIST
        /* Fused and windowed: no N x M ccov. Since r >= |dchi| cos_half,
           only |dchi| < rmax / cos_half can be non-zero. chi is sorted in
           both sightlines, so the window edges only move forward.
           evalCorrFunc2dS still applies the exact r > rmax cut. */
        const double rmax = p3d_model->getRmax();
        for (const CosmicQuasar* q : neighbors) {
            const int M = q->N;
            const float *qchi = q->chi.get();
            const double *qx = q->in_isig;
            double cos_sep = vec.cos_angle(q->vec);
            float cos_half = sqrt((1.0 + cos_sep) / 2.0),
                  sin_half = sqrt((1.0 - cos_sep) / 2.0);
            const double dchi_win = rmax / cos_half * (1.0 + 1e-6);

            int jlo = 0, jhi = 0;
            for (int i = 0; i < N; ++i) {
                const double lo = chi[i] - dchi_win, hi = chi[i] + dchi_win;
                while (jlo < M && qchi[jlo] <= lo)  ++jlo;
                jhi = std::max(jhi, jlo);
                while (jhi < M && qchi[jhi] < hi)  ++jhi;

                double s = 0;
                for (int j = jlo; j < jhi; ++j) {
                    float rperp = (qchi[j] + chi[i]) * sin_half,
                          rz = fabsf(qchi[j] - chi[i]) * cos_half;
                    s += p3d_model->evalCorrFunc2dS(rperp, rz) * qx[j];
                }
                out[i] += s;
            }
        }
        #else
        for (const CosmicQuasar* q : neighbors) {
            setCrossCov(q, p3d_model, radial, ccov);
            int M = q->N;

            cblas_dgemv(CblasRowMajor, CblasNoTrans, N, M, 1.0,
                        ccov, M, q->in_isig, 1, 1.0, out, 1);
        }
        #endif
    }

    void multPpDerivative(
            const fidcosmo::ArinyoP3DModel *p3d_model, double *outbins
    ) {
        #ifdef USE_SPHERICAL_DIST
        const RadialDerivTable &T = p3d_model->getDerivTable();
        const int Ntotal = T.ntotal();
        const int Nell = T.nell();
        const int Nr = T.nodes();
        // Factor 2 would account for the symmetric (q, this) pairs.
        constexpr double norm = 1.0 / (2.0 * MY_PI * MY_PI);
        const float rmax = p3d_model->getRmax();

        // Pairs are histogrammed in r (with interpolation weights) per
        // multipole, then contracted once with the table over k-bins.
        thread_local auto H = std::make_unique<double[]>(Nell * Nr);
        int lo = Nr, hi = -1;
        double w[4];

        for (const CosmicQuasar* q : neighbors) {
            double cos_sep = vec.cos_angle(q->vec);
            float  sin_half2 = std::max(0.0, (1.0 - cos_sep) / 2.0),
                   cos_half = sqrt((1.0 + cos_sep) / 2.0);
            int M = q->N;

            for (int i = 0; i < N; ++i) {
                float a = 4.0f * sin_half2 * chi[i];
                for (int j = 0; j < M; ++j) {
                    float dchi = q->chi[j] - chi[i];
                    float r = sqrtf(dchi * dchi + a * q->chi[j]);
                    if (r >= rmax)  continue;

                    double mu = (r > 0) ? fabsf(dchi) * cos_half / r : 0.0,
                           coef = in[i] * q->in[j] * p3d_model->apodize(r);
                    int base = T.weights(r, w);
                    lo = std::min(lo, base);
                    hi = std::max(hi, base + 3);
                    for (int ell = 0; ell < Nell; ++ell) {
                        double c = coef * legendre(2 * ell, mu);
                        double *h = H.get() + static_cast<size_t>(ell) * Nr + base;
                        h[0] += c * w[0];
                        h[1] += c * w[1];
                        h[2] += c * w[2];
                        h[3] += c * w[3];
                    }
                }
            }
        }

        if (hi < 0)  return;

        double *acc = GL_CCOV[myomp::getThreadNum()].get();
        std::fill_n(acc, Ntotal, 0);
        T.contract(H.get(), Nr, lo, hi, acc);
        for (int ell = 0; ell < Nell; ++ell) {
            double *h = H.get() + static_cast<size_t>(ell) * Nr;
            std::fill(h + lo, h + hi + 1, 0.0);
        }
        for (int i = 0; i < Ntotal; ++i)
            outbins[i] += norm * acc[i];
        #else
        throw std::runtime_error(
            "CosmicQuasar::multPpDerivative: Equirectangular projection not implemented yet.");
        #endif
    }

    static void allocCcov(size_t size) {
        if (size < GL_SIZE)  return;
        GL_SIZE = size;
        GL_CCOV.resize(myomp::getMaxNumThreads());
        for (auto it = GL_CCOV.begin(); it != GL_CCOV.end(); ++it)
            *it = std::make_unique<double[]>(size);
    }

    static void allocRrmat() {
        GL_RMAT.resize(myomp::getMaxNumThreads());
        for (auto it = GL_RMAT.begin(); it != GL_RMAT.end(); ++it)
            *it = std::make_unique<double[]>(GL_SIZE);
    }
    const double *loadRmat() {
        double *rrmat = GL_RMAT[myomp::getThreadNum()].get();
        if (_rrmat)  rrmat = _rrmat.get();
        else ioh::continuumMargFileHandler.read(N, qFile->id, rrmat);
        return rrmat;
    }

    static double *getCovInOmp() {
        return GL_CCOV[myomp::getThreadNum()].get();
    }

private:
    inline static size_t GL_SIZE;
    inline static std::vector<std::unique_ptr<double[]>> GL_CCOV, GL_RMAT;
};

#endif
