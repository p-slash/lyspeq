#include <algorithm>
#include <stdexcept>

#include <gsl/gsl_errno.h>
#include <gsl/gsl_sf_bessel.h>
#include <gsl/gsl_integration.h>

#include "qu3d/cosmology_3d.hpp"
#include "io/io_helper_functions.hpp"
#include "io/logger.hpp"
#include "mathtools/interpolation.hpp"
#include "qu3d/ps2cf_2d.hpp"
#include "core/omp_manager.hpp"


constexpr double SAFE_ZERO = 1E-300;
constexpr double TWO_PI2 = 2 * MY_PI * MY_PI;
constexpr double KMIN = 1E-5, KMAX = 2E2;
/* Quasar forest length can be a maximum of 650 Mpc.
Truncating 1e-6--1e6 logspaced array of 1536 points by 380 on each end,
Truncating 1e-6--1e6 logspaced array of 2048 points by 512 on each end,
Truncating 1e-5--1e5 logspaced array of 2048 points by 410 on each end,
Truncating 1e-4--1e4 logspaced array of 1536 points by 190 on each end,
gives approximately 1e-3--1e3 Mpc span. */
constexpr int Nhankel = 2048, ltrunc = 410;
const double LNKMIN = log(KMIN), LNKMAX = log(KMAX);

using namespace fidcosmo;

/* Fitted to astropy Planck18.nu_relative_density function based on
   Komatsu et al. 2011, eq 26
*/
double _nu_relative_density(
        double z1, double A=0.3173, double nu_y0=357.91212097,
        double p=1.83, double invp=0.54644808743,
        double nmassless=2, double B=0.23058962986246165
) {
    return B * (nmassless + pow(1 + pow(A * nu_y0 / z1, p), invp));
}


/* (km/s) / (Mpc/h) */
double _calcHubble(double z1, struct CosmoParams *params) {
    double z3 = z1 * z1 * z1;
    double nu = 1.0 + _nu_relative_density(z1);
    return 100.0 * sqrt(
            params->Omega_L + (params->Omega_m + params->Omega_r * nu * z1) * z3
    );
}


double _calcInvHubble(double z1, void *params) {
    struct CosmoParams *cosmo_params = (struct CosmoParams *) params;
    return 1.0 / _calcHubble(z1, cosmo_params);
}


double _integrand_LinearGrowth(double z1, void *params)
{
    struct CosmoParams *cosmo_params = (struct CosmoParams *) params;

    double hub = _calcHubble(z1, cosmo_params);
    hub *= hub * hub;

    return z1 / hub;
}


#define ABS_ERROR 0
#define REL_ERROR 1E-8
#define WORKSPACE_SIZE 3000

void FlatLCDM::_integrateComovingDist(
        int nz, const double *z1arr, double *cDist
) {
    gsl_function F;
    F.function = _calcInvHubble;
    F.params = &cosmo_params;

    gsl_integration_workspace *w =
        gsl_integration_workspace_alloc(WORKSPACE_SIZE);

    if (w == NULL)
        throw std::bad_alloc();

    for (int i = 0; i < nz; ++i) {
        double error = 0;

        gsl_integration_qag(
            &F, 1.0, z1arr[i],
            ABS_ERROR, REL_ERROR,
            WORKSPACE_SIZE, GSL_INTEG_GAUSS31, w,
            cDist + i, &error);

        cDist[i] *= SPEED_OF_LIGHT;
    }

    gsl_integration_workspace_free(w);
}


void FlatLCDM::_integrateLinearGrowth(
        int nz, const double *z1arr, double *linD
) {
    double error = 0, linD0 = 0;
    gsl_function F;
    F.function = _integrand_LinearGrowth;
    F.params = &cosmo_params;

    gsl_integration_workspace *w =
        gsl_integration_workspace_alloc(WORKSPACE_SIZE);

    if (w == NULL)
        throw std::bad_alloc();

    gsl_integration_qagiu(
        &F, 1.0,
        ABS_ERROR, REL_ERROR,
        WORKSPACE_SIZE, w,
        &linD0, &error);

    linD0 *= getHubble(1.0);

    for (int i = 0; i < nz; ++i) {
        gsl_integration_qagiu(
            &F, z1arr[i],
            ABS_ERROR, REL_ERROR,
            WORKSPACE_SIZE, w,
            linD + i, &error);

        linD[i] *= getHubble(z1arr[i]) / linD0;
    }

    gsl_integration_workspace_free(w);
}

#undef ABS_ERROR
#undef REL_ERROR
#undef WORKSPACE_SIZE

void FlatLCDM::_readFile(const std::string &fname) {
    auto fitsfile_ptr = ioh::open_unique_fitsfile_ptr(fname, READONLY);
    ioh::FitsFileSlim fits_file(fitsfile_ptr.get());

    char extname[] = "PLINEAR";
    fits_file.moveToHdu(extname);
    fits_file.check();

    int N = 0;
    fits_file.readKey("NAXIS2", N);
    fits_file.readKey("zpivot", z_pivot);
    fits_file.readKey("Om", cosmo_params.Omega_m);
    fits_file.readKey("Or", cosmo_params.Omega_r);
    fits_file.readKey("hubble", cosmo_params.h);
    fits_file.check();

    char lnk_colname[] = "LNK", lnp_colname[] = "LNP";
    int lnk_colnum = 0, lnp_colnum = 0, nonull = 0;
    lnk_colnum = fits_file.getColumnNumber(lnk_colname);
    lnp_colnum = fits_file.getColumnNumber(lnp_colname);
    fits_file.check();

    std::vector<double> lnk(N), lnP(N);
    fits_file.readColumn(lnk_colnum, N, lnk.data());
    fits_file.readColumn(lnp_colnum, N, lnP.data());
    fits_file.check();

    double dlnk = lnk[1] - lnk[0];
    for (int i = 1; i < N - 1; ++i)
        if (fabs(lnk[i + 1] - lnk[i] - dlnk) > 1e-8)
            throw std::runtime_error(
                "Input PlinearFilename does not have equal ln k spacing.");

    double x;
    auto appendLnp = _appendLinearExtrapolation(
        lnk[0], lnk.back(), dlnk, N, lnP, x);
    interp_lnp_linear = std::make_unique<DiscreteCubicInterpolation1D>(
        x, dlnk, appendLnp.size(), appendLnp.data());
}

FlatLCDM::FlatLCDM(ConfigFile &config) {
    std::string fname = config.get("CosmologyFilename");
    if (fname.empty())
        throw std::invalid_argument("Must pass CosmologyFilename.");
    
        _readFile(fname);
    cosmo_params.Omega_L =
        1.0 - cosmo_params.Omega_m
        - cosmo_params.Omega_r * (1 + _nu_relative_density(1));

    // Cache
    constexpr int nz = 601;
    constexpr double dz = 0.01;
    double z1arr[nz], temparr[nz];
    for (int i = 0; i < nz; ++i) {
        z1arr[i] = 1.0 + dz * i;
        temparr[i] = _calcHubble(z1arr[i], &cosmo_params);
    }

    hubble_z = std::make_unique<DiscreteCubicInterpolation1D>(
        z1arr[0], dz, nz, temparr);

    _integrateComovingDist(nz, z1arr, temparr);
    interp_comov_dist = std::make_unique<DiscreteCubicInterpolation1D>(
        z1arr[0], dz, nz, temparr);

    double dchi = (temparr[nz - 1] - temparr[0]) / (nz - 1), chi0 = temparr[0];
    Interpolation _inv_comoving_interp(
        GSL_CUBIC_INTERPOLATION, temparr, z1arr, nz);

    for (int i = 0; i < nz; ++i)
        temparr[i] = _inv_comoving_interp.evaluate(chi0 + i * dchi);

    interp_invcomov_dist = std::make_unique<DiscreteCubicInterpolation1D>(
        chi0, dchi, nz, temparr);

    _integrateLinearGrowth(nz, z1arr, temparr);
    linear_growth = std::make_unique<DiscreteCubicInterpolation1D>(
        z1arr[0], dz, nz, temparr);
}


std::vector<double> FlatLCDM::_appendLinearExtrapolation(
        double lnk1, double lnk2, double dlnk, int N,
        const std::vector<double> &lnP, double &newlnk1
) {
    double m1 = lnP[1] - lnP[0],
           m2 = lnP[N - 1] - lnP[N - 2];

    int n1 = std::max(0, int((lnk1 - LNKMIN) / dlnk)),
        n2 = std::max(0, int((LNKMAX - lnk2) / dlnk));

    newlnk1 = lnk1 - n1 * dlnk;
    std::vector<double> result(n1 + N + n2);

    for (int i = 0; i < n1; ++i)
        result[i] = lnP[0] + m1 * (i - n1);

    std::copy(lnP.begin(), lnP.end(), result.begin() + n1);

    for (int i = 0; i < n2; ++i)
        result[n1 + N + i] = lnP.back() + m2 * (i + 1);

    return result;
}



void FlatLCDM::write(ioh::Qu3dFile *out) {
    ioh::FitsFileSlim &fts = out->fits_file;
    if(!fts)  return;
    long naxes[1] = {interp_lnp_linear->size()};
    fts.createImage(1, naxes, "PLIN_APPD");
    fts.writeKey("LNK1", interp_lnp_linear->getX1());
    fts.writeKey("DLNK", interp_lnp_linear->getDx());
    fts.writeImage(interp_lnp_linear->size(), interp_lnp_linear->get());
    fts.check();
}


const std::unordered_map<std::string, double> metal_line_map ({
    {"b_SiIII-1207", 1206.52}, {"b_SiII-1190", 1190.42},
    {"b_SiII-1193", 1193.28}, {"b_SiII-1260", 1260.42},
});

ArinyoP3DModel::ArinyoP3DModel(ConfigFile &config) {
    config.addDefaults(arinyo_default_parameters);
    config.addDefaults(metals_default_parameters);
    config.addDefaults(other_settings_default_parameters);

    _sigma_mpc = 0;
    _deltar_mpc = 0;
    b_F = config.getDouble("b_F");
    alpha_F = config.getDouble("alpha_F");
    beta_F = config.getDouble("beta_F");
    k_p = config.getDouble("k_p");
    q_1 = config.getDouble("q_1");
    a_nu = config.getDouble("a_nu");
    b_nu = config.getDouble("b_nu");
    k_nu = config.getDouble("k_nu");
    b_HCD = config.getDouble("b_HCD");
    beta_HCD = config.getDouble("beta_HCD");
    L_HCD = config.getDouble("L_HCD");
    beta_metal = config.getDouble("beta_metal");
    sigma_v = config.getDouble("sigma_v");
    spectro_off = config.getInteger("TurnoffSpectrographResolution") > 0;
    growth_off = config.getInteger("TurnoffRedshiftEvolution") > 0;

    KMAX_HALO = std::min(1.5, k_p);
    cosmo = std::make_unique<fidcosmo::FlatLCDM>(config);
    rscale_long = config.getDouble("LongScale");
    rmax = rscale_long * config.getDouble("ScaleFactor");
    _z1_pivot = 1.0 + cosmo->z_pivot;

    _D_pivot = cosmo->getLinearGrowth(_z1_pivot);
    constexpr int nz = 401;
    constexpr double dz = 0.01, z1_i = 2.9;
    double growth[nz];

    for (int i = 0; i < nz; ++i) {
        double z1 = z1_i + dz * i;
        growth[i] = cosmo->getLinearGrowth(z1) / _D_pivot
                    * pow(z1 / _z1_pivot, alpha_F);
    }
    interp_growth = std::make_unique<DiscreteCubicInterpolation1D>(
        z1_i, dz, nz, &growth[0]);

    for (const auto &[key, wave_m] : metal_line_map) {
        double b = config.getDouble(key);
        if (b == 0)
            continue;

        double d = fabs(cosmo->getComovingDist(_z1_pivot * LYA_REST / wave_m)
                        - cosmo->getComovingDist(_z1_pivot));
        b_dr_pair_metals.push_back(std::make_pair(b, d));
    }

    // This is tiny ~2-3 Mpc
    // L_metal = (cosmo->getComovingDist((1.0 + bins::Z_LOWER_EDGE) * alpha_si)
    //            - cosmo->getComovingDist((1.0 + bins::Z_UPPER_EDGE) * alpha_si))
    //           - (cosmo->getComovingDist(1.0 + bins::Z_LOWER_EDGE)
    //              - cosmo->getComovingDist(1.0 + bins::Z_UPPER_EDGE));
    // L_metal = fabs(L_metal);
}


void ArinyoP3DModel::construct(bool use_yamamoto) {
    _construcP1D();
    _constructLargeScale(use_yamamoto);
    _constructTotalSmall2Ds();
    _getCorrFunc2dS();
    _getCorrFunc1dL();
    _calcMultipoles();
}


double ArinyoP3DModel::getSpectroWindow2(double kz) const {
    if (spectro_off)
        return 1.0;
    
    if (kz == 0)  return 1;
    double kr = kz * _sigma_mpc, kv = kz * _deltar_mpc / 2.0;
    kr *= kr;
    kv = sin(kv) / kv;
    return exp(-kr) * kv * kv;
}


void ArinyoP3DModel::_constructLargeScale(bool use_yamamoto) {
    constexpr int NLNK = 2048;
    const double dlnk = (LNKMAX - LNKMIN) / (NLNK - 1);

    if (use_yamamoto) {
        constexpr int N = 100;
        double xi[N], wi[N], pell[N];
        double p3d_l[NLNK];

        gsl_integration_glfixed_table *t = 
            gsl_integration_glfixed_table_alloc(N);
        for (size_t i = 0; i < N; ++i)
            gsl_integration_glfixed_point(0, 1, i, &xi[i], &wi[i], t);
        gsl_integration_glfixed_table_free(t);

        /* f(k, mu) -> Legendre multipoles (out_ell) -> mu^2n coefficients
           (out_mu2n). Truncation at ell < NELL_PL_ELL is the least-squares
           fit in mu. */
        auto project = [&](
                const std::function<double(double, double)> &f,
                MultipoleInterpolation &out_ell, MultipoleInterpolation &out_mu2n
        ) {
            for (int l = 0; l < NELL_PL_ELL; ++l) {
                for (size_t i = 0; i < N; ++i)
                    pell[i] = wi[i] * legendre(2 * l, xi[i]);
                #pragma omp parallel for
                for (int i = 0; i < NLNK; ++i) {
                    double k = exp(LNKMIN + i * dlnk);
                    double sum = 0;
                    for (size_t j = 0; j < N; ++j)
                        sum += pell[j] * f(k, xi[j]);
                    p3d_l[i] = sum * (4 * l + 1);
                }
                out_ell.setInterpEll(l, LNKMIN, dlnk, NLNK, p3d_l);
            }

            for (int n = 0; n < NELL_PL_ELL; ++n) {
                std::fill_n(p3d_l, NLNK, 0);
                for (int l = n; l < NELL_PL_ELL; ++l) {
                    const double c = yama::legendreCoef(2 * l, 2 * n);
                    const double *pl = out_ell[l]->get();
                    for (int i = 0; i < NLNK; ++i)
                        p3d_l[i] += c * pl[i];
                }
                out_mu2n.setInterpEll(n, LNKMIN, dlnk, NLNK, p3d_l);
            }
        };

        project(
            [this](double k, double mu) {
                double k_rL = k * rscale_long;
                return evalExplicit(k, k * mu) * exp(-k_rL * k_rL);
            },
            interp1d_pL_ell, interp1d_pL_mu2n
        );
        interp2d_pL = interp1d_pL_ell.toDiscreteLogInterpolation2D(LNKMIN, dlnk, NLNK);

        MultipoleInterpolation temp_sqrt_ell(NELL_PL_ELL);
        project(
            [this](double k, double mu) {
                double k_rL = k * rscale_long;
                return sqrt(std::max(0.0, evalExplicit(k, k * mu)))
                       * exp(-0.5 * k_rL * k_rL);
            },
            temp_sqrt_ell, interp1d_sqrtpL_mu2n
        );

        /* Fit quality of sqrt where exp(-k^2 R_L^2) > 1e-6 */
        _sqrt_pL_fit_err = 0;
        const double kmax_fit = sqrt(-log(1e-6)) / rscale_long;
        for (int i = 0; i < NLNK; ++i) {
            double k = exp(LNKMIN + i * dlnk), k_rL = k * rscale_long;
            if (k > kmax_fit)  break;
            double pmax = 0, err = 0;
            for (size_t j = 0; j < N; ++j) {
                double p = evalExplicit(k, k * xi[j]) * exp(-k_rL * k_rL),
                       s = 0, mu2n = 1;
                for (int n = 0; n < NELL_PL_ELL; ++n) {
                    s += interp1d_sqrtpL_mu2n[n]->get()[i] * mu2n;
                    mu2n *= xi[j] * xi[j];
                }
                pmax = std::max(pmax, fabs(p));
                err = std::max(err, fabs(s * s - p));
            }
            if (pmax > 0)
                _sqrt_pL_fit_err = std::max(_sqrt_pL_fit_err, err / pmax);
        }
        LOG::LOGGER.STD(
            "Yamamoto mocks: max relative error of sqrt(P_L) mu^2 fit is %.2e.\n",
            _sqrt_pL_fit_err);
    }
    else {
        auto PL = std::make_unique<double[]>(NLNK * NLNK);
        /* Large-scale 2D */
        #pragma omp parallel for
        for (int iperp = 0; iperp < NLNK; ++iperp) {
            double kperp = exp(LNKMIN + iperp * dlnk);

            for (int iz = 0; iz < NLNK; ++iz) {
                double kz = exp(LNKMIN + iz * dlnk),
                       k = sqrt(kperp * kperp + kz * kz),
                       k_rL = k * rscale_long;
                PL[iz + NLNK * iperp] = evalExplicit(k, kz) * exp(-k_rL * k_rL);
            }
        }
        interp2d_pL.setInterp2D(LNKMIN, dlnk, LNKMIN, dlnk, PL.get(), NLNK, NLNK);

        #pragma omp parallel for
        for (int i = 0; i < NLNK; ++i) {
            double k = exp(LNKMIN + i * dlnk), k_rL = k * rscale_long;
            k_rL = exp(-k_rL * k_rL);

            double pperp = evalExplicit(k, 0), pz = evalExplicit(k, k);
            /* Large-scale 1D */
            PL[i] = pperp * k_rL;
            PL[i + NLNK] = pz * k_rL;
        }
        interp2d_pL.setInterpX(LNKMIN, dlnk, NLNK, PL.get());
        interp2d_pL.setInterpY(LNKMIN, dlnk, NLNK, PL.get() + NLNK);
    }
}

void ArinyoP3DModel::_constructTotalSmall2Ds() {
    constexpr int N = 2048;
    const double dlnk = (LNKMAX - LNKMIN) / (N - 1);
    auto PT = std::make_unique<double[]>(N * N),
         PS = std::make_unique<double[]>(N * N);

    /* Total 2Ds */
    #pragma omp parallel for
    for (int iperp = 0; iperp < N; ++iperp) {
        double kperp = exp(LNKMIN + iperp * dlnk);

        for (int iz = 0; iz < N; ++iz) {
            double kz = exp(LNKMIN + iz * dlnk),
                   k = sqrt(kperp * kperp + kz * kz);
            PT[iz + N * iperp] = evalExplicit(k, kz);
            PS[iz + N * iperp] = PT[iz + N * iperp] - interp2d_pL.evaluate(kperp, kz);
        }
    }
    interp2d_pT.setInterp2D(LNKMIN, dlnk, LNKMIN, dlnk, PT.get(), N, N);
    interp2d_pS.setInterp2D(LNKMIN, dlnk, LNKMIN, dlnk, PS.get(), N, N);

    #pragma omp parallel for
    for (int i = 0; i < N; ++i) {
        double k = exp(LNKMIN + i * dlnk);
        PT[i] = evalExplicit(k, 0);
        PT[i + N] = evalExplicit(k, k);
        PS[i] = PT[i] - interp2d_pL.evaluate(k, 0);
        PS[i + N] = PT[i + N] - interp2d_pL.evaluate(k, k);
    }
    interp2d_pT.setInterpX(LNKMIN, dlnk, N, PT.get());
    interp2d_pT.setInterpY(LNKMIN, dlnk, N, PT.get() + N);
    interp2d_pS.setInterpX(LNKMIN, dlnk, N, PS.get());
    interp2d_pS.setInterpY(LNKMIN, dlnk, N, PS.get() + N);
}


double ArinyoP3DModel::evalP1d(double kz) const {
    const static double p1d0 = exp(interp1d_pT->evaluate(LNKMIN));
    if (kz < KMIN)  return p1d0;
    if (kz > KMAX)  return 0;
    double p1d = exp(interp1d_pT->evaluate(log(kz))) - SAFE_ZERO;
    if (p1d < 0)  return 0;
    return p1d;
}


void ArinyoP3DModel::_construcP1D() {
    constexpr int nlnk = 312*32/*=9984*/;
    const double dlnk = (LNKMAX - LNKMIN) / (nlnk - 1), dlnk2 = 0.02;
    const int nlnk2 = ceil((LNKMAX - LNKMIN) / dlnk2);
    double p1d_integrand[nlnk], p1d[nlnk2];

    for (int i = 0; i < nlnk2; ++i) {
        double kz = exp(LNKMIN + i * dlnk2);

        #pragma omp parallel for
        for (int j = 0; j < nlnk; ++j) {
            double kperp2 = exp(LNKMIN + j * dlnk);
            kperp2 *= kperp2;
            double k = sqrt(kperp2 + kz * kz);

            p1d_integrand[j] = kperp2 * evalExplicit(k, kz);
        }
        p1d[i] = log(trapz(p1d_integrand, nlnk, dlnk) / (2.0 * MY_PI) + SAFE_ZERO);
    }

    interp1d_pT = std::make_unique<DiscreteCubicInterpolation1D>(
        LNKMIN, dlnk2, nlnk2, &p1d[0]);

    /* Quasar forest length can be a maximum of 650 Mpc.
       Truncating 1e-6--1e6 logspaced array of 1536 points by 380 on each end,
       Truncating 1e-6--1e6 logspaced array of 2048 points by 512 on each end,
       Truncating 1e-5--1e5 logspaced array of 2048 points by 410 on each end,
       Truncating 1e-4--1e4 logspaced array of 1536 points by 190 on each end,
       gives approximately 1e-3--1e3 Mpc span. */
    const double log2_e = log2(exp(1.0)), SQRT_2PI = sqrt(2.0 * MY_PI);

    FFTLog fht_z(Nhankel);
    fht_z.construct(-0.5, KMIN, 1 / KMIN, 0, 0);

    for (int iz = 0; iz < Nhankel; ++iz)
        fht_z.field[iz] = evalP1d(fht_z.r[iz]) * sqrt(fht_z.r[iz]);

    fht_z.transform();

    for (int iz = 0; iz < Nhankel; ++iz)
        fht_z.field[iz] /= SQRT_2PI * sqrt(fht_z.k[iz]);

    // Smoother smoother(1);
    // smoother.smooth1D(fht_z.field + truncate, Nhankel - 2 * truncate, 1, true);

    interp1d_cfT = std::make_unique<DiscreteCubicInterpolation1D>(
        log2(fht_z.k[ltrunc]), log2_e * fht_z.getDLn(),
        Nhankel - (2 * ltrunc), fht_z.field + ltrunc);
}


void ArinyoP3DModel::_getCorrFunc2dS() {
    Ps2Cf_2D hankel{Nhankel, KMIN, 1 / KMIN};

    auto psarr = std::make_unique<double[]>(Nhankel * Nhankel);
    const double *kperparr = hankel.getKperp(), *kzarr = hankel.getKz();

    #pragma omp parallel for
    for (int iperp = 0; iperp < Nhankel; ++iperp)
        for (int iz = 0; iz < Nhankel; ++iz)
            psarr[iz + Nhankel * iperp] = 
                interp2d_pS.evaluate(kperparr[iperp], kzarr[iz]);
    // evaluate(kperp, k * k_fund[2])
    #ifndef NUSE_LOGR_INTERP
        interp2d_cfS = hankel.transform<INTERP_COSMO_2D>(
            psarr.get(), ltrunc, ltrunc, 0, true);
    #else
        interp2d_cfS = hankel.transform<INTERP_COSMO_2D>(
            psarr.get(), ltrunc, ArinyoP3DModel::MAX_R_FACTOR * rscale_long);
    #endif

    // Apodize interp2d_cfS only
    // interp2d_cfS->applyFunction(
    //     [this](double log2rz, double log2rperp) {
    //         double r2 = exp2(2.0 * log2rz) + exp2(2.0 * log2rperp);
    //         return tophat2(r2);
    // });

    interp1d_cfS = interp2d_cfS->get1dSliceX<DiscreteCubicInterpolation1D>(
        interp2d_cfS->getY1());
}


void ArinyoP3DModel::_getCorrFunc1dL() {
    /* Long-scale 1D CF xi_L = xi_T - xi_S on the xi_T grid (log2 r), so
       that its first value is the long-scale variance used on the
       diagonal of the within-sightline covariance. */
    const double x1 = interp1d_cfT->getX1(), dx = interp1d_cfT->getDx();
    const int n = interp1d_cfT->size();
    const double *cfT = interp1d_cfT->get();
    std::vector<double> cfL(n);

    for (int i = 0; i < n; ++i)
        cfL[i] = cfT[i] - interp1d_cfS->evaluate(x1 + i * dx);

    interp1d_cfL = std::make_unique<DiscreteCubicInterpolation1D>(
        x1, dx, n, cfL.data());
}


void ArinyoP3DModel::_calcMultipoles() {
    constexpr int N = 100;
    constexpr double dlnk = 0.02;
    const int nlnk = ceil((LNKMAX - LNKMIN) / dlnk);

    double xi[N], wi[N], pell[N];
    double p3d_l[nlnk];

    gsl_integration_glfixed_table *t = gsl_integration_glfixed_table_alloc(N);
    for (size_t i = 0; i < N; ++i)
        gsl_integration_glfixed_point(0, 1, i, &xi[i], &wi[i], t);
    gsl_integration_glfixed_table_free(t);

    for (int l = 0; l < p3d_ell_T.getNell(); ++l) {
        for (size_t i = 0; i < N; ++i)
            pell[i] = wi[i] * legendre(2 * l, xi[i]);
        #pragma omp parallel for
        for (int i = 0; i < nlnk; ++i) {
            double k = exp(LNKMIN + i * dlnk);
            double sum = 0;
            for (size_t j = 0; j < N; ++j) {
                double f = evalExplicit(k, k * xi[j]);
                sum += pell[j] * f;
            }
            p3d_l[i] = sum * (4 * l + 1);
        }
        p3d_ell_T.setInterpEll(l, LNKMIN, dlnk, nlnk, p3d_l);
    }

    FFTLog fht(Nhankel);
    int trim = 128, Nres = Nhankel - 2 * trim;
    double MY_2PI_CUBED = MY_PI * 2.0, window_xi = 5e3;
    MY_2PI_CUBED *= MY_2PI_CUBED * MY_2PI_CUBED;
    MY_2PI_CUBED = sqrt(MY_2PI_CUBED);

    for (int l = 0; l < xi_ell_T.getNell(); ++l) {
        double mu = 2 * l + 0.5;
        fht.construct(mu, KMIN, 1 / KMIN, 0, 0);

        for (int i = 0; i < Nhankel; ++i)
            fht.field[i] = p3d_ell_T.evaluateEll(l, log(fht.k[i]))
                            * fht.k[i] * sqrt(fht.k[i]);

        fht.transform();
        int sgn = (l % 2 == 0) ? 1 : -1;
        for (int i = 0; i < Nhankel; ++i) {
            fht.field[i] /= sgn * MY_2PI_CUBED * sqrt(fht.r[i]) * fht.r[i];
            if (fht.r[i] > window_xi) {
                double supp = (fht.r[i] - window_xi) / (window_xi / 2.0);
                fht.field[i] *= exp(-supp * supp);
            }
        }

        xi_ell_T.setInterpEll(
            l, log(fht.k[trim]), fht.getDLn(), Nres, fht.field + trim);
    }
}


double ArinyoP3DModel::getMetalTerm(
        double kz, double mu2, double bbeta_lya, double lnD
) const {
    if (b_dr_pair_metals.empty())
        return 0;

    double result = 0.0, dfog = kz * sigma_v, dfogxlya;
    dfog = 1.0 / (1.0 + dfog * dfog);
    dfogxlya = sqrt(lnD * dfog);

    std::vector<std::pair<double, double>> bbeta_dr_pair_metals;

    for (const auto &[b_m, dr_m] : b_dr_pair_metals) {
        bbeta_dr_pair_metals.push_back(std::make_pair(
            b_m * (1.0 + beta_metal * mu2), dr_m));
    }

    // xLya & auto metal terms
    for (const auto &[bbeta_m, dr_m] : bbeta_dr_pair_metals)
        result += 2.0 * bbeta_lya * bbeta_m * cos(kz * dr_m) * dfogxlya
                  + bbeta_m * bbeta_m * dfog;

    for (const auto &[bbeta_m1, dr_m1] : bbeta_dr_pair_metals)
        for (const auto &[bbeta_m2, dr_m2] : bbeta_dr_pair_metals)
            result += bbeta_m1 * bbeta_m2 * cos(kz * (dr_m1 - dr_m2)) * dfog;

    return result;
}

double ArinyoP3DModel::evalExplicit(double k, double kz) const {
    if (k == 0)
        return 0;

    double
    plin = cosmo->getLinearPower(k),
    delta2_L = plin * k * k * k / TWO_PI2,
    k_kp = k / k_p,
    mu = kz / k, mu2 = mu * mu,
    bbeta_lya = b_F * (1.0 + beta_F * mu2),
    bbeta_hcd_kz = b_HCD * (1 + beta_HCD * mu2) * exp(-L_HCD * kz),
    result, lnD, apod_halo;

    double u1;
    if (b_nu == 0)  u1 = 1.0;
    else  u1 = pow(mu, b_nu);

    if (a_nu != 0)  u1 *= pow(k / k_nu, a_nu);

    lnD = exp((q_1 * delta2_L) * (1.0 - u1) - k_kp * k_kp);

    if (k > KMAX_HALO)
        apod_halo = 0;
    else if (k < (KMAX_HALO / 2.0))
        apod_halo = 1.0;
    else {
        apod_halo = cos((2.0 * k / KMAX_HALO - 1.0) * MY_PI / 2.0);
        apod_halo *= apod_halo;
    }

    result = plin * (
        bbeta_lya * bbeta_lya * lnD + apod_halo * (
            + 2.0 * bbeta_lya * bbeta_hcd_kz
            + bbeta_hcd_kz * bbeta_hcd_kz
            + getMetalTerm(kz, mu2, bbeta_lya, lnD)));

    #ifdef KILL_15MPC_POWER
    double kill_cut_ = 15.0 * k;
    result *= exp(-kill_cut_ * kill_cut_);
    #endif

    if (spectro_off)
        return result;

    if ((_sigma_mpc == 0) && (_deltar_mpc == 0))
        return result;

    return result * getSpectroWindow2(kz);
}


void ArinyoP3DModel::setupDerivTable(
        int Nell, const BandKernel &W,
        const std::vector<std::vector<double>> &knots
) {
    /* apodize(r) is applied per pair by the caller. */
    if (static_cast<int>(knots.size()) != bins::NUMBER_OF_K_BANDS)
        throw std::invalid_argument(
            "ArinyoP3DModel::setupDerivTable: need knots for every k band.");

    deriv_table_.build(
        Nell, [&W](int, int ik, double k) { return W(ik, k); }, knots, rmax);
}


void ArinyoP3DModel::write(ioh::Qu3dFile *out) {
    constexpr int nlnk = 502, nlnk2 = nlnk * nlnk;
    const double dlnk = (LNKMAX - LNKMIN) / (nlnk - 2);
    double karr[nlnk], pmarr[nlnk2];

    cosmo->write(out);

    for (int i = 0; i < nlnk; ++i) {
        karr[i] = 2.9 + i * 0.008;
        pmarr[i] = getRedshiftEvolution(karr[i]);
    }
    out->write(karr, nlnk, "ZMODEL");
    out->write(pmarr, nlnk, "G12");

    karr[0] = 0;
    for (int i = 1; i < nlnk; ++i)
        karr[i] = exp(LNKMIN + (i - 1) * dlnk);

    out->write(karr, nlnk, "KMODEL");

    for (int iperp = 0; iperp < nlnk; ++iperp)
        for (int iz = 0; iz < nlnk; ++iz)
            pmarr[iz + nlnk * iperp] = interp2d_pL.evaluate(karr[iperp], karr[iz]);

    out->write(pmarr, nlnk2, "PMODEL_L");
    out->flush();

    for (int iperp = 0; iperp < nlnk; ++iperp)
        for (int iz = 0; iz < nlnk; ++iz)
            pmarr[iz + nlnk * iperp] = interp2d_pS.evaluate(karr[iperp], karr[iz]);

    out->write(pmarr, nlnk2, "PMODEL_S");
    out->flush();

    for (int iperp = 0; iperp < nlnk; ++iperp)
        for (int iz = 0; iz < nlnk; ++iz)
            pmarr[iz + nlnk * iperp] = interp2d_pT.evaluate(karr[iperp], karr[iz]);

    out->write(pmarr, nlnk2, "PMODEL_T");
    out->flush();

    for (int iz = 0; iz < nlnk; ++iz)
        pmarr[iz] = evalP1d(karr[iz]);

    out->write(pmarr, nlnk, "PMODEL_1D");

    for (int l = 0; l < p3d_ell_T.getNell(); ++ l)
        for (int iz = 0; iz < nlnk; ++iz)
            pmarr[iz + l * nlnk] = evalP3dL(karr[iz], l);

    out->write2D(pmarr, nlnk, p3d_ell_T.getNell(), "P3D_ELL_T");
    out->flush();

    constexpr int nr = 512, nr2 = nr * nr;
    double rarr[nr], cfsarr[nr2];

    #ifndef NUSE_LOGR_INTERP
        const double r1 = exp2(interp2d_cfS->getX1()), r2 = 1e4,
                     dlnr = log(r2 / r1) / (nr - 1);
        for (int i = 0; i < nr; ++i)
            rarr[i] = r1 * exp(i * dlnr);
    #else
        const double r2 = ArinyoP3DModel::MAX_R_FACTOR * rscale_long, dr = r2 / nr;
        for (int i = 0; i < nr; ++i)
            rarr[i] = i * dr;
    #endif

    out->write(rarr, nr, "RMODEL");

    for (int iperp = 0; iperp < nr; ++iperp)
        for (int iz = 0; iz < nr; ++iz)
            cfsarr[iz + nr * iperp] = evalCorrFunc2dS(rarr[iperp], rarr[iz]);

    out->write(cfsarr, nr2, "CFMODEL_S_2D");
    for (int iz = 0; iz < nr; ++iz)
        cfsarr[iz] = evalCorrFunc1dT(rarr[iz]);

    out->write(cfsarr, nr, "CFMODEL_T_1D");
    out->flush();

    for (int i = 0; i < nr; ++i)
        for (int l = 0; l < xi_ell_T.getNell(); ++l)
            cfsarr[i + l * nr] = xi_ell_T.evaluateEll(l, log(rarr[i]));
    out->write2D(cfsarr, nr, xi_ell_T.getNell(), "Xiell_T");
    out->flush();

    /*
    constexpr int N = 100;
    auto jlk = std::make_unique<double[]>(N * bins::NUMBER_OF_P_BANDS + N);
    double dr = radius / N;
    for (int j = 0; j < N; ++j)
        jlk[j] = dr * j;
    for (int imu = 0; imu < bins::NUMBER_OF_MULTIPOLES; ++imu) {
        for (int ik = 0; ik < bins::NUMBER_OF_K_BANDS; ++ik) {
            size_t i = ik + bins::NUMBER_OF_K_BANDS * imu;
            for (int j = 0; j < N; ++j)
                jlk[j + (i + 1) * N] = bins::pp_derivative_cache->evaluate(
                    imu, jlk[j], bins::KBAND_EDGES[ik], bins::KBAND_EDGES[ik + 1]);
        }
    }
    result_file->write(jlk.get(), N * bins::NUMBER_OF_P_BANDS, "PpDerivCache", N);
     result_file->flush();
    */
}

#if 0
void ArinyoP3DModel::_cacheInterp2D_total() {
    constexpr double dlnk = 0.02;
    const int N = ceil((LNKMAX - LNKMIN) / dlnk);
    auto lnP_T = std::make_unique<double[]>(N * N);

    /* Large-scale and small-scale 2Ds */
    for (int iperp = 0; iperp < N; ++iperp) {
        double kperp = exp(LNKMIN + iperp * dlnk);

        for (int iz = 0; iz < N; ++iz) {
            double kz = exp(LNKMIN + iz * dlnk),
                   k = sqrt(kperp * kperp + kz * kz);

            lnP_T[iz + N * iperp] = log(evalExplicit(k, kz) + SAFE_ZERO);
        }
    }

    interp2d_pT.setInterp2D(LNKMIN, dlnk, LNKMIN, dlnk, lnP_T.get(), N, N);

    /* Large-scale and small-scale 1Ds */
    for (int i = 0; i < N; ++i) {
        double k = exp(LNKMIN + i * dlnk);

        lnP_T[i] = log(evalExplicit(k, 0) + SAFE_ZERO);
        lnP_T[i + N] = log(evalExplicit(k, k) + SAFE_ZERO);
    }

    interp2d_pT.setInterpX(LNKMIN, dlnk, N, lnP_T.get());
    interp2d_pT.setInterpY(LNKMIN, dlnk, N, lnP_T.get() + N);
}


void ArinyoP3DModel::_cacheInterp2D_multipoles() {
    constexpr double dlnk = 0.02;
    const int N = ceil((LNKMAX - LNKMIN) / dlnk);

    MultipoleInterpolation Pell_S;
    FFTLog fht(Nhankel);

    int Nres = Nhankel - 2 * ltrunc;
    double MY_2PI_CUBED = MY_PI * 2.0;
    MY_2PI_CUBED *= MY_2PI_CUBED * MY_2PI_CUBED;
    MY_2PI_CUBED = sqrt(MY_2PI_CUBED);

    for (int l = 0; l < ArinyoP3DModel::MAX_NUM_L; ++l) {
        double mu = 2 * l + 0.5;
        fht.construct(mu, KMIN, 1 / KMIN, 0, 0);

        for (int i = 0; i < Nhankel; ++i) {
            double r2 = fht.k[i] * fht.k[i];
            fht.field[i] = xi_ell_T.evaluateEll(l, log(fht.k[i]))
                            * fht.k[i] * sqrt(fht.k[i]) * tophat2(r2);
        }

        fht.transform();
        int sgn = (l % 2 == 0) ? 1 : -1;
        for (int i = 0; i < Nhankel; ++i)
            fht.field[i] *= sgn * MY_2PI_CUBED / (sqrt(fht.r[i]) * fht.r[i]);

        Pell_S.setInterpEll(
            l, log(fht.k[ltrunc]), fht.getDLn(), Nres, fht.field + ltrunc);
    }

    interp2d_pS = Pell_S.toDiscreteLogInterpolation2D(LNKMIN, dlnk, N);

    // Large scale
    auto lnP_T = std::make_unique<double[]>(N * N);

    /* Large-scale and small-scale 2Ds */
    for (int iperp = 0; iperp < N; ++iperp) {
        double kperp = exp(LNKMIN + iperp * dlnk);

        for (int iz = 0; iz < N; ++iz) {
            double kz = exp(LNKMIN + iz * dlnk);

            lnP_T[iz + N * iperp] =    (interp2d_pT.evaluate(kperp, kz)
                                        - interp2d_pS.evaluate(kperp, kz)
                                        + SAFE_ZERO);
        }
    }

    interp2d_pL.setInterp2D(LNKMIN, dlnk, LNKMIN, dlnk, lnP_T.get(), N, N);

    /* Large-scale and small-scale 1Ds */
    for (int i = 0; i < N; ++i) {
        double k = exp(LNKMIN + i * dlnk);

        lnP_T[i] = (interp2d_pT.evaluate(k, 0) - interp2d_pS.evaluate(k, 0)
                       + SAFE_ZERO);
        lnP_T[i + N] = (interp2d_pT.evaluate(k, k)
                           - interp2d_pS.evaluate(k, k) + SAFE_ZERO);
    }

    interp2d_pL.setInterpX(LNKMIN, dlnk, N, lnP_T.get());
    interp2d_pL.setInterpY(LNKMIN, dlnk, N, lnP_T.get() + N);
}
#endif
