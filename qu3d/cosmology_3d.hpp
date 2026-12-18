#ifndef COSMOLOGY_3D_H
#define COSMOLOGY_3D_H

#include <cmath>
#include <functional>
#include <vector>
#include <memory>
#include <string>

#include "core/global_numbers.hpp"
#include "mathtools/discrete_interpolation.hpp"
#include "mathtools/multipole_interpolation.hpp"
#include "mathtools/mathutils.hpp"
#include "io/config_file.hpp"
#include "qu3d/yamamoto_bianchi.hpp"
#include "qu3d/qu3d_file.hpp"
#include "qu3d/radial_deriv_table.hpp"


#ifndef INTERP_COSMO_2D
#define INTERP_COSMO_2D DiscreteBicubicSpline
#endif

namespace fidcosmo {
    const config_map planck18_default_parameters ({
        {"Om", "0.30966"}, {"Or", "5.402015137139352e-05"}, {"h", "0.6766"}
    });

    struct CosmoParams {
        double h, Omega_m, Omega_L, Omega_r;
    };

    class FlatLCDM {
        /* Units are in Mpc/h */
        struct CosmoParams cosmo_params;
        std::unique_ptr<DiscreteCubicInterpolation1D>
            interp_comov_dist, hubble_z, linear_growth, interp_invcomov_dist,
            interp_lnp_linear;

        std::vector<double> _appendLinearExtrapolation(
            double lnk1, double lnk2, double dlnk, int N,
            const std::vector<double> &lnP, double &newlnk1
        );
        void _integrateComovingDist(int nz, const double *z1arr, double *cDist);
        void _integrateLinearGrowth(int nz, const double *z1arr, double *linD);
        void _readFile(const std::string &fname);
    public:
        double z_pivot;
        /* This function reads following keys from config file:
        CosmologyFilename: str
            Use the provided script in py/
            This FITS file should have an 'PLINEAR' extension with LNK and LNP
            columns. Its header should have
            - 'zpivot' for pivot redshift,
            - 'Om' for Matter,
            - 'Or' for Radiation,
            - 'hubble' for Hubble (e.g. 0.6766).
        */
        FlatLCDM(ConfigFile &config);

        /* in (km/s) / (Mpc/h) */
        double getHubble(double z1) const { return hubble_z->evaluate(z1); }

        double getInvHubble(double z1) const {
            return 1 / hubble_z->evaluate(z1); }

        double getComovingDist(double z1) const {
            return interp_comov_dist->evaluate(z1); }

        double getZ1FromComovingDist(double chi) const {
            return interp_invcomov_dist->evaluate(chi); }

        double getLinearGrowth(double z1) const {
            return linear_growth->evaluate(z1); }

        double getLinearPower(double k) {
            if (k == 0)  return 0;
            return exp(interp_lnp_linear->evaluate(log(k))); }

        void write(ioh::Qu3dFile *out);
    };
    /* ## DESI DR2 combined results
        b_F -0.1352
        alpha_F 2.9
        beta_F 1.445
        b_HCD -0.0206
        b_SiIII-1207 -0.0073
        b_SiII-1190 -0.0037
        b_SiII-1193 -0.00318
        b_SiII-1260 -0.00367
        beta_HCD 0.508
        beta_metal 0.5
        sigma_v 5.0

        ## Table 7 (Planck at z=2.4) of Arinyo
        k_p 19.5
        q_1 0.851
        # kvanu = 1.06 
        a_nu 0.548
        b_nu 1.61
        k_nu 1.1121889765315955
    */

    const config_map arinyo_default_parameters ({
        /* These defaults are obtained from Chabanier+24 Table A3 for z=2.4.
           All parameters are fitted to all redshift ranges accounting for errors.
           Note all units are in Mpc / h.
        */
        {"b_F", "0.1195977"}, {"alpha_F", "3.37681"},
        {"beta_F", "1.6633"}, {"k_p", "0.4"}, // {"k_p", "23"},
        {"q_1", "0.774"}, {"a_nu", "0.409"}, {"b_nu", "1.65"},
        {"k_nu", "0.5866"},
        {"b_HCD", "0.05"}, {"beta_HCD", "0.7"}, {"L_HCD", "10.0"}
    });

    const config_map metals_default_parameters ({
        {"b_SiIII-1207", "9.8e-3"}, {"b_SiII-1190", "4.5e-3"},
        {"b_SiII-1193", "3.05e-3"}, {"b_SiII-1260", "4.0e-3"},
        {"beta_metal", "0.5"}, {"sigma_v", "5.0"}
    });

    const config_map other_settings_default_parameters ({
        {"TurnoffSpectrographResolution", "1"},
        {"TurnoffRedshiftEvolution", "0"}
    });

    class ArinyoP3DModel {
    public:
        static constexpr double MAX_R_FACTOR = 20.0;
        static constexpr int NELL_PL_ELL = 3;
    private:
        double _D_pivot, _z1_pivot, _sigma_mpc, _deltar_mpc;
        double b_F, alpha_F, beta_F, k_p, q_1, a_nu, b_nu, k_nu, rscale_long, rmax;
        double b_HCD, beta_HCD, L_HCD, beta_metal, sigma_v;
        double KMAX_HALO, _sqrt_pL_fit_err = 0;

        std::vector<std::pair<double, double>> b_dr_pair_metals;
        std::unique_ptr<DiscreteCubicInterpolation1D> interp_growth;

        std::unique_ptr<INTERP_COSMO_2D> interp2d_cfS;
        std::unique_ptr<DiscreteCubicInterpolation1D>
            interp1d_pT, interp1d_cfS, interp1d_cfT, interp1d_cfL;
        MultipoleInterpolation xi_ell_T, p3d_ell_T;

        RadialDerivTable deriv_table_;

        std::unique_ptr<fidcosmo::FlatLCDM> cosmo;

        void _constructLargeScale(bool use_yamamoto);
        void _constructTotalSmall2Ds();
        void _construcP1D();
        void _getCorrFunc2dS();
        void _getCorrFunc1dL();
        void _calcMultipoles();

        double tophat2(double r2) const {
            const static double _rmax_half = rmax / 2.0;
            double r = sqrt(r2) / _rmax_half;
            if (r > 2)  return 0;
            return 1.0 - 0.75 * r + r * r * r / 16.0;
        }

        double getMetalTerm(
            double kz, double mu2, double bbeta_lya, double lnD) const;

    public:
        bool spectro_off, growth_off;
        DiscreteLogInterpolation2D<
            DiscreteCubicInterpolation1D, INTERP_COSMO_2D
        > interp2d_pL, interp2d_pS, interp2d_pT;

        MultipoleInterpolation interp1d_pL_ell{NELL_PL_ELL};
        /* Coefficients of mu^2n: P_L(k, mu) = sum_n Q_n(k) mu^2n, where
           Q_n = sum_{ell >= n} L_{2ell, 2n} P_2ell. Only with Yamamoto. */
        MultipoleInterpolation interp1d_pL_mu2n{NELL_PL_ELL};
        yama::YamamotoBianchiTerms yamamoto_terms{NELL_PL_ELL};
        /* sqrt(P_L(k, mu)) = sum_n R_n(k) mu^2n, truncated at n < NELL_PL_ELL.
           Only with Yamamoto; used for Gaussian mocks. */
        MultipoleInterpolation interp1d_sqrtpL_mu2n{NELL_PL_ELL};
        /* This function reads following keys from config file:
        b_F: double
        alpha_F (double): Redshift growth power of b_F.
        beta_F: double
        k_p: double
        q_1: double
        a_nu: double
        b_nu: double
        k_nu: double

        TurnoffSpectrographResolution: false by default
        */
        ArinyoP3DModel(ConfigFile &config);
        void setSpectroParams(double sigma, double delta_r) {
            if (spectro_off)  return;
            _sigma_mpc = sigma;  _deltar_mpc = delta_r;
        }
        void construct(bool use_yamamoto);
        double getSpectroWindow2(double kz) const;
        const fidcosmo::FlatLCDM* getCosmoPtr() const { return cosmo.get(); }
        double getRedshiftEvolution(double z1) const {
            if (growth_off)  return 1.0;
            return interp_growth->evaluate(z1);
        }
        double evalExplicit(double k, double kz) const;
        double evalP1d(double kz) const;
        double evalP3dL(double k, int l) const {
            return p3d_ell_T.evaluateEll(l, log(k + 1e-300));
        };
        double apodize(double r) const {
            // const static double _rmax_half = rmax / 2.0;
            const static double _r1 = 0.75 * rmax, _dr = rmax - _r1;
            // if (r > rmax)   return 0.0;

            if (r < _r1) return 1.0;
            // double y = cos((r / _rmax_half - 1.0) * MY_PI / 2.0);
            double y = cos((r - _r1) / _dr * MY_PI / 2.0);
            y *= y;
            return y;
        }
        
        DiscreteCubicInterpolation1D* getInterp1D_S() const { return interp1d_cfS.get(); }
        DiscreteCubicInterpolation1D* getInterp1D_T() const { return interp1d_cfT.get(); }
        DiscreteCubicInterpolation1D* getInterp1D_L() const { return interp1d_cfL.get(); }

        double evalCorrFunc1dT(float rz) const {
            /* Evaluate total (L + S) 1D CF using interpolation.
               rzmin, rzmax boundaries cannot be hit.
            */
            rz = fastlog2(rz);
            return interp1d_cfT->evaluate(rz);
        }

        double evalCorrFunc1dS(float rz) const {
            /* Evaluate small-scale CF using interpolation.
               rzmin boundary cannot be hit.
            */
            // const static float rmaxf = rmax;
            // if (rz > rmaxf)  return 0;
            return interp1d_cfS->evaluate(fastlog2(rz));  // * apodize(rz);
        }

        double getVar1dS() const { return interp1d_cfS->get()[0]; }
        double getVar1dT() const { return interp1d_cfT->get()[0]; }
        double getVar1dL() const { return interp1d_cfL->get()[0]; }
        /* max |(sum_n R_n mu^2n)^2 - P_L| / max_mu P_L over k, mu (Yamamoto) */
        double getSqrtPLFitError() const { return _sqrt_pL_fit_err; }

        #ifndef NUSE_LOGR_INTERP
            double evalCorrFunc2dS(float rperp, float rz) const {
                /* Evaluate small-scale CF using interpolation. */
                const static float
                    rz_min = fastexp2(interp2d_cfS->getX1()),
                    rperp_min = fastexp2(interp2d_cfS->getY1()),
                    rmax2f = rmax * rmax;

                float r2 = rperp * rperp + rz * rz;
                if (r2 > rmax2f)
                    return 0;

                double rzin, rperpin;
                if (rz < rz_min)
                    rzin = interp2d_cfS->getX1();
                else
                    rzin = fastlog2(rz);

                if (rperp < rperp_min)
                    rperpin = interp2d_cfS->getY1();
                else
                    rperpin = fastlog2(rperp);

                return interp2d_cfS->evaluateHermite2(rzin, rperpin)
                       * apodize(sqrt(r2));
            }
        #else
            double evalCorrFunc2dS(float rperp, float rz) const {
                /* Evaluate small-scale CF using interpolation. */
                if (rz > rmax || rperp > rmax)
                    return 0;
                return interp2d_cfS->evaluate(rz, rperp);
            }
        #endif
        
        double getRmax() const { return rmax; }
        /* R_L of the long/short split: P_L = P exp(-k^2 R_L^2),
           P_S = P (1 - exp(-k^2 R_L^2)). */
        double getLongScale() const { return rscale_long; }

        /* Particle-particle (PP) derivative table (see RadialDerivTable). With
           P_2ell(k) = sum_ik theta W_ik(k), it stores for every (ell, node, ik)
           (-1)^ell * int k^2 W_ik(k) j_2ell(k r) dk  at r = node * dr.
           A pair at separation r contributes
           coef * apodize(r) * P_2ell(mu) * (table interpolated to r) to bin
           (ell, ik).

           W(ik, k): band kernel including any 1/k^N factor.
           knots[ik]: sorted points; W_ik is smooth between consecutive knots
           and zero outside [knots[ik].front(), knots[ik].back()]. */
        using BandKernel = std::function<double(int, double)>;
        void setupDerivTable(
            int Nell, const BandKernel &W,
            const std::vector<std::vector<double>> &knots);
        const RadialDerivTable& getDerivTable() const { return deriv_table_; }

        void write(ioh::Qu3dFile *out);
    };
}

#endif
