#include <cmath>
#include <stdexcept>

#include <gsl/gsl_errno.h>
#include <gsl/gsl_integration.h>
#include <gsl/gsl_sf_bessel.h>

#include "core/omp_manager.hpp"
#include "qu3d/radial_deriv_table.hpp"

namespace {
    struct IntegrandParamsKJl {
        const RadialDerivTable::Kernel *K;
        int ell, ik, l;
        double r;
    };

    double _integrand_k_jl(double k, void *vp) {
        const IntegrandParamsKJl *p = static_cast<const IntegrandParamsKJl*>(vp);
        return k * k * (*p->K)(p->ell, p->ik, k)
               * gsl_sf_bessel_jl(p->l, k * p->r);
    }
}


void RadialDerivTable::build(
        int Nell, const Kernel &K,
        const std::vector<std::vector<double>> &knots, double rmax,
        double kdr_max, int min_nodes_per_rmax
) {
    /* Each band is integrated piecewise between its knots, so kinks in K
       (e.g. triangular kernels) do not slow down the quadrature. */
    constexpr size_t GSL_WORKSPACE_SIZE = 200;
    constexpr double EPS_REL = 1e-10, EPS_ABS = 1e-13;

    const int Nk = knots.size();
    if (Nell < 1 || Nk < 1 || !(rmax > 0))
        throw std::invalid_argument(
            "RadialDerivTable::build: need Nell, knots and rmax > 0.");

    double kmax = 0;
    for (const auto &kn : knots) {
        if (kn.size() < 2 || !std::is_sorted(kn.begin(), kn.end()))
            throw std::invalid_argument(
                "RadialDerivTable::build: knots of each band must be "
                "sorted and have at least two points.");
        kmax = std::max(kmax, kn.back());
    }

    const double dr = std::min(kdr_max / kmax, rmax / min_nodes_per_rmax);

    nell_ = Nell;
    nk_ = Nk;
    nr_ = static_cast<int>(ceil(rmax / dr)) + 3;
    inv_dr_ = 1.0 / dr;
    table_.assign(static_cast<size_t>(Nell) * nr_ * Nk, 0.0);
    double *table = table_.data();
    const int nr = nr_;

    // Failing to hit the tolerance is not fatal; non-finite values are.
    gsl_error_handler_t *old_handler = gsl_set_error_handler_off();

    #pragma omp parallel
    {
        gsl_integration_workspace *work =
            gsl_integration_workspace_alloc(GSL_WORKSPACE_SIZE);
        gsl_function Func;
        Func.function = &_integrand_k_jl;
        double err;

        #pragma omp for schedule(dynamic, 4) collapse(2)
        for (int ell = 0; ell < Nell; ++ell) {
            for (int node = 0; node < nr; ++node) {
                const double pref = (ell % 2 == 1 ? -1.0 : 1.0);
                IntegrandParamsKJl params{&K, ell, 0, 2 * ell, node * dr};
                Func.params = &params;
                double *t = table + (static_cast<size_t>(ell) * nr + node) * Nk;
                for (int ik = 0; ik < Nk; ++ik) {
                    params.ik = ik;
                    const std::vector<double> &kn = knots[ik];
                    double sum = 0;
                    for (size_t s = 0; s + 1 < kn.size(); ++s) {
                        if (!(kn[s + 1] > kn[s]))  continue;
                        double result = 0;
                        gsl_integration_qag(
                            &Func, kn[s], kn[s + 1], EPS_ABS, EPS_REL,
                            GSL_WORKSPACE_SIZE, GSL_INTEG_GAUSS31, work,
                            &result, &err);
                        sum += result;
                    }
                    t[ik] = pref * sum;
                }
            }
        }

        gsl_integration_workspace_free(work);
    }
    gsl_set_error_handler(old_handler);

    if (!std::all_of(table_.begin(), table_.end(),
                     [](double x) { return std::isfinite(x); }))
        throw std::runtime_error(
            "Non-finite value in RadialDerivTable::build. "
            "Check that k^2 K(k) is integrable at the first k edge.");
}
