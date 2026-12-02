#include <cmath>
#include <cstdio>

#include "gsl/gsl_errno.h"
#include "gsl/gsl_integration.h"
#include "gsl/gsl_sf_bessel.h"

#include "qu3d/pp_derivative_cache.hpp"


struct IntegrandParams { int ell, n; };

double integrand(double x, void *vp) {
    const IntegrandParams *p = static_cast<const IntegrandParams*>(vp);
    return pow(x, p->n) * gsl_sf_bessel_jl(p->ell, x);
}

int test_case(int ell, int n, double a, double b, double rtol=1e-8) {
    IntegrandParams params{ell, n};
    gsl_function F;
    F.function = &integrand;
    F.params = &params;

    gsl_integration_workspace *w = gsl_integration_workspace_alloc(10000);
    double truth, err;
    gsl_integration_qag(&F, a, b, 0, 1e-10, 10000, GSL_INTEG_GAUSS61, w, &truth, &err);
    gsl_integration_workspace_free(w);

    double result = PpDerivativeCache::indefinite_integral_xn_jl(ell, n, b)
                    - PpDerivativeCache::indefinite_integral_xn_jl(ell, n, a);
    double scale = fmax(fabs(truth), 1e-3);
    bool ok = fabs(result - truth) < rtol * scale;

    printf("%-6s ell=%d n=%d [%g, %g] result=%.12e truth=%.12e\n",
           ok ? "PASS" : "FAIL", ell, n, a, b, result, truth);
    return ok ? 0 : 1;
}


int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    gsl_set_error_handler_off();
    int nfails = 0;

    const double intervals[][2] = {
        {0., 3.0}, {1.0, 10.0}, {2.5, 20.0},
        {5.0, 50.0}, {10.0, 100.0}, {20.0, 200.0},
        {50.0, 500.0}, {100.0, 1000.0}
    };

    for (int ell = 0; ell <= 6; ell += 2)
        for (int n = -3; n <= ell + 4; ++n)
            for (const auto &iv : intervals)
                nfails += test_case(ell, n, iv[0], iv[1]);

    printf("%s: %d failures\n", nfails ? "FAILED" : "ALL PASSED", nfails);
    return nfails ? 1 : 0;
}
