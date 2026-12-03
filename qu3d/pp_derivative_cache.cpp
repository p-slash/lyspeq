#include <cmath>
#include <cstdio>

#include "gsl/gsl_errno.h"
#include "gsl/gsl_integration.h"

#include "qu3d/pp_derivative_cache.hpp"

constexpr double EPS_REL = 1e-10, EPS_ABS = 0;
constexpr size_t GSL_WORKSPACE_SIZE = 10000;
gsl_integration_workspace *_work_ = nullptr;
gsl_function Func;
struct IntegrandParams { int ell, n; };
double integrand(double x, void *vp) {
    const IntegrandParams *p = static_cast<const IntegrandParams*>(vp);
    return fast_pow(x, p->n) * gsl_sf_bessel_jl(p->ell, x);
}

void init_gsl_integration_workspace() {
    if (!_work_)  _work_ = gsl_integration_workspace_alloc(GSL_WORKSPACE_SIZE);
    Func.function = &integrand;
}
void free_gsl_integration_workspace() {
    if (_work_)  gsl_integration_workspace_free(_work_);
    _work_ = nullptr;
}

double indefinite_integral_xn_jl(int ell, int n, double x) {
    if (x == 0)  return 0;

    IntegrandParams params{ell, n};
    Func.params = &params;

    double truth, err;
    gsl_integration_qag(
        &Func, 0, x, EPS_ABS, EPS_REL, GSL_WORKSPACE_SIZE, GSL_INTEG_GAUSS61,
        _work_, &truth, &err
    );
    return truth;
}

PpDerivativeCache::PpDerivativeCache(int Nell, int n, int Nk, const double *kedges)
    : Nell(Nell), _n(n), Nk(Nk), kedges(kedges) 
{
    Ntotal = Nell * Nk;

    _spls.reserve(Nell);
    auto xarr = std::make_unique<double[]>(NX);
    auto yarr = std::make_unique<double[]>(NX);

    for (int i = 0; i < NX; ++i)
        xarr[i] = i * DX;

    init_gsl_integration_workspace();
    for (int li = 0; li < Nell; ++li) {
        for (int i = 0; i < NX; ++i)
            yarr[i] = indefinite_integral_xn_jl(li * 2, _n, xarr[i]);

        if (std::any_of(yarr.get(), yarr.get() + NX, [](double x) {return std::isnan(x);}))
            throw std::runtime_error("NAN in PpDerivativeCache::indefinite_integral_xn_jl");

        _spls.push_back(std::make_unique<DiscreteCubicInterpolation1D>(
            0.0, DX, NX, yarr.get()));
    }
    free_gsl_integration_workspace();
}

/*
// Citation https://arxiv.org/pdf/1703.06428
    // Bloomfield, Face, Moss (2017)
    // X_n = int x^n sin(x) dx, Y_n = int x^n cos(x) dx. For n < -1, integrate
    // by parts upward in n until reaching the Si/Ci base cases at n = -1.
    static double X_n(int n, double x) {
        if (n == 0)  return -cos(x);
        if (n == -1) return gsl_sf_Si(x);
        if (n < -1)
            return (fast_pow(x, n + 1) * sin(x) - Y_n(n + 1, x)) / (n + 1);
        return n * Y_n(n - 1, x) - fast_pow(x, n) * cos(x);
    }
    static double Y_n(int n, double x) {
        if (n == 0)  return sin(x);
        if (n == -1) return gsl_sf_Ci(x);
        if (n < -1)
            return (fast_pow(x, n + 1) * cos(x) + X_n(n + 1, x)) / (n + 1);
        return fast_pow(x, n) * sin(x) - n * X_n(n - 1, x);
    }
    static double indefinite_integral_xn_jl(int ell, int n, double x) {
        // Integral x^n * j_l(x) dx
        if (ell == 0)
            return X_n(n - 1, x);
        return (ell + n - 1) * indefinite_integral_xn_jl(ell - 1, n - 1, x)
            - fast_pow(x, n) * gsl_sf_bessel_jl(ell - 1, x);
    }
*/
