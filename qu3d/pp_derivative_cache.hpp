#ifndef PP_DERIVATIVE_CACHE_H
#define PP_DERIVATIVE_CACHE_H

#include <cmath>
#include <functional>
#include <memory>
#include <stdexcept>
#include <vector>

#include "gsl/gsl_sf_bessel.h"
#include "gsl/gsl_sf_expint.h"

#include "mathtools/discrete_interpolation.hpp"
#include "mathtools/mathutils.hpp"

class PpDerivativeCache {
    /* Supports only tophat */
    constexpr static double X_MIN = 1e-6, X_MAX = 1e3;
    constexpr static int NX = 10000;
    constexpr static double DX = (X_MAX - X_MIN) / (NX - 1.0);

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

    std::vector<std::unique_ptr<DiscreteCubicInterpolation1D>> _spls;
public:
    static double indefinite_integral_xn_jl(int ell, int n, double x) {
        // Integral x^n * j_l(x) dx
        if (ell == 0)
            return X_n(n - 1, x);
        return (ell + n - 1) * indefinite_integral_xn_jl(ell - 1, n - 1, x)
            - fast_pow(x, n) * gsl_sf_bessel_jl(ell - 1, x);
    }

    int Nell, _n, Nk, Ntotal;
    const double *kedges;

    PpDerivativeCache(int Nell, int n, int Nk, const double *kedges)
        : Nell(Nell), _n(n), Nk(Nk), kedges(kedges) 
    {
        Ntotal = Nell * Nk;
        _spls.reserve(Nell);
        auto xarr = std::make_unique<double[]>(NX);
        auto yarr = std::make_unique<double[]>(NX);
        for (int i = 0; i < NX; ++i)
            xarr[i] = X_MIN + i * DX;
        for (int li = 0; li < Nell; ++li) {
            for (int i = 0; i < NX; ++i)
                yarr[i] = PpDerivativeCache::indefinite_integral_xn_jl(li * 2, _n, xarr[i]);
            if (std::any_of(yarr.get(), yarr.get() + NX, [](double x) {return std::isnan(x);}))
                throw std::runtime_error("NAN in PpDerivativeCache::indefinite_integral_xn_jl");
            _spls.push_back(std::make_unique<DiscreteCubicInterpolation1D>(
                X_MIN, DX, NX, yarr.get()));
        }
    }
    const DiscreteCubicInterpolation1D* get(int ell) const {
        if (ell < 0 || ell >= Nell)
            throw std::out_of_range("PpDerivativeCache::get: ell out of range");
        return _spls[ell].get();
    }
    double evaluate(int ell, double r, double k1, double k2) const {
        double x2 = k2 * r, x1 = k1 * r;
        if (x1 < X_MIN || x2 > X_MAX)
            throw std::out_of_range("PpDerivativeCache::evaluate: x out of range");
        double y2 = _spls[ell]->evaluate(x2), y1 = _spls[ell]->evaluate(x1);
        return (y2 - y1) / fast_pow(r, _n + 1);
    }
};

#endif // PP_DERIVATIVE_CACHE_H
