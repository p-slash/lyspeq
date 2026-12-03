#ifndef PP_DERIVATIVE_CACHE_H
#define PP_DERIVATIVE_CACHE_H

#include <cmath>
#include <memory>
#include <vector>

#include "gsl/gsl_sf_bessel.h"

#include "mathtools/discrete_interpolation.hpp"
#include "mathtools/mathutils.hpp"

/* Supports only tophat */
class PpDerivativeCache {
    std::vector<std::unique_ptr<DiscreteCubicInterpolation1D>> _spls;
public:
    constexpr static double X_MAX = 1e3;
    constexpr static int NX = 10001;
    constexpr static double DX = X_MAX / (NX - 1.0);

    int Nell, _n, Nk, Ntotal;
    const double *kedges;

    PpDerivativeCache(int Nell, int n, int Nk, const double *kedges);

    double evaluate(int ell, float r, double k1, double k2) const {
        r += 1e-10;  // Avoid division by zero
        double x2 = k2 * r, x1 = k1 * r;
        // if (x2 > X_MAX)
        //     throw std::out_of_range("PpDerivativeCache::evaluate: x out of range");
        double y1 = _spls[ell]->evaluate(x1),
               y2 = _spls[ell]->evaluate(x2);
        return (y2 - y1) / fast_pow(r, _n + 1);
    }
};

#endif // PP_DERIVATIVE_CACHE_H
