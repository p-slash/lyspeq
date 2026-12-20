#ifndef MATHUTILS_H
#define MATHUTILS_H
#include <cmath>
#include <cstdint>
#include <cassert>
static inline double kahansum(const double *x, int N) {
    double sum = 0.0, c = 0.0;
    for (int i = 0; i < N; ++i) {
        double y = x[i] - c;
        double t = sum + y;
        c = (t - sum) - y;
        sum = t;
    }
    return sum;
}

static inline double trapz(const double *y, int N, double dx=1.0) {
    double result = y[N - 1] / 2;
    for (int i = N - 2; i > 0; --i)
        result += y[i];
    result += y[0] / 2;
    return result * dx;
}


static inline
bool isClose(double a, double b, double relerr=1e-5, double abserr=1e-8) {
    double mag = std::max(fabs(a), fabs(b));
    return fabs(a - b) < (abserr + relerr * mag);
}


using LegFunc = double(*)(double);
static inline double legendre0(double x) { return 1.0; }
static inline double legendre1(double x) { return x; }
static inline double legendre2(double x) { return (1.5 * x * x - 0.5); }
static inline double legendre3(double x) { return 2.5 * x * (x * x - 0.6); }
static inline double legendre4(double x) {
    double x2 = x * x;
    return 4.375 * x2 * x2 - 3.75 * x2 + 0.375;
}
static inline double legendre6(double x) {
    double x2 = x * x, x4 = x2 * x2, x6 = x4 * x2;
    return 14.4375 * x6 - 19.6875 * x4 + 6.5625 * x2 - 0.3125;
}

static double legendre(int l, double x) {
    switch (l) {
    case 0: return 1.0;  break;
    case 1: return x;  break;
    case 2: return legendre2(x);  break;
    case 3: return legendre3(x);  break;
    case 4: return legendre4(x);  break;
    case 6: return legendre6(x);  break;
    default:
        double il = 1.0 / l;
        return (2.0 - il) * x * legendre(l - 1, x)
               - legendre(l - 2, x) * (1.0 - il);
    }
}

// A plain function pointer cannot capture l, so generate one wrapper per l.
#define LEGENDRE_WRAPPER(L) \
    static double legendre_l##L(double x) { return legendre(L, x); }
LEGENDRE_WRAPPER(5)
LEGENDRE_WRAPPER(7)
LEGENDRE_WRAPPER(8)
LEGENDRE_WRAPPER(9)
LEGENDRE_WRAPPER(10)
LEGENDRE_WRAPPER(11)
LEGENDRE_WRAPPER(12)
LEGENDRE_WRAPPER(13)
LEGENDRE_WRAPPER(14)
LEGENDRE_WRAPPER(15)
LEGENDRE_WRAPPER(16)
#undef LEGENDRE_WRAPPER

#define MAX_LEGENDRE_FUNC_ORDER 16
static inline LegFunc getLegendreFunc(int l) {
    static const LegFunc table[MAX_LEGENDRE_FUNC_ORDER + 1] = {
        legendre0, legendre1, legendre2, legendre3, legendre4, legendre_l5,
        legendre6, legendre_l7, legendre_l8, legendre_l9, legendre_l10,
        legendre_l11, legendre_l12, legendre_l13, legendre_l14, legendre_l15,
        legendre_l16
    };
    assert(l >= 0 && l <= MAX_LEGENDRE_FUNC_ORDER);
    return table[l];
}



// template <int Exp>
// constexpr double fast_pow(double base) {
//     if constexpr (Exp < 0) {
//         return 1.0 / fast_pow<-Exp>(base);
//     } else if constexpr (Exp == 0) {
//         return 1.0;
//     } else if constexpr (Exp == 1) {
//         return base;
//     } else if constexpr (Exp == 2) {
//         return base * base;
//     } else {
//         double half = fast_pow<Exp / 2>(base);
//         if constexpr (Exp % 2 == 0) {
//             return half * half;
//         } else {
//             return half * half * base;
//         }
//     }
// }

static inline
double fast_pow(double base, int exp) {
    // Handle negative exponents safely (using unsigned to avoid INT_MIN overflow)
    unsigned int uexp = static_cast<unsigned int>(exp);
    if (exp < 0) {
        base = 1.0 / base;
        uexp = -uexp;
    }

    double result = 1.0;
    while (uexp > 0) {
        if (uexp & 1) {
            result *= base;
        }
        base *= base;
        uexp >>= 1;
    }
    return result;
}

// Below functions can be found in https://github.com/romeric/fastapprox
/*=====================================================================*
 *                   Copyright (C) 2011 Paul Mineiro                   *
 * All rights reserved.                                                *
 *                                                                     *
 * Redistribution and use in source and binary forms, with             *
 * or without modification, are permitted provided that the            *
 * following conditions are met:                                       *
 *                                                                     *
 *     * Redistributions of source code must retain the                *
 *     above copyright notice, this list of conditions and             *
 *     the following disclaimer.                                       *
 *                                                                     *
 *     * Redistributions in binary form must reproduce the             *
 *     above copyright notice, this list of conditions and             *
 *     the following disclaimer in the documentation and/or            *
 *     other materials provided with the distribution.                 *
 *                                                                     *
 *     * Neither the name of Paul Mineiro nor the names                *
 *     of other contributors may be used to endorse or promote         *
 *     products derived from this software without specific            *
 *     prior written permission.                                       *
 *                                                                     *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND              *
 * CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES,         *
 * INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES               *
 * OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE             *
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER               *
 * OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,                 *
 * INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES            *
 * (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE           *
 * GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR                *
 * BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF          *
 * LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT           *
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY              *
 * OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE             *
 * POSSIBILITY OF SUCH DAMAGE.                                         *
 *                                                                     *
 * Contact: Paul Mineiro <paul@mineiro.com>                            *
 *=====================================================================*/

static inline float fastlog2 (float x) {
    union { float f; uint32_t i; } vx = { x };
    union { uint32_t i; float f; } mx = { (vx.i & 0x007FFFFF) | 0x3f000000 };
    float y = vx.i;
    y *= 1.1920928955078125e-7f;

    return y - 124.22551499f - 1.498030302f * mx.f
           - 1.72587999f / (0.3520887068f + mx.f);
}


// Approximate 2^p, the inverse of fastlog2. Valid for p < 128; inputs below
// -126 are clipped to -126.
static inline float fastexp2 (float p) {
    float offset = (p < 0) ? 1.0f : 0.0f;
    float clipp = (p < -126) ? -126.0f : p;
    int w = clipp;
    float z = clipp - w + offset;
    union { uint32_t i; float f; } v = {
        static_cast<uint32_t>((1 << 23) * (
            clipp + 121.2740575f + 27.7280233f / (4.84252568f - z)
            - 1.49012907f * z))
    };

    return v.f;
}


static inline float fasterlog2 (float x) {
    union { float f; uint32_t i; } vx = { x };
    float y = vx.i;
    y *= 1.1920928955078125e-7f;
    return y - 126.94269504f;
}

// End of Paul Mineiro's code.

#endif
