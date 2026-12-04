#include <cmath>
#include <stdexcept>

#include "qu3d/yamamoto_bianchi.hpp"

namespace {
    double factorial(int n) {
        double r = 1;
        for (int i = 2; i <= n; ++i)  r *= i;
        return r;
    }

    // Coefficient of t^n in the Legendre polynomial P_L(t).
    double legendreCoef(int L, int n) {
        if ((n > L) || ((L - n) % 2 != 0))  return 0;
        const int k = (L - n) / 2;
        double c = factorial(2 * L - 2 * k)
                   / (std::ldexp(1.0, L) * factorial(k) * factorial(L - k)
                      * factorial(L - 2 * k));
        return (k % 2 == 1) ? -c : c;
    }
}


YamamotoBianchi::YamamotoBianchi(int nell_) : nell(nell_), D(2 * (nell_ - 1))
{
    if (nell < 1 || D > MAX_DEGREE)
        throw std::invalid_argument(
            "YamamotoBianchi: number of multipoles must be in [1, 7].");

    // All alpha with |alpha| = D.
    for (int a = D; a >= 0; --a)
        for (int b = D - a; b >= 0; --b)
            powers.push_back({a, b, D - a - b});

    terms.resize(powers.size() * nell);

    /* Coefficient of x^alpha in
       sum_n c_{L,n} (k.x)^n (x.x)^m, m = (D - n) / 2, where
       (k.x)^n = sum_{|beta|=n} n!/beta! k^beta x^beta and
       (x.x)^m = sum_{|gamma|=m} m!/gamma! x^{2 gamma}.
       So alpha = beta + 2 gamma. */
    for (size_t ia = 0; ia < powers.size(); ++ia) {
        const auto &al = powers[ia];
        for (int ell = 0; ell < nell; ++ell) {
            const int L = 2 * ell;
            auto &tl = terms[ia * nell + ell];
            for (int n = L % 2; n <= L; n += 2) {
                const double cn = legendreCoef(L, n);
                if (cn == 0)  continue;
                const int m = (D - n) / 2;
                for (int g0 = 0; 2 * g0 <= al[0]; ++g0) {
                    for (int g1 = 0; 2 * g1 <= al[1]; ++g1) {
                        const int g2 = m - g0 - g1;
                        if (g2 < 0 || 2 * g2 > al[2])  continue;
                        const int p = al[0] - 2 * g0, q = al[1] - 2 * g1,
                                  s = al[2] - 2 * g2;
                        if (p + q + s != n)  continue;
                        double coef = cn
                            * factorial(n) / (factorial(p) * factorial(q) * factorial(s))
                            * factorial(m) / (factorial(g0) * factorial(g1) * factorial(g2));
                        tl.push_back({coef, p, q, s});
                    }
                }
            }
        }
    }
}


double YamamotoBianchi::losWeight(int a, const double xhat[3]) const {
    const auto &al = powers[a];
    double w = 1;
    for (int c = 0; c < 3; ++c)
        for (int i = 0; i < al[c]; ++i)
            w *= xhat[c];
    return w;
}


void YamamotoBianchi::kWeights(int a, const double (*kpow)[13], double *out) const {
    for (int ell = 0; ell < nell; ++ell) {
        double sum = 0;
        for (const Term &t : terms[a * nell + ell])
            sum += t.coef * kpow[0][t.p] * kpow[1][t.q] * kpow[2][t.s];
        out[ell] = sum;
    }
}
