/* Checks that the Cartesian moment decomposition reproduces the Yamamoto
   Legendre weights: sum_alpha g_{ell,alpha}(k^) x^alpha = P_2ell(k^ . x^). */
#include <cmath>
#include <cstdio>
#include <random>

#include "qu3d/yamamoto_bianchi.hpp"

static double legendreRef(int l, double x) {
    // Bonnet recursion
    double p0 = 1, p1 = x;
    if (l == 0)  return p0;
    for (int n = 1; n < l; ++n) {
        double p2 = ((2 * n + 1) * x * p1 - n * p0) / (n + 1);
        p0 = p1;  p1 = p2;
    }
    return p1;
}

static void randomUnit(std::mt19937_64 &rng, double v[3]) {
    std::normal_distribution<double> g;
    double n = 0;
    for (int i = 0; i < 3; ++i) { v[i] = g(rng); n += v[i] * v[i]; }
    n = std::sqrt(n);
    for (int i = 0; i < 3; ++i)  v[i] /= n;
}

int main() {
    std::mt19937_64 rng(42);
    int nfail = 0;

    for (int nell = 1; nell <= 7; ++nell) {
        YamamotoBianchi yb(nell);
        const int D = yb.degree();
        if (yb.size() != (D + 1) * (D + 2) / 2) {
            std::printf("nell=%d: wrong number of moments %d\n", nell, yb.size());
            ++nfail;
        }

        double maxerr = 0;
        for (int trial = 0; trial < 200; ++trial) {
            double k[3], x[3], kpow[3][13], g[7], sum[7] = {0};
            randomUnit(rng, k);  randomUnit(rng, x);
            for (int c = 0; c < 3; ++c) {
                kpow[c][0] = 1;
                for (int p = 1; p <= D; ++p)  kpow[c][p] = kpow[c][p - 1] * k[c];
            }

            for (int a = 0; a < yb.size(); ++a) {
                yb.kWeights(a, kpow, g);
                double w = yb.losWeight(a, x);
                for (int ell = 0; ell < nell; ++ell)  sum[ell] += g[ell] * w;
            }

            double mu = k[0] * x[0] + k[1] * x[1] + k[2] * x[2];
            for (int ell = 0; ell < nell; ++ell)
                maxerr = std::fmax(maxerr, std::fabs(sum[ell] - legendreRef(2 * ell, mu)));
        }

        std::printf("nell=%d D=%2d moments=%2d max|err|=%.2e\n",
                    nell, D, yb.size(), maxerr);
        if (maxerr > 1e-10)  ++nfail;
    }

    if (nfail) std::printf("FAILED\n");
    else       std::printf("PASSED\n");
    return nfail != 0;
}
