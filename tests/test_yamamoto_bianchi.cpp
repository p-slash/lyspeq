/* Checks that the Cartesian moment decomposition reproduces the Yamamoto
   Legendre weights: sum_alpha g_{ell,alpha}(k^) x^alpha = P_2ell(k^ . x^). */
#include <cmath>
#include <cstdio>
#include <random>

#include "mathtools/mathutils.hpp"
#include "qu3d/yamamoto_bianchi.hpp"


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
        double maxerr = 0;
        for (int trial = 0; trial < 200; ++trial) {
            double k[3], x[3], sum = 0;
            randomUnit(rng, k);  randomUnit(rng, x);
            double muexact = k[0] * x[0] + k[1] * x[1] + k[2] * x[2];
            double legRef = legendre(2 * nell, muexact);

            for (int n1 = 0; n1 <= nell; ++n1) {
                const int n = 2 * n1;
                auto powers = yama::getPowers(n);
                auto multinomialCoeffs = yama::getMultinomialCoeffs(powers);
                const int nterms = powers.size();
                double C_ln = yama::legendreCoef(2 * nell, n);
                for (int t = 0; t < nterms; ++t) {
                    const auto& p = powers[t];
                    double w = yama::getHatWeight(x, p) * yama::getHatWeight(k, p);
                    w *= multinomialCoeffs[t];
                    sum += C_ln * w;
                }
            }

            maxerr = std::fmax(maxerr, std::fabs(sum - legRef));
        }

        std::printf("nell=%d max|err|=%.2e\n", nell, maxerr);
        if (maxerr > 1e-10)  ++nfail;
    }

    const int NELL = 5;
    auto yamamoto = yama::YamamotoBianchiTerms(NELL);
    for (int n = 0; n < NELL; ++n) {
        const auto &term = yamamoto.getTerms(n);
        std::printf("n=%d (rank %d): %zu terms\n", n, 2 * n, term.powers.size());

        std::printf("  Legendre coefs C(2*ell, %d):", 2 * n);
        for (size_t ell = 0; ell < term.legendreCoeffs.size(); ++ell)
            std::printf(" ell=%zu: %.6e;", ell, term.legendreCoeffs[ell]);
        std::printf("\n");

        for (size_t t = 0; t < term.powers.size(); ++t) {
            const auto &p = term.powers[t];
            std::printf("  powers=(%d, %d, %d) multinomial=%.0f\n",
                        p[0], p[1], p[2], term.multinomialCoeffs[t]);
        }
    }

    if (nfail) std::printf("FAILED\n");
    else       std::printf("PASSED\n");
    return nfail != 0;
}
