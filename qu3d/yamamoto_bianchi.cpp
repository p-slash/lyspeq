#include <cmath>

#include "qu3d/yamamoto_bianchi.hpp"

namespace yama {
    inline double factorial(int n) {
        double r = 1;
        for (int i = 2; i <= n; ++i)  r *= i;
        return r;
    }

    // Coefficient of t^n in the Legendre polynomial P_L(t).
    // 2^-L sum_{k=0}^{floor(L/2)} (-1)^k [L! / k! (L - k)!] * [(2L - 2k)! / L! (L - 2k)!] t^n
    // ... (2L - 2k)! / k! (L - k)! (L - 2k)!
    // n = L - 2k, k = (L - n) / 2
    double legendreCoefEvenEll(int L, int n) {
        if ((n > L) || ((L - n) % 2 != 0))  return 0;
        const int k = (L - n) / 2;
        double c = factorial(2 * L - 2 * k)
                   / (std::ldexp(1.0, L) * factorial(k) * factorial(L - k)
                      * factorial(L - 2 * k));
        return (k % 2 == 1) ? -c : c;
    }

    std::vector<std::array<int, 3>> getPowers(int n) {
        std::vector<std::array<int, 3>> powers;
        for (int a = n; a >= 0; --a)
            for (int b = n - a; b >= 0; --b)
                powers.push_back({a, b, n - a - b});
        return powers;
    }

    std::vector<double> getMultinomialCoeffs(const std::vector<std::array<int, 3>> &powers) {
        const int n = powers[0][0] + powers[0][1] + powers[0][2];

        std::vector<double> coeffs;
        const int nterms = powers.size();
        coeffs.reserve(nterms);
        for (int t = 0; t < nterms; ++t) {
            double c = factorial(n);
            for (int j = 0; j < 3; ++j)
                c /= factorial(powers[t][j]);
            coeffs.push_back(c);
        }
        return coeffs;
    }

    YamamotoBianchiTerms::YamamotoBianchiTerms(int nell_max) : n_(nell_max) {
        powers_.resize(nell_max + 1);
        multinomialCoeffs_.resize(nell_max + 1);
        legendreCoeffs_.resize(nell_max + 1);
        for (int n = 0; n <= nell_max; ++n) {
            powers_[n] = yama::getPowers(2 * n);
            multinomialCoeffs_[n] = yama::getMultinomialCoeffs(powers_[n]);
            for (int ell = 0; ell <= nell_max; ++ell)
                legendreCoeffs_[n].push_back(yama::legendreCoefEvenEll(2 * ell, 2 * n));
        }
    }
}
