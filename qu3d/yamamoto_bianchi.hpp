#ifndef YAMAMOTO_BIANCHI_H
#define YAMAMOTO_BIANCHI_H

#include <array>
#include <vector>
#include "mathtools/mathutils.hpp"

namespace yama {
    // Coefficient of t^n in the Legendre polynomial P_L(t).
    double legendreCoef(int L, int n);
    // Returns all powers (n1, n2, n3) with n1 + n2 + n3 = n.
    std::vector<std::array<int, 3>> getPowers(int n);
    // Returns the multinomial coefficients for x1^n1 * x2^n2 * x3^n3.
    // i.e., n! / (n1! n2! n3!)
    std::vector<double> getMultinomialCoeffs(
        const std::vector<std::array<int, 3>> &powers);

    // Returns the weight of a point in the direction xhat with the given powers.
    inline
    double getHatWeight(const double xhat[3], const std::array<int, 3> &powers)
    {
        double w = 1;
        for (int c = 0; c < 3; ++c)
            w *= fast_pow(xhat[c], powers[c]);
        return w;
    }

    struct Terms {
        std::vector<std::array<int, 3>> powers;
        std::vector<double> multinomialCoeffs;
        std::vector<double> legendreCoeffs;
    };

    class YamamotoBianchiTerms {
    public:
        YamamotoBianchiTerms(int nell_max) {
            terms_.resize(nell_max + 1);
            for (int n = 0; n <= nell_max; ++n) {
                terms_[n].powers = yama::getPowers(2 * n);
                terms_[n].multinomialCoeffs = 
                    yama::getMultinomialCoeffs(terms_[n].powers);
                for (int ell = 0; ell <= nell_max; ++ell)
                    terms_[n].legendreCoeffs.push_back(
                        yama::legendreCoef(2 * ell, 2 * n));
            }
        }
        const Terms& getTerms(int n) const { return terms_[n]; }
        const int getNumFfts() const {
            int nffts = 0;
            for (const auto &t : terms_)
                nffts += t.powers.size();
            return nffts;
        }
    private:
        std::vector<Terms> terms_;
    };
}

#endif
