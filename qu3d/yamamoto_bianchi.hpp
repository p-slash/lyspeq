#ifndef YAMAMOTO_BIANCHI_H
#define YAMAMOTO_BIANCHI_H

#include <array>
#include <vector>
#include "mathtools/mathutils.hpp"

namespace yama {
    // Coefficient of t^n in the Legendre polynomial P_L(t).
    double legendreCoefEvenEll(int L, int n);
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
        YamamotoBianchiTerms(int nell_max);
        const Terms& getTerms(int n) const { return terms_[n]; }

        // const std::vector<std::array<int, 3>>& getPowers(int n) const {
        //     return powers_[n]; }
        // const std::vector<double>& getMultinomialCoeffs(int n) const {
        //     return multinomialCoeffs_[n]; }
        // const std::vector<double>& getLegendreCoeffs(int n) const { 
        //     return legendreCoeffs_[n]; }

    private:
        int n_;
        std::vector<Terms> terms_;
    };
}

#endif
