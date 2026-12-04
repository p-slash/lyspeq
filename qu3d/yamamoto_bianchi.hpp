#ifndef YAMAMOTO_BIANCHI_H
#define YAMAMOTO_BIANCHI_H

#include <array>
#include <vector>

/* Cartesian (Bianchi et al. 2015; Scoccimarro 2015) decomposition of the
   Yamamoto local line-of-sight Legendre weights for even multipoles
   L = 2 ell, ell = 0, ..., nell - 1.

   With D = 2 (nell - 1) and unit vectors k^, x^,

       P_2ell(k^ . x^) = sum_{|alpha| = D} g_{ell, alpha}(k^) x^alpha,

   where every lower power (k^ . x^)^n is homogenized to degree D with
   (x^ . x^)^{(D - n) / 2} = 1. A single set of (D + 1)(D + 2) / 2 FFTs of
   x^alpha delta(x) therefore gives all multipoles:

       F_2ell(k) = sum_alpha g_{ell, alpha}(k^) FFT[x^alpha delta](k).

   For nell = 4 (L <= 6) that is 28 FFTs. */
class YamamotoBianchi {
public:
    explicit YamamotoBianchi(int nell);

    int size() const { return static_cast<int>(powers.size()); }
    int degree() const { return D; }
    int numMultipoles() const { return nell; }
    const std::array<int, 3>& power(int a) const { return powers[a]; }

    // x^alpha for moment a.
    double losWeight(int a, const double xhat[3]) const;

    /* Fills out[ell] = g_{ell, alpha_a}(k^) for ell < nell. kpow[c][p] must
       hold khat[c]^p for p = 0..D. */
    void kWeights(int a, const double (*kpow)[13], double *out) const;

    static constexpr int MAX_DEGREE = 12;

private:
    struct Term { double coef; int p, q, s; };

    int nell, D;
    std::vector<std::array<int, 3>> powers;
    // terms[a * nell + ell]
    std::vector<std::vector<Term>> terms;
};

#endif
