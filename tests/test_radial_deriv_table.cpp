/* Checks RadialDerivTable:
   1. build: L = 0 against the closed form of int_a^b k^2 j_0(k r) dk, and
      L = 2 (with its (-1)^ell sign) against a brute-force Simpson integral.
   2. contract with a shared histogram (h_stride = 0, the within-sightline
      algorithm) against the brute-force pair sum of eval(). */
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include <gsl/gsl_sf_bessel.h>

#include "qu3d/radial_deriv_table.hpp"

// int_a^b k^2 j_0(k r) dk = [sin(k r) - k r cos(k r)] / r^3 |_a^b
static double analytic_j0(double a, double b, double r) {
    if (r == 0)  return (b * b * b - a * a * a) / 3.0;
    auto F = [r](double k) {
        double x = k * r;
        return (sin(x) - x * cos(x)) / (r * r * r);
    };
    return F(b) - F(a);
}

static double simpson(double a, double b, int n, double r, int l, double kn) {
    // int_a^b k^2 (1/k^kn) j_l(k r) dk with n (even) intervals
    double h = (b - a) / n, sum = 0;
    for (int i = 0; i <= n; ++i) {
        double k = a + i * h, f = k * k * pow(k, -kn) * gsl_sf_bessel_jl(l, k * r);
        sum += f * ((i == 0 || i == n) ? 1 : (i % 2 ? 4 : 2));
    }
    return sum * h / 3.0;
}

int main() {
    int nfail = 0;
    const std::vector<std::vector<double>> knots = {
        {0.01, 0.05}, {0.05, 0.1, 0.15}, {0.15, 0.3}};
    const int Nell = 2, Nk = knots.size();
    const double rmax = 200.0;

    // K = 1 for ell = 0; K = 1/k for ell = 1, to exercise the ell argument.
    RadialDerivTable T;
    T.build(Nell, [](int ell, int, double k) { return ell == 0 ? 1.0 : 1.0 / k; },
            knots, rmax);

    double maxerr0 = 0, maxerr2 = 0;
    for (double r : {0.0, 0.37, 3.0, 17.3, 64.0, 150.5, 199.0}) {
        for (int ik = 0; ik < Nk; ++ik) {
            const double a = knots[ik].front(), b = knots[ik].back();
            double ref0 = analytic_j0(a, b, r);
            double ref2 = -simpson(a, b, 200000, r, 2, 1.0);
            double scale0 = analytic_j0(a, b, 0);
            maxerr0 = std::fmax(maxerr0, fabs(T.eval(0, ik, r) - ref0) / scale0);
            maxerr2 = std::fmax(maxerr2, fabs(T.eval(1, ik, r) - ref2) / scale0);
        }
    }
    std::printf("build: L=0 max rel err %.2e, L=2 max rel err %.2e\n",
                maxerr0, maxerr2);
    if (maxerr0 > 1e-8 || maxerr2 > 1e-8)  ++nfail;

    // Shared-histogram contraction vs brute-force pair sum.
    std::mt19937_64 rng(7);
    std::uniform_real_distribution<double> uchi(3500.0, 3500.0 + rmax * 0.95);
    std::normal_distribution<double> g;
    const int N = 300;
    std::vector<double> chi(N), in(N);
    for (int i = 0; i < N; ++i) { chi[i] = uchi(rng); in[i] = g(rng); }

    std::vector<double> H(T.nodes(), 0.0), acc(T.ntotal(), 0.0),
                        ref(T.ntotal(), 0.0);
    double w[4];
    for (int i = 0; i < N; ++i)  H[0] += in[i] * in[i];
    int hi = 3;
    for (int i = 0; i < N; ++i) {
        for (int j = i + 1; j < N; ++j) {
            double c = 2.0 * in[i] * in[j];
            int base = T.weights(fabs(chi[j] - chi[i]), w);
            hi = std::max(hi, base + 3);
            for (int m = 0; m < 4; ++m)  H[base + m] += c * w[m];
        }
    }
    T.contract(H.data(), 0, 0, hi, acc.data());

    for (int ell = 0; ell < Nell; ++ell)
        for (int ik = 0; ik < Nk; ++ik)
            for (int i = 0; i < N; ++i)
                for (int j = 0; j < N; ++j)
                    ref[ell * Nk + ik] += in[i] * in[j]
                        * T.eval(ell, ik, fabs(chi[j] - chi[i]));

    double maxerr_c = 0;
    for (int b = 0; b < T.ntotal(); ++b)
        maxerr_c = std::fmax(maxerr_c, fabs(acc[b] - ref[b]) / (fabs(ref[b]) + 1e-300));
    std::printf("contract (shared H): max rel err %.2e\n", maxerr_c);
    if (maxerr_c > 1e-10)  ++nfail;

    if (nfail) std::printf("FAILED\n");
    else       std::printf("PASSED\n");
    return nfail != 0;
}
