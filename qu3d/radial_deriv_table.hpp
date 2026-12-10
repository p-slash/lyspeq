#ifndef RADIAL_DERIV_TABLE_H
#define RADIAL_DERIV_TABLE_H

#include <algorithm>
#include <functional>
#include <vector>

/* Tabulates, for every (ell, node, ik),
       T[ell][node][ik] = (-1)^ell int k^2 K(ell, ik, k) j_2ell(k r) dk
   at r = node * dr on a uniform grid. Values are read with 4-point Lagrange
   weights. A pair at separation r with weight c contributes to band
   (ell, ik) c * P_2ell(mu) * T(r) / (2 pi^2); callers histogram
   c * P_2ell(mu) * weights into H and contract H with the table once.

   Used for the cross-sightline particle-particle (PP) derivatives
   (ArinyoP3DModel) and for the within-sightline (BD) derivatives
   (Qu3DEstimator). */
class RadialDerivTable {
public:
    /* K(ell, ik, k): band kernel including any 1/k^N factor. */
    using Kernel = std::function<double(int ell, int ik, double k)>;

    /* knots[ik]: sorted points; K(ell, ik, .) is smooth between consecutive
       knots and zero outside [knots[ik].front(), knots[ik].back()].
       dr = min(kdr_max / kmax, rmax / min_nodes_per_rmax), where the
       4-point Lagrange error scales as (k dr)^4. */
    void build(
        int Nell, const Kernel &K,
        const std::vector<std::vector<double>> &knots, double rmax,
        double kdr_max=0.01, int min_nodes_per_rmax=500);

    bool empty() const { return table_.empty(); }
    int nodes() const { return nr_; }
    int nell() const { return nell_; }
    int nk() const { return nk_; }
    int ntotal() const { return nell_ * nk_; }
    double dr() const { return 1.0 / inv_dr_; }

    /* Fills w[0..3] with 4-point Lagrange weights; returns the first node. */
    int weights(double r, double *w) const {
        const double x = r * inv_dr_;
        const int base = std::clamp(static_cast<int>(x) - 1, 0, nr_ - 4);
        const double u = x - base;
        const double um1 = u - 1.0, um2 = u - 2.0, um3 = u - 3.0;
        w[0] = -um1 * um2 * um3 / 6.0;
        w[1] = u * um2 * um3 / 2.0;
        w[2] = -u * um1 * um3 / 2.0;
        w[3] = u * um1 * um2 / 6.0;
        return base;
    }

    /* acc[ell * Nk + ik] += sum_{node in [lo, hi]}
                             H[ell * h_stride + node] * T[ell][node][ik].
       h_stride = nodes() for one histogram per ell (PP), or 0 to share
       one histogram across all ell (BD: mu = 1 for every pair). */
    void contract(
            const double *H, int h_stride, int lo, int hi, double *acc
    ) const {
        for (int ell = 0; ell < nell_; ++ell) {
            double *a = acc + ell * nk_;
            const double *h = H + static_cast<size_t>(ell) * h_stride;
            for (int node = lo; node <= hi; ++node) {
                const double hn = h[node];
                const double *t = row(ell, node);
                #pragma omp simd
                for (int ik = 0; ik < nk_; ++ik)
                    a[ik] += hn * t[ik];
            }
        }
    }

    /* T[ell][.][ik] interpolated to r. */
    double eval(int ell, int ik, double r) const {
        double w[4];
        const int base = weights(r, w);
        double result = 0;
        for (int m = 0; m < 4; ++m)
            result += w[m] * row(ell, base + m)[ik];
        return result;
    }

private:
    std::vector<double> table_;
    double inv_dr_ = 0;
    int nr_ = 0, nell_ = 0, nk_ = 0;

    const double* row(int ell, int node) const {
        return table_.data() + (static_cast<size_t>(ell) * nr_ + node) * nk_;
    }
};

#endif
