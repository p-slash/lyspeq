#ifndef NEIGHBOR_SEARCH_H
#define NEIGHBOR_SEARCH_H

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

/* Geometry for finding quasar pairs that have at least one pixel pair
   closer than R. Sightlines are radial segments from the observer.

   The search has two stages:
   1. SkyGrid: bucket sightline directions so that only nearby directions
      are visited (no mesh-sized structures).
   2. An exact pixel-pair test with early exit. Pixel distances use the same
      floating point expressions as the original trimNeighbors, so results
      are identical. */
namespace nbrsearch {
    /* Squared pixel distance in spherical coordinates, exactly as computed
       by the original CosmicQuasar::trimNeighbors (float differences and
       products, promoted to double). cos_sep_m1 = 2 (1 - cos theta). */
    inline double r2Spherical(float ci, float cj, double cos_sep_m1) {
        double dChi = ci - cj, eChi = ci * cj;
        return eChi * (dChi * dChi / eChi + cos_sep_m1);
    }

    /* Lower bound of the squared distance between the radial segments
       [a1, b1] and [a2, b2] (chi > 0) with angle cos c between them.
       d^2 = x^2 + y^2 - 2 c x y is convex with its minimum at the origin
       (outside the box) for |c| < 1; for c = 1 its zero set is x = y,
       which reaches the boundary whenever it crosses the box. So the box
       minimum is on an edge, where the 1D minimum is at clamp(c * other). */
    inline double minDist2RadialSegments(
            double a1, double b1, double a2, double b2, double c
    ) {
        // (x - y)^2 + 2 (1 - c) x y avoids cancelling large terms.
        const double omc2 = 2.0 * (1.0 - c);
        auto d2 = [omc2](double x, double y) { return (x - y) * (x - y) + omc2 * x * y; };
        double best = std::numeric_limits<double>::max();
        for (double x : {a1, b1})
            best = std::min(best, d2(x, std::clamp(c * x, a2, b2)));
        for (double y : {a2, b2})
            best = std::min(best, d2(std::clamp(c * y, a1, b1), y));
        return best;
    }

    /* True if any (i, j) has r2Spherical(c1[i], c2[j]) <= radius2.
       If c2 is sorted ascending, for each i the minimum over j of the convex
       quadratic is next to chi_j = cos_sep * chi_i: O(N log M). */
    inline bool anyPairWithinSpherical(
            const float *c1, int N, const float *c2, int M,
            double cos_sep, double radius2
    ) {
        const double cos_sep_m1 = 2.0 * (1.0 - cos_sep);

        for (int i = 0; i < N; ++i) {
            const float target = c1[i] * cos_sep;
            const int k = std::lower_bound(c2, c2 + M, target) - c2;
            // Neighbours of the vertex, padded by one for rounding.
            for (int j = std::max(0, k - 2); j < std::min(M, k + 2); ++j)
                if (r2Spherical(c1[i], c2[j], cos_sep_m1) <= radius2)
                    return true;
        }
        return false;
    }

    /* Full pair test in spherical coordinates: an O(1) segment bound, then
       the exact pixel test. */
    inline bool isNeighborSpherical(
            const float *c1, int N,
            const float *c2, int M,
            double cos_sep, double radius2
    ) {
        if (N == 0 || M == 0)  return false;

        double a1=c1[0], b1=c1[N - 1], a2=c2[0], b2=c2[M - 1];

        // Relative margin keeps the bound conservative against rounding.
        if (minDist2RadialSegments(a1, b1, a2, b2, cos_sep) > radius2 * (1.0 + 1e-6))
            return false;

        return anyPairWithinSpherical(c1, N, c2, M, cos_sep, radius2);
    }

    /* Equirectangular projection: the line of sight is z. z arrays are
       strided (CosmicQuasar::r is xyz interleaved). True if any pair has
       fabsf(z2[j] - z1[i]) < rz_max, as in the original trimNeighbors. */
    inline bool anyPairWithinLos(
            const float *z1, int N, const float *z2, int M,
            float rz_max
    ) {
        constexpr int stride = 3;

        for (int i = 0; i < N; ++i) {
            const float zi = z1[stride * i];
            // lower_bound over the strided array
            int lo = 0, hi = M;
            while (lo < hi) {
                int mid = (lo + hi) / 2;
                if (z2[stride * mid] < zi)  lo = mid + 1;
                else  hi = mid;
            }
            for (int j = std::max(0, lo - 2); j < std::min(M, lo + 2); ++j)
                if (fabsf(z2[stride * j] - zi) < rz_max)
                    return true;
        }
        return false;
    }

    /* Counts used by the optional low-overlap cut:
       ninc_i = #i with any j within, ninc_j = #j with any i within.
       O(N M); only used when remove_low_overlap is requested. */
    template <class WithinFn>
    void overlapCounts(int N, int M, WithinFn within, int &ninc_i, int &ninc_j) {
        std::vector<char> jmask(M, 0);
        ninc_i = 0;
        for (int i = 0; i < N; ++i) {
            bool in_i = false;
            for (int j = 0; j < M; ++j) {
                if (within(i, j)) { jmask[j] = 1;  in_i = true; }
            }
            ninc_i += in_i;
        }
        ninc_j = std::accumulate(jmask.begin(), jmask.end(), 0);
    }


    /* Buckets points (unit vectors, or (phi, theta, 0)) on a uniform grid
       with cell size h, stored as sorted keys + offsets (CSR). forEachNear
       visits every point in the 27 cells around p, which includes every
       point closer than h to p. */
    class SkyGrid {
    public:
        SkyGrid(const std::vector<std::array<double, 3>> &pts, double h)
        : inv_h(1.0 / h) {
            const int n = pts.size();
            std::vector<int64_t> pkeys(n);
            for (int i = 0; i < n; ++i)  pkeys[i] = keyOf(pts[i]);

            order.resize(n);
            std::iota(order.begin(), order.end(), 0);
            std::sort(order.begin(), order.end(), [&pkeys](int a, int b) {
                return (pkeys[a] < pkeys[b]) || ((pkeys[a] == pkeys[b]) && (a < b));
            });

            for (int i = 0; i < n; ++i) {
                int64_t k = pkeys[order[i]];
                if (keys.empty() || keys.back() != k) {
                    keys.push_back(k);
                    offsets.push_back(i);
                }
            }
            offsets.push_back(n);
        }

        template <class F>
        void forEachNear(const std::array<double, 3> &p, F &&f) const {
            int64_t c[3];
            for (int a = 0; a < 3; ++a)  c[a] = cellOf(p[a]);
            for (int64_t dx = -1; dx <= 1; ++dx)
            for (int64_t dy = -1; dy <= 1; ++dy)
            for (int64_t dz = -1; dz <= 1; ++dz) {
                const int64_t k = pack(c[0] + dx, c[1] + dy, c[2] + dz);
                auto it = std::lower_bound(keys.begin(), keys.end(), k);
                if (it == keys.end() || *it != k)  continue;
                const size_t b = it - keys.begin();
                for (int i = offsets[b]; i < offsets[b + 1]; ++i)
                    f(order[i]);
            }
        }

        size_t numCells() const { return keys.size(); }

    private:
        static constexpr int64_t OFFSET = int64_t(1) << 20, MASK = (int64_t(1) << 21) - 1;
        double inv_h;
        std::vector<int64_t> keys;
        std::vector<int> offsets, order;

        int64_t cellOf(double x) const {
            return static_cast<int64_t>(std::floor(x * inv_h));
        }
        static int64_t pack(int64_t ix, int64_t iy, int64_t iz) {
            return (((ix + OFFSET) & MASK) << 42) | (((iy + OFFSET) & MASK) << 21)
                   | ((iz + OFFSET) & MASK);
        }
        int64_t keyOf(const std::array<double, 3> &p) const {
            return pack(cellOf(p[0]), cellOf(p[1]), cellOf(p[2]));
        }
    };
}

#endif
