/* Compares the SkyGrid + exact-test neighbour search against a brute-force
   O(Nq^2 N M) pixel-pair search that uses the expressions of the original
   CosmicQuasar::trimNeighbors. Neighbour lists must be identical. */
#include <cmath>
#include <cstdio>
#include <random>
#include <set>
#include <vector>

#include "qu3d/neighbor_search.hpp"

struct Sightline {
    double u[3];             // unit vector (spherical) or (phi, theta, 0)
    std::vector<float> chi;  // ascending
    std::vector<float> r;    // xyz interleaved, equirectangular only
};

static std::vector<Sightline> makeSightlines(
        std::mt19937_64 &rng, int nq, double max_angle
) {
    std::uniform_real_distribution<double> uni(0, 1);
    std::vector<Sightline> qs(nq);
    for (auto &q : qs) {
        // directions within max_angle of +z
        double th = max_angle * std::sqrt(uni(rng)), ph = 2 * M_PI * uni(rng);
        q.u[0] = std::sin(th) * std::cos(ph);
        q.u[1] = std::sin(th) * std::sin(ph);
        q.u[2] = std::cos(th);

        double c0 = 3400 + 900 * uni(rng);
        int n = 50 + static_cast<int>(400 * uni(rng));
        for (int i = 0; i < n; ++i) {
            double c = c0 + 0.8 * i;

            q.chi.push_back(static_cast<float>(c));
        }
        if (q.chi.empty())  q.chi.push_back(static_cast<float>(c0));
    }
    return qs;
}

static int runSpherical(std::mt19937_64 &rng, double R) {
    auto qs = makeSightlines(rng, 400, 0.04);
    const int nq = qs.size();
    const double R2 = R * R;

    double chi_min = 1e300;
    std::vector<std::array<double, 3>> pts(nq);
    for (int i = 0; i < nq; ++i) {
        pts[i] = {qs[i].u[0], qs[i].u[1], qs[i].u[2]};
        for (float c : qs[i].chi)  chi_min = std::min(chi_min, double(c));
    }

    auto cosAngle = [&qs](int i, int j) {
        return qs[i].u[0] * qs[j].u[0] + qs[i].u[1] * qs[j].u[1] + qs[i].u[2] * qs[j].u[2];
    };

    // Brute force, original expression.
    std::set<std::pair<int, int>> ref;
    for (int i = 0; i < nq; ++i) {
        for (int j = 0; j < i; ++j) {
            double cos_sep_m1 = 2.0 * (1.0 - cosAngle(i, j));
            bool found = false;
            for (float ci : qs[i].chi) {
                for (float cj : qs[j].chi) {
                    double dChi = ci - cj, eChi = ci * cj;
                    if (eChi * (dChi * dChi / eChi + cos_sep_m1) <= R2) { found = true; break; }
                }
                if (found)  break;
            }
            if (found)  ref.insert({i, j});
        }
    }

    nbrsearch::SkyGrid grid(pts, R / chi_min);
    std::set<std::pair<int, int>> got;
    size_t ncand = 0;
    for (int i = 0; i < nq; ++i) {
        grid.forEachNear(pts[i], [&](int j) {
            if (j >= i)  return;
            ++ncand;
            if (nbrsearch::isNeighborSpherical(
                    qs[i].chi.data(), qs[i].chi.size(),
                    qs[j].chi.data(), qs[j].chi.size(),
                    cosAngle(i, j), R2))
                got.insert({i, j});
        });
    }

    bool ok = (ref == got);
    std::printf("spherical R=%4.0f : pairs ref=%zu new=%zu candidates=%zu "
                "cells=%zu  %s\n", R, ref.size(), got.size(), ncand,
                grid.numCells(), ok ? "OK" : "MISMATCH");
    return !ok;
}

static int runEquirect(std::mt19937_64 &rng, double R) {
    const double radial = 3800;
    auto qs = makeSightlines(rng, 400, 0.04);
    const int nq = qs.size();
    const double R2 = R * R;
    std::vector<std::array<double, 3>> pts(nq);
    for (int i = 0; i < nq; ++i) {
        // reuse x, y components as (phi, theta) offsets
        double phi = 1.0 + qs[i].u[0], theta = 1.2 + qs[i].u[1];
        pts[i] = {phi, theta, 0};
        for (float c : qs[i].chi) {
            qs[i].r.push_back(phi * radial);
            qs[i].r.push_back(theta * radial);
            qs[i].r.push_back(c - 3000.0f);  // mesh shift
        }
    }

    auto rperp2Of = [&](int i, int j) {
        double dd = pts[i][1] - pts[j][1], dr = pts[i][0] - pts[j][0];
        return radial * radial * (dd * dd + dr * dr);
    };

    std::set<std::pair<int, int>> ref, got;
    for (int i = 0; i < nq; ++i) {
        for (int j = 0; j < i; ++j) {
            double rperp2 = rperp2Of(i, j);
            if (rperp2 > R2)  continue;
            float rz_max = sqrt(R2 - rperp2);
            bool found = false;
            for (size_t a = 0; a < qs[i].chi.size() && !found; ++a)
                for (size_t b = 0; b < qs[j].chi.size(); ++b)
                    if (fabsf(qs[j].r[3 * b + 2] - qs[i].r[3 * a + 2]) < rz_max) { found = true; break; }
            if (found)  ref.insert({i, j});
        }
    }

    nbrsearch::SkyGrid grid(pts, R / radial);
    for (int i = 0; i < nq; ++i) {
        grid.forEachNear(pts[i], [&](int j) {
            if (j >= i)  return;
            double rperp2 = rperp2Of(i, j);
            if (rperp2 > R2)  return;
            float rz_max = sqrt(R2 - rperp2);
            if (nbrsearch::anyPairWithinLos(
                    qs[i].r.data() + 2, qs[i].chi.size(), qs[j].r.data() + 2,
                    qs[j].chi.size(), rz_max))
                got.insert({i, j});
        });
    }

    bool ok = (ref == got);
    std::printf("equirect  R=%4.0f: pairs ref=%zu new=%zu  %s\n",
                R, ref.size(), got.size(), ok ? "OK" : "MISMATCH");
    return !ok;
}

static int runSegmentBound(std::mt19937_64 &rng) {
    // The continuous bound must never exceed the discrete minimum.
    std::uniform_real_distribution<double> uni(0, 1);
    int nbad = 0;
    for (int t = 0; t < 20000; ++t) {
        double a1 = 3000 + 1500 * uni(rng), b1 = a1 + 500 * uni(rng),
               a2 = 3000 + 1500 * uni(rng), b2 = a2 + 500 * uni(rng),
               c = std::cos(0.05 * uni(rng));
        double bound = nbrsearch::minDist2RadialSegments(a1, b1, a2, b2, c), dmin = 1e300;
        for (int i = 0; i <= 200; ++i)
            for (int j = 0; j <= 200; ++j) {
                double x = a1 + (b1 - a1) * i / 200.0, y = a2 + (b2 - a2) * j / 200.0;
                dmin = std::min(dmin, x * x + y * y - 2 * c * x * y);
            }
        // Brute-force reference itself has rounding ~ eps * chi^2.
        if (bound > dmin + 1e-13 * (b1 * b1 + b2 * b2))  ++nbad;
    }
    std::printf("segment bound: %d violations  %s\n", nbad, nbad ? "MISMATCH" : "OK");
    return nbad != 0;
}

int main() {
    std::mt19937_64 rng(7);
    int nfail = 0;
    nfail += runSegmentBound(rng);
    for (double R : {10.0, 48.0, 120.0}) {
        nfail += runSpherical(rng, R);
        nfail += runSpherical(rng, R);
        nfail += runEquirect(rng, R);
    }
    std::printf(nfail ? "FAILED\n" : "PASSED\n");
    return nfail != 0;
}
