#ifndef SHT_HPP
#define SHT_HPP

#include <algorithm>
#include <memory>
#include <vector>

#include "sht.h"

/**
 * RAII wrapper around the scalar (spin-0) spherical harmonic transform in
 * sht.c. It owns one set of harmonic coefficients (Alm) and one
 * equirectangular grid map (map), and exposes:
 *   - synthesis():  Alm -> map
 *   - analysis():   map -> Alm (the transpose of synthesis, NOT its inverse)
 *   - interpolate():         map -> value at an arbitrary (theta, phi)
 *   - reverseInterpolate():  value at (theta, phi) -> map (transpose of
 *                            interpolate)
 *
 * Typical use, projecting point values f_i at (theta_i, phi_i) onto
 * harmonics (cf. sht_demo.cpp):
 *
 *     SHT sht(lmax, pm_order, nspace);
 *     for (i ...) sht.reverseInterpolate(theta[i], phi[i], f[i]);
 *     sht.analysis();          // sht.Alm.coefs[l][m] now holds the result
 *
 * and the reverse direction, evaluating a harmonic expansion at points:
 *
 *     // fill sht.Alm.coefs[l][m]
 *     sht.synthesis();
 *     for (i ...) f[i] = sht.interpolate(theta[i], phi[i]);
 *
 * Coordinates
 * -----------
 * theta is the colatitude in [0, pi] and phi is the longitude in [0, 2pi)
 * (use LONGITUDE_FIX from sht.h). Neither is range-checked; values outside
 * these ranges index outside the map and corrupt memory.
 *
 * Harmonic coefficients (Alm)
 * ---------------------------
 * Real spherical harmonics, l = 0..lmax, m = -l..l, accessed as
 * Alm.coefs[l][m]. m > 0 holds the cos(m phi) part, m < 0 the sin(|m| phi)
 * part, and m = 0 the axisymmetric part. The flat storage is
 * Alm.vector[l * (l + 1) + m], with Alm.Nmode = (lmax + 1)^2 entries.
 *
 * Grid map (map)
 * --------------
 * map.matrix[x][y] is the field at longitude phi = x * delta and latitude
 * y * delta, i.e. colatitude theta = pi/2 - y * delta, where
 * delta = 2 pi / nspace. The physical sphere is
 * x in [0, nspace), y in [-nspace/4, nspace/4] (south to north pole).
 * Each side is padded by pm_order + 1 cells so the interpolation stencil
 * (2 * pm_order + 2 points per axis) never leaves the array. The padding
 * is part of the range passed to synthesis() and analysis(), so synthesis()
 * fills it consistently and analysis() correctly folds back anything
 * reverseInterpolate() deposited there.
 *
 * Accumulation
 * ------------
 * Every operation ADDS to its output; nothing overwrites:
 *   - synthesis() and reverseInterpolate() add into map;
 *   - analysis() adds into Alm.
 * Both buffers are zeroed on construction. Call zeroAlm() before
 * analysis() to reuse the object. There is no map-zeroing helper; use
 * std::fill_n(map.vector + map.nmin, map.nmax - map.nmin + 1, 0) before
 * reusing the map.
 *
 * Constraints and failure modes
 * -----------------------------
 *   - nspace must be a multiple of 4, preferably a power of two times a
 *     small odd number (FFT efficiency).
 *   - nspace must oversample lmax: roughly nspace >= 2 * lmax + 1 rounded
 *     up to an FFT-friendly length. Otherwise synthesis()/analysis() print
 *     an error and call exit(1).
 *   - pm_order <= 10 (interpolating polynomial of order 2 * pm_order + 1).
 *   - Copying is not safe: the implicit copy constructor/assignment copy the
 *     raw pointers, so two objects would free the same memory. Pass by
 *     reference.
 *   - Thread safety: sht.c keeps static caches unless compiled with
 *     -DTHREAD_SAFE_SHT. Concurrent reverseInterpolate() calls on the same
 *     object also race on the map.
 *   - interpolate() and reverseInterpolate() allocate small scratch buffers
 *     on every call; this is costly in tight loops over many points.
 */
class SHT
{
    long lmax, nspace, quarter_nspace;
    int pm_order;

public:
    /// Real harmonic coefficients, Alm.coefs[l][m], l <= lmax, |m| <= l.
    SPHERE_MODES Alm;
    /// Padded equirectangular grid, map.matrix[x][y]; see class docs.
    DOUBLE_MAP map;

    /**
     * Allocates zero-initialized Alm and map.
     *
     * @param ellmax Maximum multipole l of the expansion.
     * @param pm_o   Particle-mesh interpolation order (<= 10). Higher is
     *               more accurate but wider (2 * pm_o + 2 cells per axis).
     * @param nsp    Number of grid points around a full great circle
     *               (delta = 2 pi / nsp). Must be a multiple of 4 and
     *               oversample ellmax.
     */
    SHT(long ellmax, int pm_o, long nsp)
            : lmax(ellmax), pm_order(pm_o), nspace(nsp)
    {
        quarter_nspace = nspace / 4;

        allocate_sphere_modes(&Alm, lmax);
        allocate_double_map(
            &map, -pm_order - 1,
            nspace + pm_order + 1,
            -quarter_nspace - pm_order - 1,
            quarter_nspace + pm_order + 1,
            0);
    }
    SHT(const SHT&) = delete;
    SHT& operator=(const SHT&) = delete;
    ~SHT() {
        deallocate_sphere_modes(&Alm);
        deallocate_double_map(&map);
    }

    /// Sets all harmonic coefficients to zero. The map is left unchanged.
    void zeroAlm() {
        std::fill_n(Alm.vector, Alm.Nmode, 0);
    }
    /// Sets all map values to zero. The harmonic coefficients are left unchanged.
    void zeroMap() {
        std::fill_n(map.vector + map.nmin, map.nmax - map.nmin + 1, 0);
    }

    /**
     * Grid to harmonics: Alm += A^T map, where A is the synthesis operator.
     * This is the transpose of synthesis(), not its inverse, so
     * synthesis() followed by analysis() does not give back the original
     * Alm. Paired with reverseInterpolate(), it computes the transpose of
     * "evaluate the expansion at these points". Reads the full padded map.
     */
    void analysis() {
        sht_grid_analysis_1(
            Alm.coefs, map.matrix, lmax, nspace,
            map.xmin, map.xmax, map.ymin, map.ymax,
            nullptr, 0);
    }

    /**
     * Harmonics to grid: map += A Alm, i.e. evaluates
     * sum_lm Alm[l][m] Y_lm on every grid node, padding included.
     * Call this before interpolate().
     */
    void synthesis() {
        sht_grid_synthesis_1(
            Alm.coefs, map.matrix, lmax, nspace,
            map.xmin, map.xmax, map.ymin, map.ymax,
            nullptr, 0);
    }

    /**
     * Mesh to point: returns the map interpolated at (theta, phi) with a
     * polynomial of order 2 * pm_order + 1 in each direction.
     *
     * @param theta Colatitude in [0, pi].
     * @param phi   Longitude in [0, 2pi).
     */
    double forwardInterpolate(double theta, double phi) const {
        double result = 0;
        forward_sphere_pm_1(
            map.matrix, &theta, &phi, &result, pm_order, 1, quarter_nspace);
        return result;
    }

    /**
     * Point to mesh: adds val to the map nodes around (theta, phi) using
     * the same weights as interpolate(), i.e. the exact transpose of it.
     * Contributions accumulate across calls.
     *
     * @param theta Colatitude in [0, pi].
     * @param phi   Longitude in [0, 2pi).
     * @param val   Value deposited on the map.
     */
    void reverseInterpolate(double theta, double phi, double val) {
        reverse_sphere_pm_1(
            map.matrix, &theta, &phi, &val, pm_order, 1, quarter_nspace);
    }
};

class RadialSHT
{
    float R1, R2, _dr;
    int NSHELLS;
    std::vector<std::unique_ptr<SHT>> shells;
public:
    /**
     * Constructor for RadialSHT.
     *
     * @param r1    Inner radius.
     * @param r2    Outer radius.
     * @param nr    Number of shells.
     * @param ellmax Maximum multipole l of the expansion.
     * @param pm_o   Particle-mesh interpolation order (<= 10). Higher is
     *               more accurate but wider (2 * pm_o + 2 cells per axis).
     * @param nsp    Number of grid points around a full great circle
     *               (delta = 2 pi / nsp). Must be a multiple of 4 and
     *               oversample ellmax.
     */
    RadialSHT(double r1, double r2, int nr,long ellmax, int pm_o, long nsp)
        : R1(r1), R2(r2), NSHELLS(nr)
    {
        _dr = (R2 - R1) / NSHELLS;
        shells.reserve(NSHELLS);
        for (int i = 0; i < NSHELLS; i++)
            shells.push_back(std::make_unique<SHT>(ellmax, pm_o, nsp));
    }
    RadialSHT(const RadialSHT&) = delete;
    RadialSHT& operator=(const RadialSHT&) = delete;

    /**
     * Interpolate the map at a given radius and angular coordinates.
     *
     * @param r     Radius in [R1, R2].
     * @param theta Colatitude in [0, pi].
     * @param phi   Longitude in [0, 2pi).
     */
    double forwardInterpolate(float r, double theta, double phi) const {
        int i1 = static_cast<int>((r - R1) / _dr);
        int i2 = std::clamp(i1 + 1, 0, NSHELLS - 1);
        double w2 = (r - (R1 + i1 * _dr)) / _dr;
        double w1 = 1 - w2;
        return w1 * shells[i1]->forwardInterpolate(theta, phi) +
               w2 * shells[i2]->forwardInterpolate(theta, phi);
    }

    /**
     * Reverse interpolate the map at a given radius and angular coordinates.
     *
     * @param r     Radius in [R1, R2].
     * @param theta Colatitude in [0, pi].
     * @param phi   Longitude in [0, 2pi).
     * @param val   Value to deposit on the map.
     */
    void reverseInterpolate(float r, double theta, double phi, double val) {
        int i1 = static_cast<int>((r - R1) / _dr);
        int i2 = std::clamp(i1 + 1, 0, NSHELLS - 1);
        double w2 = (r - (R1 + i1 * _dr)) / _dr;
        double w1 = 1 - w2;
        shells[i1]->reverseInterpolate(theta, phi, w1 * val);
        shells[i2]->reverseInterpolate(theta, phi, w2 * val);
    }

    void zeroAlm() {
        for (auto& shell : shells) {
            shell->zeroAlm();
        }
    }
    void zeroMap() {
        for (auto& shell : shells) {
            shell->zeroMap();
        }
    }

    void analysis() {
        for (auto& shell : shells) {
            shell->analysis();
        }
    }
    void synthesis() {
        for (auto& shell : shells) {
            shell->synthesis();
        }
    }
};
#endif // SHT_HPP
