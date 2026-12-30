#include <cmath>

#include "mathtools/real_field_3d.hpp"
#include "mathtools/matrix_helper.hpp"
// #include <algorithm>
#include <cassert>

const double MY_PI = 3.14159265358979323846;
#define A_LANCZOS 3

inline double sinc(double x) {
    if (x == 0)  return 1.0;
    return sin(x) / x;
}


inline double lanczos(double x) {
    if (x == 0)  return 1.0;
    // if (fabs(x) > A_LANCZOS)  return 0.0;
    double pix = MY_PI * x, pix2 = pix * pix;
    return A_LANCZOS * sin(pix) * sin(pix / A_LANCZOS) / pix2;
}


double _hanning(double x, double x1, double x2) {
    double dx = x2 - x1;
    if (x < x1)  return 1.0;
    if (x > x2)  return 0;
    double r = cos((x - x1) * MY_PI / 2 / dx);
    return r * r;
}


double getApodizedInverseInterpolationKernel(double k, double a, int p=2) {
    double window = sinc(k * a / 2.0), knyq = MY_PI / a,
           hann = _hanning(k, knyq * RealField3D::H_NYQ_1, knyq * RealField3D::H_NYQ_2);
    window = (pow(window, -p) - 1.0) * hann + 1.0;
    return window;
}


std::function<double(size_t, size_t)> RealField3D::getNormFunc(
        const RealField3D *mesh, const RealField3D *other,
        bool predeconvolve
) {
    std::function<double(size_t, size_t)> my_norm;
    if ((other == nullptr) || (mesh == other)) {
        if (predeconvolve)
            my_norm = [mesh](size_t ij, size_t k) {
                size_t jj = k + mesh->ngrid_kz * ij;
                double window = mesh->iasgn_window_xy2[ij] * mesh->iasgn_window_z2[k];
                return std::norm(mesh->field_k[jj]) * window;
            };
        else
            my_norm = [mesh](size_t ij, size_t k) {
                size_t jj = k + mesh->ngrid_kz * ij;
                return std::norm(mesh->field_k[jj]);
            };
    }
    else {
        if (predeconvolve)
            my_norm = [mesh, other](size_t ij, size_t k) {
                size_t jj = k + mesh->ngrid_kz * ij;
                double window = mesh->iasgn_window_xy2[ij] * mesh->iasgn_window_z2[k];
                return (mesh->field_k[jj].real() * other->field_k[jj].real()
                        + mesh->field_k[jj].imag() * other->field_k[jj].imag()) * window;
            };
        else
            my_norm = [mesh, other](size_t ij, size_t k) {
                size_t jj = k + mesh->ngrid_kz * ij;
                return mesh->field_k[jj].real() * other->field_k[jj].real()
                + mesh->field_k[jj].imag() * other->field_k[jj].imag();
            };
    }
    return my_norm;
}

std::unique_ptr<double[]> RealField3D::estimateIsotropicPower(
        const RealField3D &mesh, int nbins
) {
    auto results = std::make_unique<double[]>(nbins);
    auto weights = std::make_unique<double[]>(nbins);
    float amax = *std::max_element(mesh.dx, mesh.dx + 3);
    double knyq = MY_PI / amax, dkbin = knyq / nbins;

    // if (predeconvolve)  mesh.sharpen2();
    double *p = results.get(), *w = weights.get();
    #pragma omp parallel for reduction(+:p[:nbins], w[:nbins])
    for (size_t i = 0; i < mesh.size_complex; ++i) {
        double k2, kz;
        mesh.getK2KzFromIndex(i, k2, kz);
        k2 = sqrt(k2);
        int binno = std::clamp(int(k2 / dkbin), 0, nbins - 1);
        p[binno] += std::norm(mesh.field_k[i]);
        w[binno] += 1.0;
    }

    for (int i = 0; i < nbins; ++i)
        results[i] *= mesh.invtotalvol / weights[i];

    return results;
}


void RealField3D::_setAssignmentWindows() {
    int p = 2;
    if (!_use_cic_interpolation) p = 3;

    iasgn_window_xy = std::make_unique<double[]>(ngrid_xy);
    iasgn_window_xy2 = std::make_unique<double[]>(ngrid_xy);
    iasgn_window_z = std::make_unique<double[]>(ngrid_kz);
    iasgn_window_z2 = std::make_unique<double[]>(ngrid_kz);

    for (size_t ij = 0; ij < ngrid_xy; ++ij) {
        double kx, ky;
        getKperpFromIperp(ij, kx, ky);
        kx = fabs(kx);  ky = fabs(ky);
        iasgn_window_xy[ij] = getApodizedInverseInterpolationKernel(kx, dx[0], p)
                            * getApodizedInverseInterpolationKernel(ky, dx[1], p);

        iasgn_window_xy2[ij] = iasgn_window_xy[ij] * iasgn_window_xy[ij];
    }

    for (size_t k = 0; k < ngrid_kz; ++k) {
        double kz = k * k_fund[2];
        iasgn_window_z[k] = getApodizedInverseInterpolationKernel(kz, dx[2], p);
        iasgn_window_z2[k] = iasgn_window_z[k] * iasgn_window_z[k];
    }
}


RealField3D::RealField3D(bool cic)
    : p_x2k(nullptr), p_k2x(nullptr), _use_cic_interpolation(cic)
{
    _periodic_x = true;
    size_complex = 0;
    size_real = 0;

    for (int axis = 0; axis < 3; ++axis) {
        ngrid[axis] = 0;
        length[axis] = 0;
        dx[axis] = 0;
    }
}


void RealField3D::copy(const RealField3D &rhs)
{
    assert (p_x2k == nullptr);
    // p_x2k = nullptr; p_k2x = nullptr;
    _periodic_x = rhs._periodic_x;
    for (int axis = 0; axis < 3; ++axis) {
        ngrid[axis] = rhs.ngrid[axis];
        length[axis] = rhs.length[axis];
        xyz0[axis] = rhs.xyz0[axis];
    }
    _use_cic_interpolation = rhs._use_cic_interpolation;
}


void RealField3D::construct(bool inp) {
    assert (p_x2k == nullptr);

    _inplace = inp;
    size_real = 1;
    cellvol = 1;
    invtotalvol = 1;

    for (int axis = 0; axis < 3; ++axis) {
        k_fund[axis] = 2 * MY_PI / length[axis];
        dx[axis] = length[axis] / ngrid[axis];

        size_real *= ngrid[axis];
        cellvol *= dx[axis];
        invtotalvol *= length[axis];
    }
    invtotalvol = 1.0 / invtotalvol;
    invsqrtcellvol = 1.0 / sqrt(cellvol);
    celldiag = sqrt(dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2]);

    ngrid_kz = ngrid[2] / 2 + 1;
    ngrid_xy = ngrid[0] * ngrid[1];
    size_complex = ngrid_xy * ngrid_kz;

    field_k = std::make_unique_for_overwrite<std::complex<double>[]>(size_complex);

    if (_inplace) {
        field_x = reinterpret_cast<double*>(field_k.get());
        ngrid_z = ngrid[2] + 2 - (ngrid[2] % 2);
    }
    else {
        _field_x = std::make_unique_for_overwrite<double[]>(size_real);
        field_x = _field_x.get();
        ngrid_z = ngrid[2];
    }
    
    p_x2k = fftw_plan_dft_r2c_3d(
        ngrid[0], ngrid[1], ngrid[2],
        field_x, reinterpret_cast<fftw_complex*>(field_k.get()),
        FFTW_MEASURE);

    p_k2x = fftw_plan_dft_c2r_3d(
        ngrid[0], ngrid[1], ngrid[2],
        reinterpret_cast<fftw_complex*>(field_k.get()), field_x,
        FFTW_MEASURE);

    if (_use_cic_interpolation)
        useCicInterpolation();
    else 
        useTscInterpolation();

    _setAssignmentWindows();
}

void RealField3D::fftX2K() {
    fftw_execute(p_x2k);

    #pragma omp parallel for
    for (size_t ij = 0; ij < ngrid_xy; ++ij)
        for (size_t k = 0; k < ngrid_kz; ++k)
            field_k[k + ngrid_kz * ij] *= cellvol;
} 


void RealField3D::fftK2X() {
    fftw_execute(p_k2x);

    #pragma omp parallel for
    for (size_t ij = 0; ij < ngrid_xy; ++ij)
        cblas_dscal(ngrid[2], invtotalvol, field_x + ngrid_z * ij, 1);
}


void RealField3D::averageInterlaced(const RealField3D &shifted) {
    std::vector<std::complex<double>> phase_z(ngrid_kz);
    for (size_t k = 0; k < ngrid_kz; ++k)
        phase_z[k] = std::polar(0.5, 0.5 * k * k_fund[2] * dx[2]);

    #pragma omp parallel for
    for (size_t ij = 0; ij < ngrid_xy; ++ij) {
        double kx, ky;
        getKperpFromIperp(ij, kx, ky);
        const std::complex<double>
            phase_xy = std::polar(1.0, 0.5 * (kx * dx[0] + ky * dx[1])),
            *s = shifted.field_k.get() + ngrid_kz * ij;
        std::complex<double> *f = field_k.get() + ngrid_kz * ij;

        for (size_t k = 0; k < ngrid_kz; ++k)
            f[k] = 0.5 * f[k] + phase_xy * phase_z[k] * s[k];
    }
}


double RealField3D::dot(const RealField3D &other) {
    double result = 0;

    #pragma omp parallel for reduction(+:result)
    for (size_t ij = 0; ij < ngrid_xy; ++ij)
        result += cblas_ddot(
            ngrid[2], field_x + ngrid_z * ij, 1,
            other.field_x + ngrid_z * ij, 1);

    return result;
}


std::vector<size_t> RealField3D::findNeighboringPixels(
        size_t i, double radius
) const {
    // TODO: ask co-pilot to improve. Sphere around a point and find
    // every voxel touching
    int center[3], max_offset[3];
    size_t max_candidates = 1;
    std::vector<size_t> neighbors;
    const double search_radius = radius + celldiag * 1.05;

    getNFromIndex(i, center);
    for (int axis = 0; axis < 3; ++axis) {
        max_offset[axis] = static_cast<int>(ceil(search_radius / dx[axis] + 2.0)) - 1;
        max_candidates *= static_cast<size_t>(2 * max_offset[axis] + 1);
    }

    const double radius2 = search_radius * search_radius;

    neighbors.reserve(max_candidates);

    int x_offset_begin, x_offset_end;
    if (_periodic_x) {
        x_offset_begin = -max_offset[0];
        x_offset_end = max_offset[0] + 1;
    } else {
        x_offset_begin = std::max(0, center[0] - max_offset[0]) - center[0];
        x_offset_end = std::min(ngrid[0], center[0] + max_offset[0] + 1) - center[0];
    }

    int y_begin = std::max(0, center[1] - max_offset[1]);
    int y_end = std::min(ngrid[1], center[1] + max_offset[1] + 1);
    int z_begin = std::max(0, center[2] - max_offset[2]);
    int z_end = std::min(ngrid[2], center[2] + max_offset[2] + 1);

    for (int x_offset = x_offset_begin; x_offset < x_offset_end; ++x_offset) {
        double x2 = x_offset * dx[0];
        x2 *= x2;

        for (int y = y_begin; y < y_end; ++y) {
            double y2 = (y - center[1]) * dx[1];
            y2 *= y2;

            for (int z = z_begin; z < z_end; ++z) {
                double distance2 = (z - center[2]) * dx[2];
                distance2 *= distance2;
                distance2 += x2 + y2;

                if (distance2 > radius2)
                    continue;

                neighbors.push_back(getIndex(center[0] + x_offset, y, z));
            }
        }
    }

    return neighbors;
}



double RealField3D::interpolateLanczos(float coord[3]) const {
    /* LanczosK3 interpolation with a = 3
    f(x) = sum_{i = -a}^{a - 1} s_{n - i} L(d + i)
         = sum_{i = 1 - a}^{a} s_{n + i} L(d - i)
         = sum_{i = 0}^{2 * a - 1} s_{n + 1 - a + i} L(d + a - 1 - i)
    */
    #define A2_LANCZOS (2 * A_LANCZOS)
    int n[3];
    double r = 0, lanczos_kernel[3][A2_LANCZOS];

    for (int axis = 0; axis < 3; ++axis) {
        float d = coord[axis] / dx[axis];
        n[axis] = d;
        d -= n[axis];

        // Reverse the kernel
        // lanczos_kernel[axis][3 + i] = lanczos(d + i);
        double norm = 0.0;
        for (int i = -A_LANCZOS; i < A_LANCZOS; ++i) {
            int j = A_LANCZOS - 1 - i;
            lanczos_kernel[axis][j] = lanczos(d + i);
            norm += lanczos_kernel[axis][j];
        }

        for (int i = 0; i < A2_LANCZOS; ++i)
            lanczos_kernel[axis][i] /= norm;
    }

    #pragma omp parallel for reduction(+:r) num_threads(A_LANCZOS)
    for (int i = 0; i < A2_LANCZOS; ++i) {
        size_t idx0 = getIndex(
            n[0] - (A_LANCZOS - 1) + i,
            n[1] - (A_LANCZOS - 1),
            n[2] - (A_LANCZOS - 1));

        double temp[A2_LANCZOS];
        for (int j = 0; j < A2_LANCZOS; ++j)
            temp[j] = cblas_ddot(
                A2_LANCZOS, &lanczos_kernel[2][0], 1,
                field_x + idx0 + j * ngrid_z, 1);

        r += lanczos_kernel[0][i] * cblas_ddot(
            A2_LANCZOS, &lanczos_kernel[1][0], 1, temp, 1);
    }

    return r;
    #undef A2_LANCZOS
}


void RealField3D::reverseInterpolateCIC(float coord[3], double val) {
    int n[3];
    float w[3][2];

    for (int axis = 0; axis < 3; ++axis) {
        w[axis][1] = coord[axis] / dx[axis];
        n[axis] = w[axis][1];
        w[axis][1] -= n[axis];
        w[axis][0] = 1.0f - w[axis][1];
    }

    for (int ix = 0; ix < 2; ++ix) {
        for (int iy = 0; iy < 2; ++iy) {
            size_t idxXY = getIndex(n[0] + ix, n[1] + iy, n[2]);
            float wxy = w[0][ix] * w[1][iy];
            for (int iz = 0; iz < 2; ++iz)
                field_x[idxXY + iz] += val * (wxy * w[2][iz]);
        }
    }
}

double RealField3D::forwardInterpolateCIC(float coord[3]) const {
    int n[3];
    float w[3][2];
    double r = 0;

    for (int axis = 0; axis < 3; ++axis) {
        w[axis][1] = coord[axis] / dx[axis];
        n[axis] = w[axis][1];
        w[axis][1] -= n[axis];
        w[axis][0] = 1.0f - w[axis][1];
    }

    for (int ix = 0; ix < 2; ++ix) {
        for (int iy = 0; iy < 2; ++iy) {
            size_t idxXY = getIndex(n[0] + ix, n[1] + iy, n[2]);
            float wxy = w[0][ix] * w[1][iy];
            for (int iz = 0; iz < 2; ++iz)
                r += field_x[idxXY + iz] * (wxy * w[2][iz]);
        }
    }

    return r;
}




// TSC weight function helper
// Returns the weight for a given normalized distance t
// for the three TSC stencil points: -1, 0, +1
static inline void tscWeights(float t, float& wm, float& w0, float& wp) {
    // t is the fractional offset from the cell center (-0.5 <= t < 0.5)
    // TSC spans 3 cells: left (-1), center (0), right (+1)
    wm = 0.5f * (0.5f - t) * (0.5f - t);  // weight for n-1
    w0 = 0.75f - t * t; // weight for n
    wp = 0.5f * (0.5f + t) * (0.5f + t);  // weight for n+1
}

// Reverse TSC interpolation (particle -> mesh, i.e. mass/charge assignment)
// Deposits value `val` from particle at `coord` onto the 3D mesh
void RealField3D::reverseInterpolateTSC(float coord[3], double val) {
    int n[3];
    float d[3];

    // Compute cell index and fractional offset
    for (int axis = 0; axis < 3; ++axis) {
        d[axis] = coord[axis] / dx[axis];
        n[axis] = roundf(d[axis]);  // nearest cell index
        d[axis] -= n[axis];      // fractional offset in (-0.5, 0.5)
        // positive d is to the right of center
    }

    // Compute TSC weights for each axis (3 weights each: left, center, right)
    float wx[3], wy[3], wz[3];
    tscWeights(d[0], wx[0], wx[1], wx[2]);
    tscWeights(d[1], wy[0], wy[1], wy[2]);
    tscWeights(d[2], wz[0], wz[1], wz[2]);

    // Deposit onto 3x3x3 = 27 surrounding grid points
    // TSC stencil offsets: -1, 0, +1 relative to base cell
    for (int ix = 0; ix < 3; ++ix) {
        for (int iy = 0; iy < 3; ++iy) {
            // Fold x and y offset into a base index, then loop over z
            size_t idxXY = getIndex(n[0] + ix - 1, n[1] + iy - 1, n[2] - 1);
            float wxy = wx[ix] * wy[iy];
            for (int iz = 0; iz < 3; ++iz) {
                field_x[idxXY + iz] += val * wxy * wz[iz];
            }
        }
    }
}


double RealField3D::forwardInterpolateTSC(float coord[3]) const {
    int n[3];
    float d[3];

    // Compute cell index and fractional offset
    for (int axis = 0; axis < 3; ++axis) {
        d[axis] = coord[axis] / dx[axis];
        n[axis] = roundf(d[axis]);  // nearest cell index
        d[axis] -= n[axis];      // fractional offset in (-0.5, 0.5)
        // positive d is to the right of center
    }

    // Compute TSC weights for each axis
    float wx[3], wy[3], wz[3];
    tscWeights(d[0], wx[0], wx[1], wx[2]);
    tscWeights(d[1], wy[0], wy[1], wy[2]);
    tscWeights(d[2], wz[0], wz[1], wz[2]);

    // Accumulate from 3x3x3 = 27 surrounding grid points
    double result = 0.0;
    for (int ix = 0; ix < 3; ++ix) {
        for (int iy = 0; iy < 3; ++iy) {
            size_t idxXY = getIndex(n[0] + ix - 1, n[1] + iy - 1, n[2] - 1);
            float wxy = wx[ix] * wy[iy];
            for (int iz = 0; iz < 3; ++iz) {
                result += field_x[idxXY + iz] * wxy * wz[iz];
            }
        }
    }
    return result;
}


size_t RealField3D::getIndex(int nx, int ny, int nz) const {
    int n[] = {nx, ny, nz};
    // only x direction is Periodic
    if (_periodic_x) {
        if (n[0] >= ngrid[0])  n[0] -= ngrid[0];
        if (n[0] < 0)  n[0] += ngrid[0];
    }

    #ifdef ASSERT_MESH_IDX
    assert ((n[0] >= 0) && (n[0] < ngrid[0]));
    assert ((n[1] >= 0) && (n[1] < ngrid[1]));
    assert ((n[2] >= 0) && (n[2] < ngrid[2]));
    #endif

    return n[2] + ngrid_z * (n[1] + ngrid[1] * n[0]);
}

size_t RealField3D::getNgpIndex(float coord[3]) const {
    int n[3];

    n[0] = roundf(coord[0] / dx[0]);
    n[1] = roundf(coord[1] / dx[1]);
    n[2] = roundf(coord[2] / dx[2]);

    return getIndex(n[0], n[1], n[2]);
}

void RealField3D::getCicIndices(float coord[3], size_t idx[8]) const {
    int n[3];
    float d[3];

    for (int axis = 0; axis < 3; ++axis) {
        d[axis] = coord[axis] / dx[axis];
        n[axis] = d[axis];
        d[axis] -= n[axis];
    }

    idx[0] = getIndex(n[0], n[1], n[2]);
    idx[1] = idx[0] + 1;
    idx[2] = idx[0] + ngrid_z;
    idx[3] = idx[1] + 1;

    idx[4] = getIndex(n[0] + 1, n[1], n[2]);
    idx[5] = idx[4] + 1;
    idx[6] = idx[4] + ngrid_z;
    idx[7] = idx[6] + 1;
}

void RealField3D::getNFromIndex(size_t i, int n[3]) const {
    size_t nperp = i / ngrid_z;
    n[2] = i % ngrid_z;
    n[0] = nperp / ngrid[1];
    n[1] = nperp % ngrid[1];
}

void RealField3D::getKFromIndex(size_t i, double k[3]) const {
    int kn[3];

    size_t iperp = i / ngrid_kz;
    kn[2] = i % ngrid_kz;
    kn[0] = iperp / ngrid[1];
    kn[1] = iperp % ngrid[1];

    if (kn[0] > (ngrid[0] / 2))
        kn[0] -= ngrid[0];

    if (kn[1] > (ngrid[1] / 2))
        kn[1] -= ngrid[1];

    for (int axis = 0; axis < 3; ++axis)
        k[axis] = k_fund[axis] * kn[axis];
}

void RealField3D::getK2KzFromIndex(size_t i, double &k2, double &kz) const {
    double ks[3];
    getKFromIndex(i, ks);
    kz = ks[2];

    k2 = 0;
    for (int axis = 0; axis < 3; ++axis)
        k2 += ks[axis] * ks[axis];
}

double RealField3D::getKperpFromIperp(size_t iperp) const {
    int kn[2];
    double ks[2];
    kn[0] = iperp / ngrid[1];
    kn[1] = iperp % ngrid[1];

    if (kn[0] > (ngrid[0] / 2))
        kn[0] -= ngrid[0];

    ks[0] = kn[0] * k_fund[0];

    if (kn[1] > (ngrid[1] / 2))
        kn[1] -= ngrid[1];

    ks[1] = kn[1] * k_fund[1];

    return sqrt(ks[0] * ks[0] + ks[1] * ks[1]);
}


double RealField3D::getKperpFromIperp(size_t iperp, double &kx, double &ky)
const {
    int kn[2];
    kn[0] = iperp / ngrid[1];
    kn[1] = iperp % ngrid[1];

    if (kn[0] > (ngrid[0] / 2))
        kn[0] -= ngrid[0];

    kx = kn[0] * k_fund[0];

    if (kn[1] > (ngrid[1] / 2))
        kn[1] -= ngrid[1];

    ky = kn[1] * k_fund[1];

    return sqrt(kx * kx + ky * ky);
}


std::unique_ptr<double[]> RealField3D::getKperpArray() const {
    auto res = std::make_unique<double[]>(ngrid_xy);
    for (size_t ij = 0; ij < ngrid_xy; ++ij)
        res[ij] = getKperpFromIperp(ij);
    return res;
}


void RealField3D::getKperpKzFromIndex(size_t i, double &kperp, double &kz)
const {
    double ks[3];
    getKFromIndex(i, ks);
    kperp = sqrt(ks[0] * ks[0] + ks[1] * ks[1]);
    kz = ks[2];
}

#undef A_LANCZOS
