#ifndef REALFIELD_3D_H
#define REALFIELD_3D_H

#include <array>
#include <complex>
#include <memory>
#include <vector>

#include <fftw3.h>

#include "core/omp_manager.hpp"
#include "mathtools/my_random.hpp"
#include "mathtools/mathutils.hpp"
#include "mathtools/discrete_interpolation.hpp"

#ifdef _OPENMP
namespace myomp {
    inline void init_fftw() {
        fftw_init_threads();
        fftw_plan_with_nthreads(omp_get_max_threads());
    }

    inline void clean_fftw() { fftw_cleanup_threads(); }
}
#else
namespace myomp {
    inline void init_fftw() {};
    inline void clean_fftw() {};
}
#endif


/* 3D FFT 
    Input coordinates are assumed to shifted by the following relation:
        y += length[1] / 2
        z -= z0
*/
class RealField3D {
    fftw_plan p_x2k;
    fftw_plan p_k2x;

    bool _inplace, _periodic_x, _use_cic_interpolation;
    std::unique_ptr<double[]> _field_x;
    void _setAssignmentWindows();
public:
    constexpr static double H_NYQ_1 = 0.90, H_NYQ_2 = 1.00;
    static std::function<double(size_t, size_t)> getNormFunc(
            const RealField3D *mesh, const RealField3D *other=nullptr,
            bool predeconvolve=false
    );

    static std::unique_ptr<double[]> estimateIsotropicPower(
        const RealField3D &mesh, int nbins);

    size_t size_complex, size_real, ngrid_xy, ngrid_z, ngrid_kz;
    int ngrid[3];
    float dx[3], length[3], xyz0[3];
    double k_fund[3], cellvol, invtotalvol, invsqrtcellvol, celldiag;
    std::unique_ptr<std::complex<double>[]> field_k;
    std::unique_ptr<double[]>  iasgn_window_xy, iasgn_window_xy2,
                               iasgn_window_z, iasgn_window_z2;
    double *field_x;

    RealField3D(bool cic=true);
    RealField3D(const RealField3D &rhs) = delete;
    RealField3D(RealField3D &&rhs) = delete;
    ~RealField3D() { free(); };
    explicit operator bool() const { return p_x2k != nullptr; }

    /* Copy constructor. Need to call construct! */
    void copy(const RealField3D &rhs);
    void construct(bool inp=true);
    void disablePeriodicityX() { _periodic_x = false; };
    void useTscInterpolation() {
        _use_cic_interpolation = false;
        forwardInterpolate = [this](float coord[3]) { return this->forwardInterpolateTSC(coord); };
        reverseInterpolate = [this](float coord[3], double val) { this->reverseInterpolateTSC(coord, val); };
    }

    void useCicInterpolation() {
        _use_cic_interpolation = true;
        forwardInterpolate = [this](float coord[3]) { return this->forwardInterpolateCIC(coord); };
        reverseInterpolate = [this](float coord[3], double val) { this->reverseInterpolateCIC(coord, val); };
    }

    std::function<double(float[3])> forwardInterpolate;
    std::function<void(float[3], double)> reverseInterpolate;

    void free() {
        field_k.reset();  _field_x.reset();
        iasgn_window_xy.reset();  iasgn_window_z.reset();
        iasgn_window_xy2.reset();  iasgn_window_z2.reset();
        if (p_x2k != nullptr)
            fftw_destroy_plan(p_x2k);
        if (p_k2x != nullptr)
            fftw_destroy_plan(p_k2x);
        p_x2k = nullptr;  p_k2x = nullptr;
    }

    void zero_field_k() {
        #pragma omp parallel for
        for (size_t i = 0; i < size_complex; ++i)
            field_k[i] = 0;
        // std::fill_n(field_k.get(), size_complex, 0);
    }
    void zero_field_x() {
        if (_inplace)
            zero_field_k();
        else {
            #pragma omp parallel for
            for (size_t i = 0; i < size_real; ++i)
                field_x[i] = 0;
        }
    }

    void fillRndNormal(std::vector<MyRNG> &rngs_) {
        #pragma omp parallel for
        for (size_t ij = 0; ij < ngrid_xy; ++ij)
            rngs_[myomp::getThreadNum()].fillVectorNormal(
                field_x + ngrid_z * ij, ngrid[2]);
    }
    void fillRndOnes(std::vector<MyRNG> &rngs_) {
        #pragma omp parallel for
        for (size_t ij = 0; ij < ngrid_xy; ++ij)
            rngs_[myomp::getThreadNum()].fillVectorOnes(
                field_x + ngrid_z * ij, ngrid[2]);
    }

    void rawFftX2K() { fftw_execute(p_x2k); }
    void rawFftK2X() { fftw_execute(p_k2x); }
    void fftX2K();
    void fftK2X();
    void sharpen1() {
        #pragma omp parallel for
        for (size_t ij = 0; ij < ngrid_xy; ++ij)
            for (size_t k = 0; k < ngrid_kz; ++k)
                field_k[k + ngrid_kz * ij] *=
                    iasgn_window_xy[ij] * iasgn_window_z[k];
    }
    void sharpen2() {
        #pragma omp parallel for
        for (size_t ij = 0; ij < ngrid_xy; ++ij)
            for (size_t k = 0; k < ngrid_kz; ++k)
                field_k[k + ngrid_kz * ij] *=
                    iasgn_window_xy2[ij] * iasgn_window_z2[k];
    }

    template<class T1, class T2>
    void convolvePk(
            const DiscreteLogInterpolation2D<T1, T2> &Pk,
            bool predeconvolve=false
    ) {
        // S . x multiplication
        // Normalization including cellvol and N^3 yields inverse total volume
        fftw_execute(p_x2k);

        if (predeconvolve)  sharpen2();

        #pragma omp parallel for
        for (size_t ij = 0; ij < ngrid_xy; ++ij) {
            double kperp = getKperpFromIperp(ij);

            for (size_t k = 0; k < ngrid_kz; ++k) {
                field_k[k + ngrid_kz * ij] *=
                    invtotalvol * Pk.evaluate(kperp, k * k_fund[2]);
            }
        }
        fftw_execute(p_k2x);
    }

    /* field_k *= invtotalvol * coeff * khat^p * Pn(k), where Pn is
       interpolated in ln k. p[0] + p[1] + p[2] must be even, so that the
       multiplier is even in k and field_k stays Hermitian. The k = 0 mode is
       set to zero. */
    void multiplyPellK(
            const DiscreteCubicInterpolation1D *Pn,
            const std::array<int, 3> &p, double coeff,
            bool predeconvolve=false
    ) {
        const float ln2_half = 0.5 * log(2.0);
        const int half_p_sum = (p[0] + p[1] + p[2]) / 2;
        std::vector<double> kz_power(ngrid_kz);

        for (size_t k = 0; k < ngrid_kz; ++k)
            kz_power[k] = invtotalvol * coeff * fast_pow(k * k_fund[2], p[2]);

        if (predeconvolve)  sharpen2();

        field_k[0] = 0;
        #pragma omp parallel for
        for (size_t ij = 0; ij < ngrid_xy; ++ij) {
            double kx, ky;
            double kperp2 = getKperpFromIperp(ij, kx, ky);
            double kxy_pow = fast_pow(kx, p[0]) * fast_pow(ky, p[1]);
            kperp2 *= kperp2;

            for (size_t k = 0; k < ngrid_kz; ++k) {
                if ((k == 0) && (ij == 0))
                    continue;
                const double kz = k * k_fund[2],
                             kt = kz * kz + kperp2;
                double hat = kxy_pow * kz_power[k] / fast_pow(kt, half_p_sum);
                double lnk = ln2_half * fastlog2(kt);
                field_k[k + ngrid_kz * ij] *= hat * Pn->evaluate(lnk);
            }
        }
    }

    /* k-space helpers. other must have the same grid. */
    void copyFieldK(const RealField3D &other) {
        #pragma omp parallel for
        for (size_t ij = 0; ij < ngrid_xy; ++ij)
            std::copy_n(other.field_k.get() + ngrid_kz * ij, ngrid_kz,
                        field_k.get() + ngrid_kz * ij);
    }

    void addFieldK(const RealField3D &other) {
        #pragma omp parallel for
        for (size_t i = 0; i < size_complex; ++i)
            field_k[i] += other.field_k[i];
    }

    /* Interlacing: averages field_k with the same field deposited at
       r + dx / 2 (shifted), after undoing the shift in k-space. This cancels
       the aliased images with odd nx + ny + nz. */
    void averageInterlaced(const RealField3D &shifted);

    template<class T1, class T2>
    void convolveSqrtPk(
            const DiscreteLogInterpolation2D<T1, T2> &Pk,
            bool predeconvolve=false
    ) {
        double norm = cellvol * invsqrtcellvol * invtotalvol;
        fftw_execute(p_x2k);

        if (predeconvolve)  sharpen1();

        #pragma omp parallel for
        for (size_t ij = 0; ij < ngrid_xy; ++ij) {
            double kperp = getKperpFromIperp(ij);

            for (size_t k = 0; k < ngrid_kz; ++k)
                field_k[k + ngrid_kz * ij] *=
                    norm * Pk.evaluateSqrt(kperp, k * k_fund[2]);
        }
        fftw_execute(p_k2x);
    }
    double dot(const RealField3D &other);

    size_t getIndex(int nx, int ny, int nz) const;
    size_t getNgpIndex(float coord[3]) const;
    void getCicIndices(float coord[3], size_t idx[8]) const;
    inline size_t getCorrectIndexX(size_t j) {
        return j + (j / ngrid[2]) * (ngrid[2] - ngrid_z);
    }

    void getNFromIndex(size_t i, int n[3]) const;
    void getKFromIndex(size_t i, double k[3]) const;
    void getK2KzFromIndex(size_t i, double &k2, double &kz) const;
    double getKperpFromIperp(size_t iperp) const;
    double getKperpFromIperp(size_t iperp, double &kx, double &ky) const;
    void getKperpKzFromIndex(size_t i, double &kperp, double &kz) const;
    std::unique_ptr<double[]> getKperpArray() const;

    std::vector<size_t> findNeighboringPixels(size_t i, double radius) const;
    double interpolateLanczos(float coord[3]) const;

    void reverseInterpolateCIC(float coord[3], double val);
    double forwardInterpolateCIC(float coord[3]) const;

    void reverseInterpolateTSC(float coord[3], double val);
    double forwardInterpolateTSC(float coord[3]) const;

    void reverseInterpolateNGP(float coord[3], double val) {
        field_x[getNgpIndex(coord)] += val;
    }

    void reverseInterpolateNGP_safe(float coord[3], size_t idx, double val) {
        if (idx != getNgpIndex(coord))
            return;
        field_x[idx] += val;
    }
};

#endif
