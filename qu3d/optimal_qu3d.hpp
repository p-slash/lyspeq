#ifndef OPTIMAL_QU3D_H
#define OPTIMAL_QU3D_H

#include <vector>
#include <string>
#include <memory>

#include "mathtools/real_field_3d.hpp"

#include "io/config_file.hpp"
#include "qu3d/cosmic_quasar.hpp"
#include "qu3d/qu3d_file.hpp"
#include "qu3d/yamamoto_bianchi.hpp"

/**
 * Default configuration parameters for Qu3DEstimator.
 *
 * Parameters:
 *   NGRID_X, NGRID_Y, NGRID_Z: Number of mesh grid points in X, Y, Z axes.
 *   MatchCellSizeOfZToXY: If >0, pad Z axis to match cell size of X/Y.
 *   UseTscInterpolation: If >0, use TSC interpolation.
 *   DeconvolveCICWindow: If >0, deconvolve CIC or TSC kernels.
 *   TurnOnPpCovariance: Enable particle-particle covariance if >0.
 *   NumberOfMultipoles: Number of multipole moments to estimate.
 *   SubtractBDDerivatives: If >0, subtract block-diagonal derivatives from
 *      the mesh. If <=0, they are included.
 *      This is the cross-forest estimator when used with block-diagonal
 *      estimator (preconditioner only, no CG iterations). See MaxConjGradSteps.
 *      Ignored with UsePpDerivatives.
 *   MaxConjGradSteps: Maximum conjugate gradient steps.
 *      <= 0 uses the preconditioner only, without CG iterations, i.e.,
 *      Block-Diagonal estimator.
 *   MaxMonteCarlos: Maximum Monte Carlo iterations.
 *   MinimumRa, MaximumRa: RA range (degrees).
 *   MinimumDec, MaximumDec: DEC range (degrees).
 *   MinBoxLength: Minimum mesh box length.
 *   MinimumKperp, MinimumKlos: Minimum k values for estimation.
 *   ConvergenceTolerance: CG convergence threshold.
 *   AbsoluteTolerance: Use absolute tolerance if >0.
 *   LongScale: Exponential scale for long range correlations (Mpc/h).
 *   ScaleFactor: Radius scaling factor for including neighbors: Inclusion radius = LongScale * ScaleFactor.
 *   DownsampleFactor: Downsampling factor for spectra.
 *   TestGaussianField: If >0, use mock Gaussian field.
 *   MockGridResolutionFactor: Resolution factor for mock grid.
 *   EstimateTotalBias, EstimateTotalBiasDirectly: Enable bias estimation.
 *   EstimateNoiseBias: Enable noise bias estimation.
 *   EstimateFisherDirectly: Enable direct Fisher estimation.
 *   EstimateMaxEigenValues: Enable max eigenvalue estimation.
 *   TestSymmetry: Perform symmetry test.
 *   Seed: Random seed for reproducibility.
 *   PadeOrder: Order for Pade approximation.
 *   ShrinkFactorForSqrt: Shrink factor for sqrt operations.
 *      * 0 uses max diagonal of A.
 *      * -1 uses max eigenvalue of A.
 *      * -2 uses geometric mean of min/max eigenvalues of A.
 *      * -3 uses Frobenius norm of A.
 *      * >0 uses that value.
 *   TestHsqrt: Perform Hsqrt test.
 *   UniquePrefixTmp: Unique prefix for temporary files.
 *   NeighborsCache: Path to neighbors cache file.
 *   ReverseInterpolationThreadNum: Number of threads for reverse interpolation.
 *   PowerSpectrumBinningMethod: (int) 0: Tophat, 1: Triangular
 *   UsePpDerivatives: If >0, use particle-particle (PP) derivatives only: no
 *      mesh and no block-diagonal (within-sightline) terms. Sums pixel pairs
 *      between different sightlines closer than LongScale * ScaleFactor.
 *      MinimumKperp and MinimumKlos do not apply to these derivatives.
 *      Requires spherical distances and DeconvolveSpectrographWindow <= 0.
 *      Cannot be used with EstimateTotalBiasDirectly or EstimateFisherDirectly.
 *   UseYamamotoDerivatives: If >0, use Yamamoto derivatives on the mesh.
 *      Local line-of-sight (Yamamoto) multipoles on the mesh, computed with
        Cartesian moments (Bianchi et al. 2015). Spherical coordinates only.
 *   DeconvolveSpectrographWindow: If >0, deconvolve spectrograph window.
 *   DevolveWithRedshift: If >0, devolve with redshift
 *   InterlaceDerivatives: If >0, interlace the mesh in derivatives to reduce
 *      aliasing at high k. Costs one more deposit and FFT per derivative
 *      product, and memory for one more mesh without UseYamamotoDerivatives.
 */
const config_map qu3d_default_parameters ({
    {"NGRID_X", "1024"}, {"NGRID_Y", "256"}, {"NGRID_Z", "64"},
    {"MatchCellSizeOfZToXY", "-1"}, {"UseTscInterpolation", "1"},
    {"TurnOnPpCovariance", "-1"}, {"NumberOfMultipoles", "4"},
    {"SubtractBDDerivatives", "-1"},
    {"MaxConjGradSteps", "5"}, {"MaxMonteCarlos", "100"},
    {"MinimumRa", "0.0"}, {"MaximumRa", "360.0"},
    {"MinimumDec", "-90.0"}, {"MaximumDec", "90.0"}, {"MinBoxLength", "0"},
    {"MinimumKperp", "0"}, {"MinimumKlos", "0"},
    {"ConvergenceTolerance", "1e-6"}, {"AbsoluteTolerance", "-1"},
    {"LongScale", "50"}, {"ScaleFactor", "4"},
    {"DownsampleFactor", "3"}, {"TestGaussianField", "-1"},
    {"MockGridResolutionFactor", "1"}, {"EstimatePower", "-1"},
    {"EstimateTotalBias", "-1"}, {"EstimateTotalBiasDirectly", "-1"},
    {"EstimateNoiseBias", "-1"}, {"EstimateFisherDirectly", "-1"},
    {"EstimateFisherUsingCorrelatedTraces", "-1"},
    {"EstimateMaxEigenValues", "-1"}, {"TestSymmetry", "-1"}, {"Seed", "6722"},
    {"PadeOrder", "4"}, {"ShrinkFactorForSqrt", "0.0"},
    {"TestHsqrt", "-1"}, {"UniquePrefixTmp", ""}, {"NeighborsCache", ""},
    {"DeconvolveCICWindow", "1"}, {"MixtureFactorForAs", "1.0"},
    {"ReverseInterpolationThreadNum", "3"},
    {"PowerSpectrumBinningMethod", "1"}, {"EstimateKtoNPower", "2"},
    {"UsePpDerivatives", "-1"}, {"UseYamamotoDerivatives", "-1"},
    {"DeconvolveSpectrographWindow", "-1"}, {"DevolveWithRedshift", "1"},
    {"InterlaceDerivatives", "1"},
});


class Qu3DEstimator
{
    ConfigFile &config;

    bool pp_enabled, absolute_tolerance, predeconvolve_cic_window;
    int max_conj_grad_steps, max_monte_carlos, pade_order;
    double tolerance, mc_tol, radius, rscale_factor, effective_chi;
    double shrink_factor_for_sqrt, mixture_factor_for_as;
    size_t num_all_pixels;
    std::vector<std::function<void()>> operations;

    std::function<void()> updateYMatrixVectorFunction;

    std::vector<std::unique_ptr<CosmicQuasar>> quasars;
    std::unique_ptr<std::seed_seq> seed_generator;
    std::unique_ptr<ioh::Qu3dFile> result_file;

    std::vector<MyRNG> rngs;
    /* mesh_ya: Yamamoto moments, and scratch space for interlacing. */
    RealField3D mesh, mesh_rnd, mesh_fh, mesh_ya;
    std::unique_ptr<yama::YamamotoBianchiTerms> yamamoto;
    /* Within-sightline (BD) derivative table; empty when not used. */
    RadialDerivTable deriv_bd_table;

    std::unique_ptr<double[]>
        mc1, mc2, mesh_z1_values,
        raw_power, filt_power, raw_bias, filt_bias,
        fisher, covariance;

    void _initRngs(std::seed_seq *seq) {
        const int N = myomp::getMaxNumThreads();
        rngs.resize(N);
        std::vector<size_t> seeds(N);
        seq->generate(seeds.begin(), seeds.end());
        for (int i = 0; i < N; ++i)
            rngs[i].seed(seeds[i]);
    }
    // targetid_quasar_map quasars;
    // Reads the entire file
    void _readOneDeltaFile(const std::string &fname);
    void _readQSOFiles(const std::string &flist, const std::string &findir);
    void _openResultsFile();

    void _calculateBoxDimensions(float L[3], float xyz0[3]);
    void _setupMesh(double radius, double minboxlength);
    void _constructMap();
    void _findNeighbors();
    void _saveNeighbors();
    void _readNeighbors(const std::string &neighbors_file);
    void _createRmatFiles(const std::string &prefix);

    bool _syncMonteCarlo(int nmc, double *o1, double *o2,
                         int ndata, const std::string &ext);

    /* Block-diagonal preconditioner. This returns a function that should be
    used as follows (schematically)
        #pragma omp parallel for
        for (auto &qso : quasars)
            preconditioner(qso, qso->(input), qso->(output));
    */
   template<BDScale scale = BDScale::Total>
    std::function<
        void(std::unique_ptr<CosmicQuasar> &qso, const double *in, double *o)
    > getPreconditioner(double mp=0, double s=1);

    /* Preconditioner for the covariance in multiplyCovVector: the
       within-sightline block is total (L + S) when PP is on or when
       max_conj_grad_steps <= 0 (no CG: the block is the model), and
       long-scale only when the mesh is the whole signal model. */
    std::function<
        void(std::unique_ptr<CosmicQuasar> &qso, const double *in, double *o)
    > getBDPreconditioner();
public:
    int mock_grid_res_factor;
    bool max_eval_enabled, test_gaussian_field;

    /* This function reads following keys from config file:
    FileNameList: string
        File to spectra to list. Filenames are wrt FileInputDir.
    FileInputDir: string
        Directory where files reside.
    */
    Qu3DEstimator(ConfigFile &configg);

    // These functions are in optimal_qu3d_mc.cpp
    /* Multiply (m I + H) (*sc_eta) = (*out)
       input is const *in, output is *out, uses: *in_isig */
    double findMaxDiagonalAs();
    void conjugateGradientIpH(double m, double s=1.0);
    void multiplyCovSmallSqrt();
    void multiplyCovSmallSqrtPade();
    void replaceDeltasWithGaussianField();
    void addYamamotoGaussianMesh();
    void replaceDeltasWithHighResGaussianField();
    void estimateNoiseBiasMc();
    void estimateTotalBiasMc();
    void estimateTotalBiasDirect();
    void testCovSqrt();
    void estimateFisherFromRndDeriv();
    void multiplyFisherDerivs(double *o1, double *o2);
    void estimateFisherUsingCorrelatedTraces();
    void estimateFisherDirect();

    void multiplyAsVector(double m=0, double s=1.0);
    void multiplyNewtonSchulzY(int n, double s);
    void multiplyNewtonSchulzZ(int n, double s);
    double estimateMaxEvalAs(double m=0, bool return_geometric_mean=false);
    void multiplyCovSmallSqrtNewtonSchulz(int order);
    double estimateMaxEvalFnc(std::function<void()> &fnc, double subtract_diag=0);

    // These functions are in extra.cpp
    /* This is called only for small-scale direct multiplication. */
    double updateRng(double residual_norm2);
    void calculateNewDirection(double beta);
    void conjugateGradientSampler();
    void dumpSearchDirection();
    void testSymmetry();
    void estimateMaxEvals();
    void estimateMinMaxEvalsAs();
    void constructDerivTableBD();
    double estimateFrobeniusNormAs(double m=0);

    // These are in original source file
    void multMeshComp();
    void multMeshCompYamamoto();
    void multParticleComp(bool neighbors_only=false);
    // from mesh_rnd to *truth
    void multDerivMatrixVec(int i);
    /* Multiply each quasar's *in pointer and save to *out pointer.
       (I + N^-1/2 S N^-1/2) z = out */
    void multiplyCovVector(bool mesh_enabled=true);
    void multiplyDerivVectorsMesh(
        double *lout, const RealField3D *other=nullptr
    );
    void multiplyDerivVectors(
        double *o1, double *o2,
        double *lout=nullptr, const RealField3D *other=nullptr,
        bool full_deriv=false
    );
    /* Same as multiplyDerivVectorsMesh with the Legendre weight evaluated
       with each pixel's own line of sight: P_2ell(k^ . x^). */
    void multiplyDerivVectorsMeshYamamoto(double *lout);
    /* Subtracts within-sightline (BD) derivatives using deriv_bd_table. */
    void subtractDerivBD(double *mesh_estimate);

    /* Returns -1 for zero-curvature check */
    double updateY(double residual_norm2, bool check_curvature=false);
    /* Uses qso->y.get() as input to updateYMatrixVectorFunction. 
    Then swaps back to qso->seach.get(). Returns true to restart.
    */
    bool calculateExactResidual(double &true_residual_norm, double threshold=0.01);
    /* Solve (I + N^-1/2 S N^-1/2) z = m, until z converges,
    where y = N^-1/2 z and m = truth = N^-1/2 delta. Then get y if z2y=true.
    */
    void conjugateGradientDescent();
    void preconditionerSolution();
    void estimatePower();

    void filter();
    void write();

    /* Execute all enabled estimation operations in sequence. */
    void executeEnabledEstimations();
};

#endif
