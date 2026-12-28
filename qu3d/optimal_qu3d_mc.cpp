constexpr int M_MCS = 5;
#define CONTINUE_CONDITION(X) if ((X % M_MCS != 0) && (X != max_monte_carlos)) continue;

class MCHandle {
    int jj;  // index of current Monte Carlo within the local buffer
    std::string extbase;
    ioh::FitsFileSlim fits_file;
    std::unique_ptr<double[]> local_mcs;
    std::unique_ptr<double[]> buff;
    inline static ioh::unique_fitsfile_ptr fitsfile_ptr;
public:
    int nmc;  // number of Monte Carlos generated so far
    MCHandle(const std::string &ebase)
        : jj(0), nmc(1), extbase(ebase) 
    {
        int local_size = M_MCS * bins::NUMBER_OF_P_BANDS;
        local_mcs = std::make_unique<double[]>(local_size);
        if (mympi::this_pe == 0) {
            // Create the FITS file if it doesn't exist
            if (!fitsfile_ptr)
                fitsfile_ptr = ioh::create_unique_fitsfile_ptr(
                    "!" + process::FNAME_BASE + "-montecarlos.fits");
            fits_file.set(fitsfile_ptr.get());
            buff = std::make_unique<double[]>(local_size * mympi::total_pes);
        }
    }
    MCHandle& operator++() {
        ++nmc;
        jj = (nmc - 1) % M_MCS;
        return *this;
    }
    double *getLocalMcs() const {
        return local_mcs.get() + jj * bins::NUMBER_OF_P_BANDS;
    }
    void gather() {
        int jjp = jj + 1;  // number of Monte Carlos in the local buffer
        int local_size = jjp * bins::NUMBER_OF_P_BANDS;
        int this_nmc = jjp * mympi::total_pes;
        mympi::gatherSimple(local_mcs.get(), local_size, buff.get());
        if (mympi::this_pe != 0)   return;

        long naxes[2] = {bins::NUMBER_OF_P_BANDS, this_nmc};
        long total_size = static_cast<long>(local_size) * mympi::total_pes;
        std::string extname = extbase + std::to_string(nmc * mympi::total_pes);
        fits_file.createImage(2, naxes, extname.c_str());
        fits_file.writeKey("NUM_MCS", this_nmc);
        fits_file.writeImage(total_size, buff.get());
        fits_file.check();
        fits_file.flush();
    }
    static void close() {
        if (mympi::this_pe != 0)   return;
        fitsfile_ptr.reset();
    }
};

void Qu3DEstimator::multiplyAsVector(double m, double s) {
    /* m I + s^-1 [I . mix + (N^-1/2 G^1/2) (S_S) (G^1/2 N^-1/2)]
       (m + mix / s) I + s^-1 (N^-1/2 G^1/2) (S_S) (G^1/2 N^-1/2)
        input is const *in, output is *out
        uses: *in_isig
    */
    double dt = mytime::timer.getTime();

    #pragma omp parallel for
    for (auto &qso : quasars) {
        qso->setInIsigNoMarg();
        std::fill_n(qso->out, qso->N, 0);
    }

    // Add long wavelength mode to Cy
    // only in_isig is used until (B)
    // multMeshComp();

    if (pp_enabled)  multParticleComp();
    // (B)

    double mp = m + mixture_factor_for_as / s;
    #pragma omp parallel for
    for (auto &qso : quasars) {
        for (int i = 0; i < qso->N; ++i) {
            qso->out[i] *= qso->isig[i] * qso->growth[i] / s;
            qso->out[i] += mp * qso->in[i];
        }
    }

    dt = mytime::timer.getTime() - dt;
    ++timings["mIpH"].first;
    timings["mIpH"].second += dt;
}


double Qu3DEstimator::estimateMaxEvalAs(double m, bool return_geometric_mean) {
    double max_eval, min_eval;
    bool init_verbose = verbose;
    LOG::LOGGER.STD("Estimating maximum eigenvalue of As: ");
    verbose = false;

    std::vector<double*> init_ins;
    init_ins.reserve(quasars.size());
    for (const auto &qso : quasars) {
        init_ins.push_back(qso->in);
        qso->in = qso->sc_eta;
    }

    std::function<void()> fnc = [this, m]() { multiplyAsVector(m); };

    max_eval = estimateMaxEvalFnc(fnc);
    LOG::LOGGER.STD("Estimating minimum eigenvalue of As: ");
    min_eval = estimateMaxEvalFnc(fnc, max_eval);

    if (return_geometric_mean)
        max_eval = sqrt(max_eval * min_eval);

    verbose = init_verbose;

    for (size_t i = 0; i < quasars.size(); ++i) {
        auto &qso = quasars[i];
        qso->in = init_ins[i];
    }
    return max_eval;
}


double Qu3DEstimator::findMaxDiagonalAs() {
    double max_diag = 0, varlss_S = p3d_model->getVar1dS();

    #pragma omp parallel for reduction(max:max_diag)
    for (const auto &qso : quasars) {
        for (int i = 0; i < qso->N; ++i) {
            double isigG = qso->isig[i] * qso->growth[i];
            isigG *= isigG;
            max_diag = std::max(max_diag, 1.0 + varlss_S * isigG);
        }
    }

    LOG::LOGGER.STD("Maximum diagonal of As: %.5f\n", max_diag);
    return max_diag;
}


void Qu3DEstimator::conjugateGradientIpH(double m, double s) {
    double dt = mytime::timer.getTime();
    int niter = 1;

    double init_residual_norm = 0, old_residual_prec = 0,
           new_residual_norm = 0, truth_norm = 0;

    updateYMatrixVectorFunction = [this, m, s]() { multiplyAsVector(m, s); };

    // Remove mixture from m for preconditioner
    double mp = m - (1.0 - mixture_factor_for_as) / s;
    if (verbose)
        LOG::LOGGER.STD("  Entered conjugateGradientIpH.\n");
    
    auto preconditioner = getPreconditioner<BDScale::Small>(mp, s);

    /* Initial guess */
    #pragma omp parallel for schedule(dynamic, 4)
    for (auto &qso : quasars)
        preconditioner(qso, qso->truth, qso->in);

    multiplyAsVector(m, s);

    #pragma omp parallel for schedule(dynamic, 4) \
                             reduction(+:init_residual_norm, old_residual_prec, truth_norm)
    for (auto &qso : quasars) {
        for (int i = 0; i < qso->N; ++i)
            qso->residual[i] = qso->truth[i] - qso->out[i];

        // Only search is multiplied from here until endconjugateGradientIpH
        qso->in = qso->search.get();

        // set search = PreCon . residual
        preconditioner(qso, qso->residual.get(), qso->in);

        init_residual_norm += myQsoDot(qso, residual.get(), residual.get());
        old_residual_prec += myQsoDot(qso, residual.get(), in);
        truth_norm += myQsoDot(qso, truth, truth);
    }

    init_residual_norm = sqrt(init_residual_norm);
    truth_norm = std::max(sqrt(truth_norm), init_residual_norm);
    if (absolute_tolerance) truth_norm = 1;

    if (hasConverged(init_residual_norm, truth_norm, tolerance))
        goto endconjugateGradientIpH;

    for (; niter <= max_conj_grad_steps; ++niter) {
        new_residual_norm = updateY(old_residual_prec);

        bool end_iter = hasConverged(new_residual_norm, truth_norm, tolerance);

        if (end_iter)
            goto endconjugateGradientIpH;

        double new_residual_prec = 0;
        // Calculate PreCon . residual into out
        #pragma omp parallel for schedule(dynamic, 4) \
                                 reduction(+:new_residual_prec)
        for (auto &qso : quasars) {
            // set z (out) = PreCon . residual
            preconditioner(qso, qso->residual.get(), qso->out);
            new_residual_prec += myQsoDot(qso, residual.get(), out);
        }

        double beta = new_residual_prec / old_residual_prec;
        old_residual_prec = new_residual_prec;

        // New direction using preconditioned z = Precon . residual
        #pragma omp parallel for
        for (auto &qso : quasars) {
            #pragma omp simd
            for (int i = 0; i < qso->N; ++i)
                qso->search[i] = beta * qso->search[i] + qso->out[i];
        }
    }

endconjugateGradientIpH:
    if (verbose)
        LOG::LOGGER.STD(
            "  endconjugateGradientIpH finished in %d iterations.\n", niter);

    for (auto &qso : quasars)
        qso->in = qso->y.get();

    dt = mytime::timer.getTime() - dt;
    ++timings["cgdIpH"].first;
    timings["cgdIpH"].second += dt;
}

#include "qu3d/optimal_qu3d_pade.cpp"
#include "qu3d/optimal_qu3d_ns_sqrt.cpp"
#if 0
void Qu3DEstimator::multiplyCovSmallSqrt() {
    /* multiply with SquareRootMatrix:
        0.25 A_BD^1/2 + H A_BD^1/2 (0.25 + (I+H)^-1)
        input is *truth, output is *truth
        uses: *in, *in_isig, *sc_eta, *out
    */

    // (1) CG solve I + H from *truth to *in
    //     add 0.25 *truth to *in
    // (2) multiply *in and *truth with A_BD^1/2
    conjugateGradientIpH();

    #pragma omp parallel for schedule(dynamic, 4)
    for (auto &qso : quasars) {
        for (int i = 0; i < qso->N; ++i)
            qso->in[i] += 0.25 * qso->truth[i];

        // (2) multiply *in and *truth with A_BD^1/2
        //     *truth <= 0.25 A_BD^1/2 *truth
        //     *in <= A_BD^1/2 *in
        qso->multSqrtCov(p3d_model.get());
    }

    // (3) multiply *in with H save to *out
    multiplyIpHVector(0.0);

    // (3) add *out to *truth (which is 0.25 A_BD^1/2 *truth(init))
    #pragma omp parallel for
    for (auto &qso : quasars)
        for (int i = 0; i < qso->N; ++i)
            qso->truth[i] += qso->out[i];
}
#endif

void _measure_print_power(RealField3D &mesh) {
    /* Destructive operation! */
    mesh.fftX2K();
    auto power_uniform = RealField3D::estimateIsotropicPower(mesh, 100);
    LOG::LOGGER.STD("P       cellvol\n");
    for (size_t i = 0; i < 100; i++)
        LOG::LOGGER.STD("%12.8e %12.8e\n", power_uniform[i], mesh.cellvol);
}


void Qu3DEstimator::replaceDeltasWithGaussianField() {
    double t1 = mytime::timer.getTime(), t2 = 0;

    if (verbose)  LOG::LOGGER.STD("Replacing deltas with Gaussian. ");

    if (max_conj_grad_steps <= 0) {
        if (verbose) LOG::LOGGER.STD( "Using block randoms. ");

        #pragma omp parallel for schedule(dynamic, 4)
        for (auto &qso : quasars)
            qso->blockRandom<BDScale::Total>(
                rngs[myomp::getThreadNum()], p3d_model.get());
    }
    else {
        if (verbose)
            LOG::LOGGER.STD("Mixture factor of As is %.1e. ",
                            mixture_factor_for_as);

        #pragma omp parallel for
        for (auto &qso : quasars)
            rngs[myomp::getThreadNum()].fillVectorNormal(qso->truth, qso->N);

        // S_X
        if (pp_enabled)  multiplyCovSmallSqrtPade();

        // Add I
        if (pp_enabled && (mixture_factor_for_as != 1.0)) {
            #pragma omp parallel for
            for (auto &qso : quasars) {
                rngs[myomp::getThreadNum()].fillVectorNormal(qso->in, qso->N);
                cblas_daxpy(qso->N, 1.0 - mixture_factor_for_as, qso->in, 1,
                            qso->truth, 1);
            }
        }

        if (use_yamamoto)
            addYamamotoGaussianMesh();
        else {
            mesh.fillRndNormal(rngs);
            // _measure_print_power(mesh);
            mesh.convolveSqrtPk(p3d_model->interp2d_pL, predeconvolve_cic_window);
            #pragma omp parallel for
            for (auto &qso : quasars)
                qso->interpAddMesh2TruthIsig(mesh);
        }
    }

    t2 = mytime::timer.getTime() - t1;
    ++timings["GenGauss"].first;
    timings["GenGauss"].second += t2;

    if (verbose)  LOG::LOGGER.STD("It took %.2f m.\n", t2);
}


void Qu3DEstimator::addYamamotoGaussianMesh() {
    /* Long-range Gaussian field with the line of sight of each quasar:
         delta_i = sum_n sum_{|p| = 2n} c_p xhat_i^p IFFT[R_n khat^p W](x_i),
       where sqrt(P_L(k, mu)) = sum_n R_n(k) mu^2n (interp1d_sqrtpL_mu2n) and
       W is white noise. The covariance is int S(mu_i) S(mu_j) e^{ik.r}: exact
       along a sightline, positive semi-definite, and second-order different
       from (P(mu_i) + P(mu_j)) / 2 of multMeshCompYamamoto across sightlines.
       Adds isig * growth * delta to truth. mesh_ya keeps W in k-space. */
    const MultipoleInterpolation &Rn = p3d_model->interp1d_sqrtpL_mu2n;
    /* convolveSqrtPk normalization: cellvol * invsqrtcellvol * invtotalvol;
       multiplyPellK already includes invtotalvol. */
    const double norm = sqrt(mesh_ya.cellvol);

    mesh_ya.fillRndNormal(rngs);
    mesh_ya.rawFftX2K();
    if (predeconvolve_cic_window)  mesh_ya.sharpen1();

    for (int n = 0; n < Rn.getNell(); ++n) {
        const yama::Terms &terms = p3d_model->yamamoto_terms.getTerms(n);

        for (size_t t = 0; t < terms.powers.size(); ++t) {
            const std::array<int, 3> &p = terms.powers[t];
            mesh.copyFieldK(mesh_ya);
            mesh.multiplyPellK(Rn[n], p, norm * terms.multinomialCoeffs[t]);
            mesh.rawFftK2X();

            #pragma omp parallel for
            for (auto &qso : quasars)
                qso->interpAddMesh2TruthIsig(
                    mesh, yama::getHatWeight(qso->vec.r, p));
        }
    }
}


void Qu3DEstimator::replaceDeltasWithHighResGaussianField() {
    LOG::LOGGER.STD("Replacing deltas with high-res. Gaussian. ");

    double t1 = mytime::timer.getTime();
    mesh_rnd.copy(mesh);
    mesh.free();
    for (int axis = 0; axis < 3; ++axis)
        mesh_rnd.ngrid[axis] *= mock_grid_res_factor;
    mesh_rnd.construct(INPLACE_FFT);
    mesh_rnd.fillRndNormal(rngs);
    mesh_rnd.convolveSqrtPk(p3d_model->interp2d_pT, predeconvolve_cic_window);
    double varlss = p3d_model->getVar1dT();

    std::vector<ioh::unique_fitsfile_ptr> file_writers;
    int nthreads = std::min(8, myomp::getMaxNumThreads());
    file_writers.reserve(nthreads);
    for (int i = 0; i < nthreads; ++i) {
        std::string out_fname =
            "!" + process::FNAME_BASE + "-deltas-v"
            + std::to_string(mympi::this_pe) + "-" + std::to_string(i)
            + ".fits";
        file_writers.push_back(ioh::create_unique_fitsfile_ptr(out_fname));
    }

    #pragma omp parallel for schedule(static, 8) num_threads(nthreads)
    for (auto &qso : quasars) {
        for (int i = 0; i < qso->N; ++i) {
            if (qso->isig[i] != 0) {
                qso->truth[i] =  qso->growth[i] * mesh_rnd.forwardInterpolate(
                    qso->r.get() + 3 * i
                    ) + rngs[myomp::getThreadNum()].normal() / qso->isig[i];
            }
            else
                qso->truth[i] = 0;

            // transform isig to ivar for project and write
            qso->isig[i] *= qso->isig[i];
        }

        // If project
        if (CONT_MARG_ENABLED)
            qso->project(varlss, specifics::CONT_LOGLAM_MARG_ORDER);

        // Save to deltas
        qso->write(file_writers[myomp::getThreadNum()].get());
    }

    LOG::LOGGER.STD("It took %.2f m.\n", mytime::timer.getTime() - t1);
}


bool Qu3DEstimator::_syncMonteCarlo(
        int nmc, double *o1, double *o2, int ndata, const std::string &ext
) {
    bool converged = false;
    std::fill_n(o1, ndata, 0);
    std::fill_n(o2, ndata, 0);
    mympi::reduceToOther(mc1.get(), o1, ndata);
    mympi::reduceToOther(mc2.get(), o2, ndata);

    if (mympi::this_pe == 0) {
        nmc *= mympi::total_pes;
        cblas_dscal(ndata, 1.0 / nmc, o1, 1);
        cblas_dscal(ndata, 1.0 / nmc, o2, 1);
        result_file->write(o1, ndata, ext + "-" + std::to_string(nmc), nmc);
        result_file->write(o2, ndata, ext + "2-" + std::to_string(nmc), nmc);
        result_file->flush();

        double max_std = 0, mean_std = 0, std_k;
        for (int i = 0; i < ndata; ++i) {
            std_k = sqrt(
                (1 - o1[i] * o1[i] / o2[i]) / (nmc - 1)
            );
            max_std = std::max(std_k, max_std);
            mean_std += std_k / ndata;
        }

        LOG::LOGGER.STD(
            "  %d: Estimated relative mean/max std is %.2e/%.2e. "
            "MC converges when < %.2e\n", nmc, mean_std, max_std, mc_tol);

        converged = max_std < mc_tol;
    }

    mympi::bcast(&converged);
    return converged;
}


void Qu3DEstimator::estimateTotalBiasDirect() {
    verbose = false;
    mc1 = std::make_unique<double[]>(bins::NUMBER_OF_P_BANDS);
    mc2 = std::make_unique<double[]>(bins::NUMBER_OF_P_BANDS);
    int nmc = 1;
    bool converged = false;

    if (!mesh_rnd) {mesh_rnd.copy(mesh); mesh_rnd.construct(INPLACE_FFT);}

    // Direct estimation first.
    LOG::LOGGER.STD("Estimating total bias directly.\n");
    Progress prog_tracker(max_monte_carlos, 10);
    for (; nmc <= max_monte_carlos; ++nmc) {
        /* Generate z = +-1 per forest. No antithetic pairs: the estimate
           is even in z, so -z would repeat the same sample. */
        #pragma omp parallel for
        for (auto &qso : quasars)
            rngs[myomp::getThreadNum()].fillVectorOnes(qso->in, qso->N);

        /* (Right hand side) Save this on mesh_rnd */
        _reverseInterpolate(
            mesh_rnd, quasars,
            [](const CosmicQuasar *qso) {
                double *vec = CosmicQuasar::getCovInOmp();
                for (int i = 0; i < qso->N; ++i)
                    vec[i] = qso->in[i] * qso->growth[i];
                return vec;
            }
        );
        mesh_rnd.rawFftX2K();
        // No need to sharpen for forward and reverse interpolation windows
        // here. They are applied in multiplyDerivVectors.

        /* (Left hand side) CGD requires *truth to be mult'd by N^-1/2
           Swapping ptrs could be buggy:
                qso->multIsigInVector();
                std::swap(qso->in, qso->truth);
        */
        #pragma omp parallel for
        for (auto &qso : quasars)
            mxhelp::vector_multiply(qso->N, qso->in, qso->isig, qso->truth);

        /* calculate C^-1 . z into *in */
        conjugateGradientDescent();

        multiplyDerivVectors(mc1.get(), mc2.get(), nullptr, &mesh_rnd);
        ++prog_tracker;

        if ((nmc % M_MCS != 0) && (nmc != max_monte_carlos))
            continue;

        converged = _syncMonteCarlo(
            nmc, raw_bias.get(), filt_bias.get(), bins::NUMBER_OF_P_BANDS,
            "FTOTALBIAS-D");

        if (converged)
            break;
    }
}

void Qu3DEstimator::estimateTotalBiasMc() {
    /* Saves every Monte Carlo simulation. The results need to be
       post-processed to get the Fisher matrix. */
    mc1 = std::make_unique<double[]>(bins::NUMBER_OF_P_BANDS);
    mc2 = std::make_unique<double[]>(bins::NUMBER_OF_P_BANDS);
    bool converged = false;

    // Monte Carlo estimation.
    LOG::LOGGER.STD("Estimating total bias with Monte Carlos.\n");
    MCHandle mch("TOTBIAS_MCS-");

    Progress prog_tracker(max_monte_carlos, 10);
    for (; mch.nmc <= max_monte_carlos; ++mch) {
        verbose = mch.nmc == 1;
        /* generate random Gaussian vector into truth. No antithetic
           pairs: y^T Q y is even in truth, so -truth repeats the sample. */
        replaceDeltasWithGaussianField();

        verbose = false;
        /* calculate Cinv . n into y */
        conjugateGradientDescent();

        /* Evolve with Z, save C^-1 . v (in) into mesh  & FFT */
        multiplyDerivVectors(mc1.get(), mc2.get(), mch.getLocalMcs());

        ++prog_tracker;
        CONTINUE_CONDITION(mch.nmc)
        mch.gather();
        converged = _syncMonteCarlo(
            mch.nmc, raw_bias.get(), filt_bias.get(), bins::NUMBER_OF_P_BANDS,
            "FTOTALBIAS-MC");

        if (converged)
            break;
    }
}


void Qu3DEstimator::testCovSqrt() {
    double yTy = 0, xTHx = 0, xTx = 0;
    int status = 0;

    verbose = true;

    std::string out_fname = "!" + process::FNAME_BASE + "-testhqsrt-"
                            + std::to_string(mympi::this_pe) + ".fits";
    auto fitsfile_ptr = ioh::create_unique_fitsfile_ptr(out_fname);
    fitsfile *fits_file = fitsfile_ptr.get();

    /* define the name, datatype, and physical units for columns */
    int ncolumns = 3;
    #pragma GCC diagnostic push
    #pragma GCC diagnostic ignored "-Wwrite-strings"
    char *column_names[] = {"xTHx", "yTy", "xTx"};
    char *column_types[] = {"1D", "1D", "1D"};
    #pragma GCC diagnostic pop

    fits_create_tbl(
        fits_file, BINARY_TBL, max_monte_carlos, ncolumns, column_names,
        column_types, nullptr, "HSQRT", &status);
    ioh::checkFitsStatus(status);

    auto xTx_arr = std::make_unique<double[]>(max_monte_carlos);
    auto yTy_arr = std::make_unique<double[]>(max_monte_carlos);
    auto xTHx_arr = std::make_unique<double[]>(max_monte_carlos);

    Progress prog_tracker(max_monte_carlos, 5);
    for (int i = 1; i <= max_monte_carlos; ++i) {
        yTy = 0;  xTHx = 0;  xTx = 0;

        #pragma omp parallel for reduction(+:xTx)
        for (auto &qso : quasars) {
            rngs[myomp::getThreadNum()].fillVectorNormal(qso->truth, qso->N);
            std::copy_n(qso->truth, qso->N, qso->in);
            xTx += myQsoDot(qso, in, in);
        }

        multiplyAsVector();

        #pragma omp parallel for reduction(+:xTHx)
        for (auto &qso : quasars)
            xTHx += myQsoDot(qso, in, out);

        multiplyCovSmallSqrtPade();
        // multiplyCovSmallSqrtNewtonSchulz(pade_order);
        #pragma omp parallel for reduction(+:yTy)
        for (auto &qso : quasars)
            yTy += myQsoDot(qso, truth, truth);

        xTx_arr[i - 1] = xTx;  xTHx_arr[i - 1] = xTHx;  yTy_arr[i - 1] = yTy;
        ++prog_tracker;

        verbose = false;
        if ((i % M_MCS != 0) && (i != max_monte_carlos))
            continue;

        int nelems = (i - 1) % M_MCS + 1, irow = i - nelems;
        fits_write_col(fits_file, TDOUBLE, 1, irow + 1, 1, nelems,
                       xTHx_arr.get() + irow, &status);
        fits_write_col(fits_file, TDOUBLE, 2, irow + 1, 1, nelems,
                       yTy_arr.get() + irow, &status);
        fits_write_col(fits_file, TDOUBLE, 3, irow + 1, 1, nelems,
                       xTx_arr.get() + irow, &status);
        fits_flush_buffer(fits_file, 0, &status);
        ioh::checkFitsStatus(status);
    }

    logTimings();
}


void Qu3DEstimator::estimateNoiseBiasMc() {
    LOG::LOGGER.STD("Estimating noise bias.\n");
    verbose = false;
    mc1 = std::make_unique<double[]>(bins::NUMBER_OF_P_BANDS);
    mc2 = std::make_unique<double[]>(bins::NUMBER_OF_P_BANDS);

    Progress prog_tracker(max_monte_carlos, 10);
    int nmc = 1;
    bool converged = false;
    for (; nmc <= max_monte_carlos; ++nmc) {
        /* generate random Gaussian vector into truth. No antithetic
           pairs: y^T Q y is even in truth, so -truth repeats the sample. */
        #pragma omp parallel for
        for (auto &qso : quasars)
            rngs[myomp::getThreadNum()].fillVectorNormal(qso->truth, qso->N);

        /* calculate Cinv . n into y */
        conjugateGradientDescent();
        /* Evolve with Z, save C^-1 . v (in) into mesh  & FFT */
        multiplyDerivVectors(mc1.get(), mc2.get());

        ++prog_tracker;
        CONTINUE_CONDITION(nmc)

        converged = _syncMonteCarlo(
            nmc, raw_bias.get(), filt_bias.get(), bins::NUMBER_OF_P_BANDS, "FBIAS");

        if (converged)
            break;
    }
}


void Qu3DEstimator::estimateFisherFromRndDeriv() {
    /* Tr[C^-1 . Qk . C^-1 Qk'] = <qk^T . C^-1 . Qk' . C^-1 . qk>

    1. Generate qk on the grid.
        - Generate uniform white noise on x. FFT.
        - Cut out k modes. iFFT.
    2. Interpolate . isig to each qso->truth
    3. Solve C^-1 . qk into qso->in
    4. Reverse interpolate to mesh.
    5. Multiply with Qk' on mesh.
    */
    throw std::runtime_error("estimateFisherFromRndDeriv is not deprecated and may be buggy. Use with caution.");
    LOG::LOGGER.STD("Estimating Fisher with random C,k.\n");
    verbose = false;
    mc1 = std::make_unique<double[]>(bins::FISHER_SIZE);
    mc2 = std::make_unique<double[]>(bins::FISHER_SIZE);
    timings["mDerivMatVec"] = std::make_pair(0, 0.0);

    /* Create another mesh to store random numbers. This way, randoms are
       generated once, and FFTd once. This grid can perform in-place FFTs,
       since it is only needed in Fourier space, which is equivalent between
       in-place and out-of-place transforms. */
    LOG::LOGGER.STD("  Constructing another mesh for randoms.\n");
    mesh_rnd.copy(mesh);
    mesh_rnd.construct(INPLACE_FFT);

    // max_monte_carlos = 5;
    double _old_tolerace = tolerance;
    tolerance = 0.1;
    LOG::LOGGER.STD("  Using tolerance %lf.\n", tolerance);
    // max_conj_grad_steps = 1;
    // LOG::LOGGER.STD("  Using MaxConjGradSteps %d.\n", max_conj_grad_steps);
    Progress prog_tracker(max_monte_carlos, 5);
    int nmc = 1;
    bool converged = false;
    for (; nmc <= max_monte_carlos; ++nmc) {
        mesh_rnd.fillRndOnes(rngs);
        mesh_rnd.fftX2K();
        LOG::LOGGER.STD("  Generated random numbers & FFT.\n");

        for (int i = 0; i < bins::NUMBER_OF_P_BANDS; ++i) {
            multDerivMatrixVec(i);

            /* calculate C^-1 . qk into in */
            conjugateGradientDescent();
            /* Evolve with Z, save C^-1 . v (in) into mesh  & FFT */
            multiplyDerivVectors(mc1.get() + i * bins::NUMBER_OF_P_BANDS,
                                 mc2.get() + i * bins::NUMBER_OF_P_BANDS);
        }

        ++prog_tracker;

        // if ((nmc % 5 != 0) && (nmc != max_monte_carlos))
        //     continue;

        converged = _syncMonteCarlo(
            nmc, fisher.get(), covariance.get(), bins::FISHER_SIZE, "2FISHER");

        if (converged)
            break;
    }

    cblas_dscal(bins::FISHER_SIZE, 0.5, fisher.get(), 1);
    logTimings();
    tolerance = _old_tolerace;
}


void Qu3DEstimator::estimateFisherUsingCorrelatedTraces() {
    /* Draw x from the block-diagonal covariance M: x = M^1/2 . z, where z is
       standard normal.
       b1 = x^T . C^-1 . Qk . C^-1 . x, define Ek = C^-1 . Qk . C^-1
       b2 = x^T . W^T . Qk' . W . x
       where W = M^-1 (or its continuum marginalized version, see below).
       <b1_k b2_k'> - <b1_k> <b2_k'> = 2 Tr[Ek . M . W^T . Qk' . W . M]
                                     = 2 Tr[Ek . Qk']
       Use same x for b1 and b2.

       F_kk' = 1/2 Tr[ C^-1 . Qk . C^-1 . Qk'] = 1/2 Tr[Ek . Qk']
             = 1/4 (<b1_k b2_k'> - <b1_k> <b2_k'>)

       The result does not depend on M, but the noise does. White x (M = I)
       makes b2 noisy at k' where C is large or marginalized. b1 and b2 are
       most correlated when M is close to C.

       Continuum marginalization: C^-1 . R = C^-1 for the saved projection
       matrix R (R_D). b2 = x^T . W^T . Qk' . W . x needs
       C^-1 . M . W^T = C^-1, which holds for W = M^-1 and W = R . M^-1.
       We use the latter, because it also removes the noise due to the
       continuum templates from b2. The order matters: R . M^-1 . R of
       preconditionerSolution does not satisfy this condition, so it cannot
       be used for b2.

       For correct Response matrix b2 should be computed using the full
       derivative matrix in Qk'.
       z must be standard Gaussian. Otherwise, the covariance has a fourth
       moment correction, e.g. for z = +-1 it is
       -2 Sum_i (M^1/2 Ek M^1/2)_ii (M^1/2 W^T Qk' W M^1/2)_ii.
    */
    verbose = false;
    mc1 = std::make_unique<double[]>(bins::NUMBER_OF_P_BANDS);
    mc2 = std::make_unique<double[]>(bins::NUMBER_OF_P_BANDS);

    // C = M without CG and marginalization. Then, b1 = b2.
    const bool same_traces = (max_conj_grad_steps <= 0) && !CONT_MARG_ENABLED;

    LOG::LOGGER.STD("Estimating x^T.C^-1.Qk.C^-1.x and x^T.W^T.Qk'.W.x "
                    "with block-diagonal randoms.\n");
    // zEz: b1, zQz: b2
    MCHandle mch_zEz("zEz_MCS-"), mch_zQz("zQz_MCS-");

    Progress prog_tracker(max_monte_carlos, 10);
    for (; mch_zEz.nmc <= max_monte_carlos; ++mch_zEz, ++mch_zQz) {
        /* truth = N^-1/2 . x, which is what CGD takes in.
        No antithetic pairs: the estimate is even in x, so -x would repeat
        the same sample.
        schedule(static, 8) is required, because R_D files are read in the
        order they are written. */
        #pragma omp parallel for schedule(static, 8)
        for (auto &qso : quasars) {
            qso->blockRandom<BDScale::Total>(
                rngs[myomp::getThreadNum()], p3d_model.get());

            if (same_traces)  continue;
            qso->multInvCov<BDScale::Total>(
                p3d_model.get(), qso->truth, qso->in);
            if (CONT_MARG_ENABLED) {
                qso->multInputWithMarg(qso->in);  // output is in_isig
                std::copy_n(qso->in_isig, qso->N, qso->in);
            }
            qso->multIsigInVector();
        }

        /* b2 comes first, because CGD modifies truth with marginalization. */
        if (!same_traces)
            multiplyDerivVectors(mc1.get(), mc2.get(), mch_zQz.getLocalMcs());

        /* calculate C^-1 . x into *in */
        conjugateGradientDescent();
        multiplyDerivVectors(mc1.get(), mc2.get(), mch_zEz.getLocalMcs());

        if (same_traces)
            std::copy_n(mch_zEz.getLocalMcs(), bins::NUMBER_OF_P_BANDS,
                        mch_zQz.getLocalMcs());

        ++prog_tracker;
        CONTINUE_CONDITION(mch_zEz.nmc)
        mch_zEz.gather();
        mch_zQz.gather();
    }
}

void Qu3DEstimator::estimateFisherDirect() {
    /* Tr[C^-1 . Qk . C^-1 . Qk'] = <z^T . C^-1 . Qk . C^-1 . Qk' . z>

    1. Generate z = +-1 per forest to *truth.
    2. Reverse interpolate init random (*truth) to mesh_rnd & FFT.
    3. Solve C^-1 . z to *in. Reverse interpolate to mesh_fh & FFT.
    4. Multiply init random (mesh_rnd) deriv mat. to *truth (through mesh).
    5. Solve C^-1 . Qk' . z.
    6. Multiply mesh_fh and mesh.

    KNOWN ISSUE (UsePairPairDerivatives > 0 or UseYamamotoDerivatives > 0):
    Step 6 must be the bilinear form (C^-1 Qk' z)^T Qk (C^-1 z). The mesh
    path does this through `other` (mesh_fh holds FFT[C^-1 z]). The
    PP part (CosmicQuasar::multPpDerivative) ignores `other` and
    uses qso->in on both sides, i.e. (C^-1 Qk' z)^T Qk (C^-1 Qk' z), whose
    expectation is Tr[Qk'^T C^-1 Qk C^-1 Qk'], not Tr[C^-1 Qk C^-1 Qk'].
    The Yamamoto mesh path throws for other != nullptr.
    With the short/long split, the right slot (multDerivMatrixVec) also
    still applies the full band kernel on the mesh; that is fine as the
    "true" derivative up to mesh resolution, but differs from the
    estimator's short + long kernel at high k.

    Plan:
    1. Before the loop over k, save C^-1 z per quasar into a spare buffer
       (e.g. qso->sc_eta is free after step 3, or add qso->aux).
    2. Add CosmicQuasar::multPpDerivative(p3d_model, const double *u_other,
       double *outbins), where pair (i in this, j in q) contributes
       0.5 * (in[i] * q->u_other[j] + u_other[i] * q->in[j]) * T(r, mu),
       so the result is the symmetrized bilinear form.
    3. Yamamoto: deposit C^-1 z with the moment weights once per moment
       and FFT (28 moments for 4 multipoles; cache them across k only if
       memory allows), then use Re[F_other(k)^* G_alpha(k)] in place of
       Re[y(k)^* G_alpha(k)], symmetrized the same way.
    4. In multiplyDerivVectors, pass the buffer from 1 to both when
       other != nullptr.
    5. Test: with C^-1 replaced by the identity and Qk' = Qk built from the
       same kernel, the result must match 2 x the covariance from
       estimateTotalBiasMc with unit-variance block randoms.
    */
    LOG::LOGGER.STD("Estimating Fisher directly.\n");
    verbose = false;
    mc1 = std::make_unique<double[]>(bins::FISHER_SIZE);
    mc2 = std::make_unique<double[]>(bins::FISHER_SIZE);
    timings["mDerivMatVec"] = std::make_pair(0, 0.0);

    LOG::LOGGER.STD("  Constructing two other meshes for randoms.\n");
    if (!mesh_rnd) { mesh_rnd.copy(mesh); mesh_rnd.construct(INPLACE_FFT); }
    if (!mesh_fh) { mesh_fh.copy(mesh); mesh_fh.construct(INPLACE_FFT); }
    // Cache windows on mesh_rnd for direct Fisher estimation.
    // This would not work predeconvolve is false
    for (size_t jz = 0; jz < mesh_rnd.ngrid_kz; ++jz)
        mesh_rnd.iasgn_window_z2[jz] *=
            mesh_rnd.invtotalvol
            * p3d_model->getSpectroWindow2(jz * mesh.k_fund[2]);

    LOG::LOGGER.STD("  Using preconditioner as solution.\n");

    Progress prog_tracker(max_monte_carlos * bins::NUMBER_OF_P_BANDS, 5);
    int nmc = 1;
    bool converged = false;
    for (; nmc <= max_monte_carlos; ++nmc) {
        /* Generate z = +-1 per forest. No antithetic pairs: the estimate
           is even in z, so -z would repeat the same sample. */
        #pragma omp parallel for
        for (auto &qso : quasars)
            rngs[myomp::getThreadNum()].fillVectorOnes(qso->in, qso->N);

        /* (Right hand side) Save this on mesh_rnd */
        _reverseInterpolate(
            mesh_rnd, quasars,
            [](const CosmicQuasar *qso) {
                double *vec = CosmicQuasar::getCovInOmp();
                for (int i = 0; i < qso->N; ++i)
                    vec[i] = qso->in[i] * qso->growth[i];
                return vec;
            }
        );
        mesh_rnd.rawFftX2K();
        // Handle forward and reverse interpolation windows here
        // Note mesh_rnd.iasgn_window_z2 is update in the beginning of this
        // function with correct normalization.
        mesh_rnd.sharpen2();
        if (bins::SUBTRACT_BD_DERIVATIVES) {
            // Save in * growth into residual for later access in multDerivMatrixVec
            #pragma omp parallel for
            for (auto &qso : quasars)
                mxhelp::vector_multiply(qso->N, qso->in, qso->growth.get(), qso->residual.get());
        }

        /* (Left hand side ) CGD requires *truth to be multiplied by N^-1/2 */
        #pragma omp parallel for
        for (auto &qso : quasars)
            mxhelp::vector_multiply(qso->N, qso->in, qso->isig, qso->truth);

        /* calculate C^-1 . z into *in */
        preconditionerSolution();

        _reverseInterpolate(
            mesh_fh, quasars,
            [](const CosmicQuasar *qso) {
                double *vec = CosmicQuasar::getCovInOmp();
                for (int i = 0; i < qso->N; ++i)
                    vec[i] = qso->in[i] * qso->growth[i];
                return vec;
            }
        );
        mesh_fh.rawFftX2K();

        for (int i = 0; i < bins::NUMBER_OF_P_BANDS; ++i) {
            multDerivMatrixVec(i);

            /* calculate C^-1 . qk into in */
            preconditionerSolution();
            multiplyDerivVectors(mc1.get() + i * bins::NUMBER_OF_P_BANDS,
                                 mc2.get() + i * bins::NUMBER_OF_P_BANDS,
                                 nullptr, &mesh_fh);
            ++prog_tracker;
        }

        // if ((nmc % 5 != 0) && (nmc != max_monte_carlos))
        //     continue;

        converged = _syncMonteCarlo(
            nmc, fisher.get(), covariance.get(), bins::FISHER_SIZE, "2FISHER");

        if (converged)
            break;
    }

    cblas_dscal(bins::FISHER_SIZE, 0.5, fisher.get(), 1);
}

#undef CONTINUE_CONDITION
