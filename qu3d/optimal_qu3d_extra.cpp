double Qu3DEstimator::estimateFrobeniusNormAs(double m) {
    // Trace (C C)
    constexpr int M_MCS = 5;
    verbose = false;
    int nmc = 1;
    bool is_converged = false;
    double norm_F = -1, cur_total = 0;

    // Direct estimation first.
    LOG::LOGGER.STD("Estimating the Frobenius norm...");
    for (; nmc <= max_conj_grad_steps; ++nmc) {
        /* Generate z = +-1 per forest. */
        #pragma omp parallel for
        for (auto &qso : quasars)
            rngs[myomp::getThreadNum()].fillVectorOnes(qso->in, qso->N);

        multiplyAsVector(m);

        #pragma omp parallel for reduction(+:cur_total)
        for (auto &qso : quasars)
            cur_total += cblas_ddot(qso->N, qso->out, 1, qso->out, 1);

        if ((nmc % M_MCS != 0) && (nmc != max_monte_carlos))
            continue;

        double cur_norm = sqrt(cur_total / nmc);
        if (isClose(cur_norm, norm_F, tolerance)) {
            is_converged = true;
            norm_F = cur_norm;
            break;
        }

        norm_F = cur_norm;
    }

    if (is_converged)
        LOG::LOGGER.STD(" Converged (%d iterations): %.2e\n", nmc, norm_F);
    else
        LOG::LOGGER.STD(" NOT converged: %.2e\n", norm_F);

    return norm_F;
}

void Qu3DEstimator::calculateNewDirection(double beta)  {
    #pragma omp parallel for
    for (auto &qso : quasars) {
        #pragma omp simd
        for (int i = 0; i < qso->N; ++i)
            qso->search[i] = beta * qso->search[i] + qso->residual[i];
    }
}


double Qu3DEstimator::updateRng(double residual_norm2) {
    /* This is called only for small-scale direct multiplication
       in conjugateGradientSampler. */
    double t1 = mytime::timer.getTime(), t2 = 0;

    double pTCp = 0, alpha = 0, new_residual_norm2 = 0;

    /* Multiply C x search into Cy => C. p(in) = out*/
    #pragma omp parallel for
    for (auto &qso : quasars)
        std::fill_n(qso->out, qso->N, 0);

    multParticleComp();

    // Get pT . C . p
    #pragma omp parallel for reduction(+:pTCp)
    for (const auto &qso : quasars)
        pTCp += cblas_ddot(qso->N, qso->in, 1, qso->out, 1);

    if (pTCp <= 0)  return 0;

    alpha = residual_norm2 / pTCp;

    double zrnd = rngs[0].normal() / sqrt(pTCp);

    #pragma omp parallel for reduction(+:new_residual_norm2)
    for (auto &qso : quasars) {
        /* in is search.get() */
        cblas_daxpy(qso->N, zrnd, qso->in, 1, qso->y.get(), 1);
        cblas_daxpy(qso->N, -alpha, qso->out, 1, qso->residual.get(), 1);

        new_residual_norm2 += cblas_ddot(
            qso->N, qso->residual.get(), 1, qso->residual.get(), 1);
    }

    t2 = mytime::timer.getTime() - t1;
    if (verbose)
        LOG::LOGGER.STD("    updateRng took %.2f s.\n", 60.0 * t2);

    return new_residual_norm2;
}


void Qu3DEstimator::conjugateGradientSampler() {
    double dt = mytime::timer.getTime();
    int niter = 1;

    if (verbose)
        LOG::LOGGER.STD("  Entered conjugateGradientSampler.\n");

    double old_residual_norm2 = 0, init_residual_norm = 0;

    /* Truth is always random. Initial guess is always zero */
    #pragma omp parallel for reduction(+:old_residual_norm2)
    for (auto &qso : quasars) {
        rngs[myomp::getThreadNum()].fillVectorNormal(qso->truth, qso->N);
        // qso->fillRngNoise(rngs[myomp::getThreadNum()]);
        std::copy_n(qso->truth, qso->N, qso->residual.get());
        std::copy_n(qso->truth, qso->N, qso->search.get());
        std::fill_n(qso->in, qso->N, 0);
        // Only seached multiplied from here until endconjugateGradientSampler
        qso->in = qso->search.get();
        qso->in_isig = qso->in;

        old_residual_norm2 += cblas_ddot(
            qso->N, qso->residual.get(), 1, qso->residual.get(), 1);
    }

    init_residual_norm = sqrt(old_residual_norm2);

    if (hasConverged(init_residual_norm, 1.0, tolerance))
        goto endconjugateGradientSampler;

    if (absolute_tolerance) init_residual_norm = 1;

    for (; niter <= max_conj_grad_steps; ++niter) {
        double new_residual_norm2 = updateRng(old_residual_norm2);

        bool end_iter = hasConverged(
            sqrt(new_residual_norm2), init_residual_norm, tolerance);

        if (end_iter)
            goto endconjugateGradientSampler;

        double beta = new_residual_norm2 / old_residual_norm2;
        old_residual_norm2 = new_residual_norm2;
        calculateNewDirection(beta);
    }

endconjugateGradientSampler:
    if (verbose)
        LOG::LOGGER.STD(
            "  conjugateGradientSampler finished in %d iterations.\n", niter);

    /* Multiply y with S_s, save to out, restore in_isig to y_isig.get() */
    for (auto &qso : quasars) {
        qso->in = qso->y.get();
        qso->in_isig = qso->in;
        std::fill_n(qso->out, qso->N, 0);
    }

    multParticleComp();

    for (auto &qso : quasars)
        qso->in_isig = qso->y_isig.get();

    dt = mytime::timer.getTime() - dt;
    ++timings["CGS"].first;
    timings["CGS"].second += dt;
}


namespace {
    struct BdWindowParams { double k; int L; };

    // P_L(x)^2 S^2(k x)
    double _bd_window_integrand(double x, void *vp) {
        const BdWindowParams *p = static_cast<const BdWindowParams*>(vp);
        const double pl = legendre(p->L, x);
        double s = getSpectroWindow2(p->k * x);
        return pl * pl * s;
    }
}


void Qu3DEstimator::constructDerivTableBD() {
    /* Within-sightline band derivative of the correlation function at
       separation r along the line of sight (mu = 1), for L = 2 ell:
       xi'_{ell,ik}(r) = i^L / (2 pi^2) int k^2 dk j_L(k r) G_ik(k) M_{L,L}(k),
       G_ik(k) = W_ik(k) f(k), where f(k) is
         1                     without PP derivatives (to subtract),
         e^{-k^2 R_L^2}        with PP and SubtractBDDerivatives (to subtract),
         1 - e^{-k^2 R_L^2}    with PP, otherwise (to add),
       M_{L,L}(k) = (2L + 1) int_0^1 dx P_L(x)^2 S^2(k x).
       Only the diagonal L' = L term of the window's Legendre mixing is kept.
       The 1 / (2 pi^2) factor is applied in Qu3DEstimator::addDerivBD
       and CosmicQuasar::subtractDerivBDFromTruthIsig. */
    constexpr int NK_WINDOW = 2001, GL_POINTS = 64;
    LOG::LOGGER.STD("Constructing table for derivative of BD.\n");
    double t1 = mytime::timer.getTime();

    const std::vector<std::vector<double>> knots = bins::getBinKnots();
    const double kmax = bins::KBAND_EDGES.back();
    const int Nell = bins::NUMBER_OF_MULTIPOLES;

    /* M_{L,L}(k) on a uniform k grid; smooth and non-oscillatory in x. */
    const double dk_window = kmax / (NK_WINDOW - 1);
    std::vector<std::unique_ptr<DiscreteCubicInterpolation1D>> window(Nell);

    auto values = std::make_unique<double[]>(NK_WINDOW);
    gsl_integration_glfixed_table *gl_table =
        gsl_integration_glfixed_table_alloc(GL_POINTS);

    for (int ell = 0; ell < Nell; ++ell) {
        const int L = 2 * ell;
        #pragma omp parallel for
        for (int q = 0; q < NK_WINDOW; ++q) {
            BdWindowParams params{q * dk_window, L};
            gsl_function F;
            F.function = &_bd_window_integrand;
            F.params = &params;
            values[q] = (2 * L + 1) * gsl_integration_glfixed(&F, 0, 1, gl_table);
        }
        window[ell] = std::make_unique<DiscreteCubicInterpolation1D>(
            0, dk_window, NK_WINDOW, values.get());
    }

    gsl_integration_glfixed_table_free(gl_table);

    /* Every pair on a sightline must fall inside the table. */
    double rmax_bd = 0;
    #pragma omp parallel for reduction(max:rmax_bd)
    for (const auto &qso : quasars) {
        double DChi = qso->chi[qso->N - 1] - qso->chi[0];
        rmax_bd = std::max(rmax_bd, DChi);
    }

    /* With PP derivatives, the mesh carries only the long-range part. The
       table must match the mesh if it is subtracted, or be the short-range
       complement if it is added. */
    const bool short_range = !specifics::SUBTRACT_BD_DERIVATIVES;
    const double rl2 = specifics::USE_PP_DERIVATIVES
        ? p3d_model->getLongScale() * p3d_model->getLongScale() : 0.0;

    auto kernel = [&window, rl2, short_range](int ell, int ik, double k) {
        double w = bins::getBinWeight(ik, k) * window[ell]->evaluate(k);
        if (rl2 != 0)
            w *= short_range ? -std::expm1(-k * k * rl2) : exp(-k * k * rl2);
        return w;
    };

    deriv_bd_table.build(Nell, kernel, knots, rmax_bd);

    double t2 = mytime::timer.getTime();
    LOG::LOGGER.STD(
        "Finished constructing table for derivative of BD in %.2f mins "
        "(rmax = %.1f Mpc, %d nodes, dr = %.3g Mpc).\n",
        t2 - t1, rmax_bd, deriv_bd_table.nodes(), deriv_bd_table.dr());
}


/* void Qu3DEstimator::cgsGetY() {
    if (CONT_MARG_ENABLED) {
        #pragma omp parallel for schedule(dynamic, 8)
        for (auto &qso : quasars) {
            qso->in = qso->y.get();
            std::swap(qso->truth, qso->in);
            qso->multTruthWithMarg();
            std::swap(qso->truth, qso->in);
            qso->multIsigInVector();
        }
    }
    else {
        #pragma omp parallel for
        for (auto &qso : quasars) {
            qso->in = qso->y.get();
            qso->multIsigInVector();
        }
    }
} */


void Qu3DEstimator::dumpSearchDirection() {
    if (mympi::this_pe != 0)
        return;

    int status = 0;
    std::string out_fname = "!" + process::FNAME_BASE + "-dump-search.fits";

    auto fitsfile_ptr = ioh::create_unique_fitsfile_ptr(out_fname);
    fitsfile *fits_file = fitsfile_ptr.get();

    /* define the name, datatype, and physical units for columns */
    int ncolumns = 4;
    #pragma GCC diagnostic push
    #pragma GCC diagnostic ignored "-Wwrite-strings"
    char *column_names[] = {"Gz", "Chi", "Search", "AxSearch"};
    char *column_types[] = {"1D", "1E", "1D", "1D"};
    char *column_units[] = { "A", "Mpch", "\0", "\0"};
    #pragma GCC diagnostic pop

    for (const auto &qso : quasars) {
        int nrows = qso->N;
        double dec = MY_PI / 2.0 - qso->vec.theta;
        fits_create_tbl(
            fits_file, BINARY_TBL, nrows, ncolumns, column_names, column_types,
            column_units, std::to_string(qso->qFile->id).c_str(), &status);
        ioh::checkFitsStatus(status);
        fits_write_key(
            fits_file, TDOUBLE, "RA", &qso->vec.phi, nullptr, &status);
        fits_write_key(
            fits_file, TDOUBLE, "DEC", &dec, nullptr, &status);
        fits_write_key(
            fits_file, TDOUBLE, "MEAN_SNR", &qso->qFile->snr, nullptr, &status);
        int nmbrs = qso->neighbors.size();
        fits_write_key(fits_file, TINT, "NUM_NEIG", &nmbrs, nullptr, &status);
        fits_write_col(fits_file, TDOUBLE, 1, 1, 1, nrows, qso->growth.get(), &status);
        fits_write_col(fits_file, TFLOAT, 2, 1, 1, nrows, qso->chi.get(), &status);
        fits_write_col(
            fits_file, TDOUBLE, 3, 1, 1, nrows, qso->search.get(), &status);
        fits_write_col(fits_file, TDOUBLE, 4, 1, 1, nrows, qso->out, &status);
        ioh::checkFitsStatus(status);
    }
}


void Qu3DEstimator::testSymmetry() {
    double uTAv = 0, vTAu = 0;
    verbose = false;

    #pragma omp parallel for
    for (auto &qso : quasars) {
        rngs[myomp::getThreadNum()].fillVectorNormal(qso->in, qso->N);
        rngs[myomp::getThreadNum()].fillVectorNormal(qso->truth, qso->N);
        qso->setInIsigNoMarg();
    }

    multMeshComp();
    #pragma omp parallel for reduction(+:uTAv)
    for (auto &qso : quasars) {
        for (int i = 0; i < qso->N; ++i)
            qso->out[i] *= qso->isig[i] * qso->growth[i];
        uTAv += cblas_ddot(qso->N, qso->truth, 1, qso->out, 1);
    }
    LOG::LOGGER.STD("uTS_Lv = %.9e, ", uTAv);

    #pragma omp parallel for
    for (auto &qso : quasars) {
        std::swap(qso->in, qso->truth);
        qso->setInIsigNoMarg();
    }

    multMeshComp();
    #pragma omp parallel for reduction(+:vTAu)
    for (auto &qso : quasars) {
        for (int i = 0; i < qso->N; ++i)
            qso->out[i] *= qso->isig[i] * qso->growth[i];
        vTAu += cblas_ddot(qso->N, qso->truth, 1, qso->out, 1);
    }
    LOG::LOGGER.STD("vTS_Lu = %.9e. Diff: %.9e\n", vTAu, vTAu - uTAv);

    // Small scale
    uTAv = 0;  vTAu = 0;
    #pragma omp parallel for schedule(dynamic, 4) reduction(+:uTAv)
    for (auto &qso : quasars) {
        std::fill_n(qso->out, qso->N, 0);
        qso->multCovNeighbors(p3d_model.get(), effective_chi);
        for (int i = 0; i < qso->N; ++i)
            qso->out[i] *= qso->isig[i] * qso->growth[i];
        uTAv += cblas_ddot(qso->N, qso->truth, 1, qso->out, 1);
    }
    LOG::LOGGER.STD("uTS_Sv = %.9e, ", uTAv);

    #pragma omp parallel for
    for (auto &qso : quasars) {
        std::swap(qso->in, qso->truth);
        qso->setInIsigNoMarg();
    }

    #pragma omp parallel for schedule(dynamic, 4) reduction(+:vTAu)
    for (auto &qso : quasars) {
        std::fill_n(qso->out, qso->N, 0);
        qso->multCovNeighbors(p3d_model.get(), effective_chi);
        for (int i = 0; i < qso->N; ++i)
            qso->out[i] *= qso->isig[i] * qso->growth[i];
        vTAu += cblas_ddot(qso->N, qso->truth, 1, qso->out, 1);
    }
    LOG::LOGGER.STD("vTS_Su = %.9e. Diff: %.9e\n", vTAu, vTAu - uTAv);
}


double Qu3DEstimator::estimateMaxEvalFnc(
        std::function<void()> &fnc, double subtract_diag
) {
    constexpr int burn_in = 10, n_check = 5;
    int niter = 1;
    double n_in, n_out, n_inout, new_eval_max, old_eval_max = 1e-12;
    bool is_converged = false;

    #pragma omp parallel for
    for (auto &qso : quasars)
        rngs[myomp::getThreadNum()].fillVectorNormal(qso->in, qso->N);

    for (; niter <= max_conj_grad_steps; ++niter) {
        fnc();

        n_in = 0;  n_out = 0;  n_inout = 0;
        #pragma omp parallel for reduction(+:n_in, n_out, n_inout)
        for (const auto &qso : quasars) {
            for (int i = 0; i < qso->N; ++i)
                qso->out[i] -= subtract_diag * qso->in[i];
            n_in += cblas_ddot(qso->N, qso->in, 1, qso->in, 1);
            n_out += cblas_ddot(qso->N, qso->out, 1, qso->out, 1);
            n_inout += cblas_ddot(qso->N, qso->in, 1, qso->out, 1);
        }

        new_eval_max = n_inout / n_in;
        bool check_convergence =
            (niter >= burn_in)
            && ((niter % n_check == 0) || (niter == max_conj_grad_steps));

        if (check_convergence && isClose(old_eval_max, new_eval_max, tolerance)) {
            is_converged = true;  break;
        }

        old_eval_max = new_eval_max;
        n_out = sqrt(n_out);
        for (auto &qso : quasars)
            for (int i = 0; i < qso->N; ++i)
                qso->in[i] = qso->out[i] / n_out;
    }
    new_eval_max += subtract_diag;

    if (is_converged)  LOG::LOGGER.STD(" Converged: ");
    else  LOG::LOGGER.STD(" NOT converged: ");

    LOG::LOGGER.STD(" %.5e (number of iterations: %d)\n", new_eval_max, niter);

    return new_eval_max;
}

void Qu3DEstimator::estimateMaxEvals() {
    int niter = 1;
    double n_in, n_out, n_inout, new_eval_max, old_eval_max = 1e-12;
    verbose = false;

    LOG::LOGGER.STD("Estimating maximum eigenvalue of C.\n");

/*
    #pragma omp parallel for
    for (auto &qso : quasars)
        rngs[myomp::getThreadNum()].fillVectorNormal(qso->in, qso->N);

    for (; niter <= max_conj_grad_steps; ++niter) {
        multiplyCovVector();
        n_in = 0;  n_out = 0;  n_inout = 0;

        #pragma omp parallel for reduction(+:n_in, n_out, n_inout)
        for (const auto &qso : quasars) {
            n_in += cblas_ddot(qso->N, qso->in, 1, qso->in, 1);
            n_out += cblas_ddot(qso->N, qso->out, 1, qso->out, 1);
            n_inout += cblas_ddot(qso->N, qso->in, 1, qso->out, 1);
        }

        new_eval_max = n_inout / n_in;
        LOG::LOGGER.STD("  New eval: %.5e\n", new_eval_max);
        if (isClose(old_eval_max, new_eval_max, tolerance)) {
            LOG::LOGGER.STD("Converged.\n");  break;
        }

        old_eval_max = new_eval_max;
        n_out = sqrt(n_out);
        for (auto &qso : quasars)
            for (int i = 0; i < qso->N; ++i)
                qso->in[i] = qso->out[i] / n_out;
    }

    LOG::LOGGER.STD("Estimating maximum eigenvalue of S_OD.\n");

    niter = 1;
    old_eval_max = 1e-12;
    #pragma omp parallel for
    for (auto &qso : quasars)
        rngs[myomp::getThreadNum()].fillVectorNormal(qso->in, qso->N);

    for (; niter <= max_conj_grad_steps; ++niter) {
        #pragma omp parallel for
        for (auto &qso : quasars) {
            if (qso->neighbors.empty())
                continue;

            for (int i = 0; i < qso->N; ++i)
                qso->in[i] *= qso->growth[i];
        }

        n_in = 0;  n_out = 0;  n_inout = 0;
        #pragma omp parallel for schedule(dynamic, 8) \
                                 reduction(+:n_in, n_out, n_inout)
        for (auto &qso : quasars) {
            std::fill_n(qso->out, qso->N, 0);
            if (!qso->neighbors.empty())
                qso->multCovNeighborsOnly(p3d_model.get(), effective_chi);

            n_in += cblas_ddot(qso->N, qso->in, 1, qso->in, 1);
            n_out += cblas_ddot(qso->N, qso->out, 1, qso->out, 1);
            n_inout += cblas_ddot(qso->N, qso->in, 1, qso->out, 1);
        }

        new_eval_max = n_inout / n_in;
        LOG::LOGGER.STD("  New eval: %.5e\n", new_eval_max);
        if (isClose(old_eval_max, new_eval_max, tolerance)) {
            LOG::LOGGER.STD("Converged.\n");  break;
        }

        old_eval_max = new_eval_max;
        n_out = sqrt(n_out);

        #pragma omp parallel for
        for (auto &qso : quasars)
            for (int i = 0; i < qso->N; ++i)
                qso->in[i] = qso->out[i] / n_out;
    }

    LOG::LOGGER.STD("Estimating maximum eigenvalue of C inverse.\n");

    niter = 1;
    old_eval_max = 1e-12;
    #pragma omp parallel for
    for (auto &qso : quasars)
        rngs[myomp::getThreadNum()].fillVectorNormal(qso->sc_eta, qso->N);

    for (; niter <= max_conj_grad_steps; ++niter) {
        #pragma omp parallel for
        for (auto &qso : quasars)
            for (int i = 0; i < qso->N; ++i)
                qso->truth[i] = qso->sc_eta[i] * qso->isig[i];

        conjugateGradientDescent();

        n_in = 0;  n_out = 0;  n_inout = 0;
        #pragma omp parallel for reduction(+:n_in, n_out, n_inout)
        for (auto &qso : quasars) {
            n_in += cblas_ddot(qso->N, qso->sc_eta, 1, qso->sc_eta, 1);
            n_out += cblas_ddot(qso->N, qso->in, 1, qso->in, 1);
            n_inout += cblas_ddot(qso->N, qso->sc_eta, 1, qso->in, 1);
        }

        new_eval_max = n_inout / n_in;
        LOG::LOGGER.STD("  New eval: %.5e\n", new_eval_max);
        if (isClose(old_eval_max, new_eval_max, tolerance, 1e-15)) {
            LOG::LOGGER.STD("Converged.\n");  break;
        }

        old_eval_max = new_eval_max;
        n_out = sqrt(n_out);

        #pragma omp parallel for
        for (auto &qso : quasars)
            for (int i = 0; i < qso->N; ++i)
                qso->sc_eta[i] = qso->in[i] / n_out;
    }

    LOG::LOGGER.STD("Estimating maximum eigenvalue of S_OD C^-1.\n");

    niter = 1;
    old_eval_max = 1e-12;
    #pragma omp parallel for
    for (auto &qso : quasars)
        rngs[myomp::getThreadNum()].fillVectorNormal(qso->truth, qso->N);

    for (; niter <= max_conj_grad_steps; ++niter) {
        conjugateGradientDescent();

        #pragma omp parallel for
        for (auto &qso : quasars) {
            if (qso->neighbors.empty())
                continue;

            for (int i = 0; i < qso->N; ++i)
                qso->in[i] *= qso->growth[i];
        }

        n_in = 0;  n_out = 0;  n_inout = 0;
        #pragma omp parallel for schedule(dynamic, 8) \
                                 reduction(+:n_in, n_out, n_inout)
        for (auto &qso : quasars) {
            std::fill_n(qso->out, qso->N, 0);
            if (!qso->neighbors.empty())
                qso->multCovNeighborsOnly(p3d_model.get(), effective_chi);

            n_in += cblas_ddot(qso->N, qso->truth, 1, qso->truth, 1);
            n_out += cblas_ddot(qso->N, qso->out, 1, qso->out, 1);
            n_inout += cblas_ddot(qso->N, qso->truth, 1, qso->out, 1);
        }

        new_eval_max = n_inout / n_in;
        LOG::LOGGER.STD("  New eval: %.5e\n", new_eval_max);
        if (isClose(old_eval_max, new_eval_max, tolerance)) {
            LOG::LOGGER.STD("Converged.\n");  break;
        }

        old_eval_max = new_eval_max;
        n_out = sqrt(n_out);

        #pragma omp parallel for
        for (auto &qso : quasars)
            for (int i = 0; i < qso->N; ++i)
                qso->truth[i] = qso->out[i] / n_out;
    }
*/
    LOG::LOGGER.STD("Estimating maximum eigenvalue of V A_BD^-1.\n");

    niter = 1;
    old_eval_max = 1e-12;
    #pragma omp parallel for
    for (auto &qso : quasars)
        rngs[myomp::getThreadNum()].fillVectorNormal(qso->in, qso->N);

    for (; niter <= max_conj_grad_steps; ++niter) {
        multiplyAsVector();

        n_in = 0;  n_out = 0;  n_inout = 0;
        #pragma omp parallel for schedule(dynamic, 8) \
                                 reduction(+:n_in, n_out, n_inout)
        for (auto &qso : quasars) {
            n_in += cblas_ddot(qso->N, qso->in, 1, qso->in, 1);
            n_out += cblas_ddot(qso->N, qso->out, 1, qso->out, 1);
            n_inout += cblas_ddot(qso->N, qso->in, 1, qso->out, 1);
        }

        new_eval_max = n_inout / n_in;
        LOG::LOGGER.STD("  New eval: %.5e\n", new_eval_max);
        if (isClose(old_eval_max, new_eval_max, tolerance)) {
            LOG::LOGGER.STD("Converged.\n");  break;
        }

        old_eval_max = new_eval_max;
        n_out = sqrt(n_out);

        #pragma omp parallel for
        for (auto &qso : quasars)
            for (int i = 0; i < qso->N; ++i)
                qso->in[i] = qso->out[i] / n_out;
    }
}
