void Qu3DEstimator::_setupMesh(double radius, double minboxlength) {
    double t1 = mytime::timer.getTime(), t2 = 0, extra_l = 0;

    _calculateBoxDimensions(mesh.length, mesh.xyz0);
    LOG::LOGGER.STD(
        "Initial box dimensions are as follows: "
        "L = (%.0f, %.0f, %.0f) Mpc/h, XYZ0 = (%.0f, %.0f, %.0f) Mpc/h.\n",
        mesh.length[0], mesh.length[1], mesh.length[2],
        mesh.xyz0[0], mesh.xyz0[1], mesh.xyz0[2]);

    mesh.ngrid[0] = config.getInteger("NGRID_X");
    mesh.ngrid[1] = config.getInteger("NGRID_Y");
    mesh.ngrid[2] = config.getInteger("NGRID_Z");

    auto padMesh = [this](double dL, int a) {
        mesh.length[a] += dL;
        mesh.xyz0[a] -= dL / 2.0;
    };

    double dx = mesh.length[0] / mesh.ngrid[0],
           dy = mesh.length[1] / mesh.ngrid[1],
           dz = mesh.length[2] / mesh.ngrid[2];

    #ifdef USE_SPHERICAL_DIST
    if (true) {
    #else
    double delta_rad = specifics::MAX_RA - specifics::MIN_RA - 2 * MY_PI;
    if (fabs(delta_rad) > (2 * MY_PI * DOUBLE_EPSILON)) {
    #endif
        mesh.disablePeriodicityX();
        padMesh(std::max(10.0 * dx, minboxlength - mesh.length[0]), 0);
    }

    padMesh(std::max(10.0 * dy, minboxlength - mesh.length[1]), 1);
    padMesh(std::max(10.0 * dz, minboxlength - mesh.length[2]), 2);
    dx = mesh.length[0] / mesh.ngrid[0];
    dy = mesh.length[1] / mesh.ngrid[1];

    double dyl = dx - dy;
    if (dyl > 0) {
        dyl *= mesh.ngrid[1];
        padMesh(dyl, 1);
    }
    else {
        dyl = fabs(dyl) * mesh.ngrid[0];
        padMesh(dyl, 0);
    }

    if (config.getInteger("MatchCellSizeOfZToXY") > 0) {
        dx = mesh.length[0] / mesh.ngrid[0];
        dy = mesh.length[1] / mesh.ngrid[1];
        dz = mesh.length[2] / mesh.ngrid[2];
        double dzl = (dx + dy) / 2 - dz;

        if (dzl > 0) {
            dzl *= mesh.ngrid[2];
            LOG::LOGGER.STD(
                "Automatically padding z axis to match cell length in x & y "
                "directions by %.3f /h.\n", dzl);
            padMesh(dzl, 2);
        }
    }
    
    LOG::LOGGER.STD(
        "Final box dimensions are as follows: "
        "L = (%.0f, %.0f, %.0f) Mpc/h, XYZ0 = (%.0f, %.0f, %.0f) Mpc/h.\n",
        mesh.length[0], mesh.length[1], mesh.length[2],
        mesh.xyz0[0], mesh.xyz0[1], mesh.xyz0[2]);

    mesh.construct(INPLACE_FFT);

    LOG::LOGGER.STD("Mesh cell dimensions are as follows: "
                    "dx = (%.3f, %.3f, %.3f) Mpc/h.\n",
                    mesh.dx[0], mesh.dx[1], mesh.dx[2]);
    bool kNyquist_ok = true;
    for (int a = 0; a < 3; ++a) {
        double kNyquist = RealField3D::H_NYQ_1 * MY_PI / mesh.dx[a];
        if (kNyquist < KMAX_EDGE) {
            LOG::LOGGER.STD(
                "%.2f Nyquist frequency (%.3f) < KMAX_EDGE (%.3f) in %c-axis. "
                "Increase NGRID_%c or decrease KMAX_EDGE.\n",
                RealField3D::H_NYQ_1, kNyquist, KMAX_EDGE, 'x' + a, 'X' + a);
            kNyquist_ok = false;
        }
    }
    if (!kNyquist_ok)
        throw std::runtime_error("Nyquist frequency is below KMAX_EDGE.");

    // Shift coordinates of quasars
    LOG::LOGGER.STD("Shifting quasar locations to center the mesh.\n");
    #pragma omp parallel for
    for (auto &qso : quasars) {
        for (int i = 0; i < qso->N; ++i) {
            qso->r[0 + 3 * i] -= mesh.xyz0[0];
            qso->r[1 + 3 * i] -= mesh.xyz0[1];
            qso->r[2 + 3 * i] -= mesh.xyz0[2];
        }
    }

    t2 = mytime::timer.getTime();
    LOG::LOGGER.STD("Mesh construct took %.2f m.\n", t2 - t1);
}

void _reverseInterpolate(
        RealField3D &m, const std::vector<std::unique_ptr<CosmicQuasar>> &quasars,
        std::function<const double*(const CosmicQuasar*)> func
) {
    double dt = mytime::timer.getTime();
    m.zero_field_x();

    #pragma omp parallel for num_threads(RINTERP_NTHREADS)
    for (const auto &qso : quasars) {
        const double *vec = func(qso.get());
        for (int i = 0; i < qso->N; ++i)
            m.reverseInterpolate(qso->r.get() + 3 * i, vec[i]);
    }

    dt = mytime::timer.getTime() - dt;
    ++timings["rInterp"].first;
    timings["rInterp"].second += dt;
}


void Qu3DEstimator::multMeshCompYamamoto() {
    /* Long-range covariance with the line of sight of each quasar (xhat):
         P_L(k, mu) = sum_n Q_n(k) mu^2n,  mu^2n = sum_{|p| = 2n} c_p khat^p xhat^p,
       where Q_n is interp1d_pL_mu2n and c_p is the multinomial coefficient.
       Taking xhat at the source (A) or at the output (A^T) gives
         A f   = sum_p c_p IFFT[Q_n khat^p FFT[xhat^p f]],
         A^T f = sum_p c_p xhat^p IFFT[Q_n khat^p FFT[f]].
       CG needs a symmetric matrix, so this applies (A + A^T) / 2. The n = 0
       term is the same in both.
       mesh_ya keeps FFT[f] for A^T, then accumulates A in k-space. */
    double t1 = mytime::timer.getTime(), t2 = 0, t_interp = 0;
    int n_interp = 0;
    const MultipoleInterpolation &Qn = p3d_model->interp1d_pL_mu2n;
    const int NellYama = Qn.getNell();

    #pragma omp parallel for
    for (auto &qso : quasars)
        std::fill_n(qso->out, qso->N, 0.0);

    _reverseInterpolate(mesh_ya, quasars, [](const CosmicQuasar *q) {return q->in_isig;});
    mesh_ya.rawFftX2K();  // FFT[f]

    /* A^T / 2 for n > 0 */
    for (int n = 1; n < NellYama; ++n) {
        const yama::Terms &terms = p3d_model->yamamoto_terms.getTerms(n);

        for (size_t t = 0; t < terms.powers.size(); ++t) {
            const std::array<int, 3> &p = terms.powers[t];
            const double coeff = 0.5 * terms.multinomialCoeffs[t];
            mesh.copyFieldK(mesh_ya);
            mesh.multiplyPellK(Qn[n], p, coeff, predeconvolve_cic_window);
            mesh.rawFftK2X();

            double dt = mytime::timer.getTime();
            #pragma omp parallel for
            for (auto &qso : quasars) {
                const double w = yama::getHatWeight(qso->vec.r, p);
                for (int i = 0; i < qso->N; ++i)
                    qso->out[i] += w * mesh.forwardInterpolate(qso->r.get() + 3 * i);
            }
            t_interp += mytime::timer.getTime() - dt;
            ++n_interp;
        }
    }

    /* n = 0 in place: mesh_ya becomes the k-space accumulator. */
    mesh_ya.multiplyPellK(Qn[0], {0, 0, 0}, 1.0, predeconvolve_cic_window);

    /* A / 2 for n > 0 */
    for (int n = 1; n < NellYama; ++n) {
        const yama::Terms &terms = p3d_model->yamamoto_terms.getTerms(n);

        for (size_t t = 0; t < terms.powers.size(); ++t) {
            const std::array<int, 3> &p = terms.powers[t];
            const double coeff = 0.5 * terms.multinomialCoeffs[t];
            _reverseInterpolate(
                mesh, quasars,
                [&p](const CosmicQuasar *qso) {
                    const double w = yama::getHatWeight(qso->vec.r, p);
                    double *vec = CosmicQuasar::getCovInOmp();
                    for (int i = 0; i < qso->N; ++i)
                        vec[i] = w * qso->in_isig[i];
                    return vec;
                }
            );
            mesh.rawFftX2K();
            mesh.multiplyPellK(Qn[n], p, coeff, predeconvolve_cic_window);
            mesh_ya.addFieldK(mesh);
        }
    }

    mesh_ya.rawFftK2X();
    double dt = mytime::timer.getTime();
    #pragma omp parallel for
    for (auto &qso : quasars)
        qso->accMesh2Out(mesh_ya);

    t2 = mytime::timer.getTime();
    t_interp += t2 - dt;
    timings["interp"].first += n_interp + 1;
    timings["interp"].second += t_interp;

    if (verbose)
        LOG::LOGGER.STD("    multMeshCompYamamoto took %.2f s.\n", 60.0 * (t2 - t1));
}


void Qu3DEstimator::multMeshComp() {
    double t1 = mytime::timer.getTime(), t2 = 0;

    _reverseInterpolate(mesh, quasars, [](const CosmicQuasar *q) {return q->in_isig;});
    mesh.convolvePk(p3d_model->interp2d_pL, predeconvolve_cic_window);

    double dt = mytime::timer.getTime();
    // Interpolate and Weight by isig
    #pragma omp parallel for
    for (auto &qso : quasars)
        qso->interpMesh2Out(mesh);

    t2 = mytime::timer.getTime();
    ++timings["interp"].first;
    timings["interp"].second += t2 - dt;

    if (verbose)
        LOG::LOGGER.STD("    multMeshComp took %.2f s.\n", 60.0 * (t2 - t1));
}


void Qu3DEstimator::multiplyDerivVectorsMesh(
       double *lout, const RealField3D *other
) {
    // Assumes lout is filled with zeros.
    static size_t
    mesh_kz_max = std::min(
        size_t(ceil(KMAX_EDGE / mesh.k_fund[2])), mesh.ngrid_kz),
    mesh_kz_min = ceil(specifics::MIN_KZ / mesh.k_fund[2]);

    static auto _spectroWindow2 = [this]() {
        auto ptr = std::make_unique<double[]>(mesh.ngrid_kz);
        for (size_t i = 0; i < mesh.ngrid_kz; ++i) {
            ptr[i] = p3d_model->getSpectroWindow2(i * mesh.k_fund[2]);
        }
        return ptr;
    }();

    /* save C^-1 . v (in) into mesh  & FFT */
    _reverseInterpolate(mesh, quasars, [](const CosmicQuasar *q) {return q->in;});
    mesh.rawFftX2K();

    std::function<double(size_t, size_t)> my_norm = RealField3D::getNormFunc(
        &mesh, other, predeconvolve_cic_window);

    // With PP derivatives, the mesh carries only the long-range part.
    const double rl2 = bins::USE_PP_DERIVATIVES
        ? p3d_model->getLongScale() * p3d_model->getLongScale() : 0.0;

    const int nmax = bins::NUMBER_OF_P_BANDS;
    #pragma omp parallel for reduction(+:lout[:nmax]) schedule(dynamic, 4)
    for (size_t jxy = 0; jxy < mesh.ngrid_xy; ++jxy) {
        double kx, ky;
        double kperp = mesh.getKperpFromIperp(jxy, kx, ky);

        if ((fabs(kx) < specifics::MIN_KPERP) || (fabs(ky) < specifics::MIN_KPERP))
            continue;
        if (kperp >= KMAX_EDGE)
            continue;

        kperp *= kperp;
        for (size_t jz = mesh_kz_min; jz < mesh_kz_max; ++jz) {
            if ((jz == 0) && (jxy == 0))
                continue;

            double kz = jz * mesh.k_fund[2], kt2 = kz * kz + kperp,
                   kt = sqrt(kt2), mu;
            if (kt < bins::KBAND_EDGES[0])  continue;
            if (kt >= KMAX_EDGE)  break;

            mu = kz / kt;
            double val = (1.0 + (jz != 0)) * my_norm(jxy, jz) * _spectroWindow2[jz]
                         * exp(-kt2 * rl2);
            bins::pellBinningFunction(val, kt, mu, lout);
        }
    }

    cblas_dscal(bins::NUMBER_OF_P_BANDS, mesh.invtotalvol, lout, 1);
}


void Qu3DEstimator::multiplyDerivVectorsMeshYamamoto(double *lout) {
    /* P_ell(k) += sum_n L_{2ell, 2n} Re[A_0(k) A_2n*(k)], where
       A_2n(k) = sum_{|p| = 2n} (2n)! / (p1! p2! p3!) khat^p FFT[xhat^p f](k).
       Explicitly:
        const int n = 2 * n1;
        Calculate the A_n(k) term
        Add to P_l(k) = C_{l, n} A_n(k) for each l
        e.g. P_0(k) = |A_0(k)|, P_2(k) -= 0.5 |A_0(k)|, P_4(k) += 0.375 |A_0(k)|
        P_2(k) += 1.5 |A_0(k)A_2*(k)|, P_4(k) -= 3.75 |A_0(k)A_2*(k)|
             P_ell(k) += C_{ell, n} |A_0(k) A_n*(k)| for each ell >= n

        The A_n(k) = sum_{n123 = 0}^{n} (n! / (n1! n2! n3!))
                      * kx^(n1) ky^(n2) kz^(n3)
                      * FFT(x^{n1} y^{n2} z^{n3} Field())
     */
    static size_t
    mesh_kz_max = std::min(
        size_t(ceil(KMAX_EDGE / mesh.k_fund[2])), mesh.ngrid_kz),
    mesh_kz_min = ceil(specifics::MIN_KZ / mesh.k_fund[2]);
    const int nk = bins::NUMBER_OF_K_BANDS;

    static auto _spectroWindow2 = [this]() {
        auto ptr = std::make_unique<double[]>(mesh.ngrid_kz);
        for (size_t i = 0; i < mesh.ngrid_kz; ++i)
            ptr[i] = p3d_model->getSpectroWindow2(i * mesh.k_fund[2]);
        return ptr;
    }();
    static auto kz_power = std::make_unique<double[]>(mesh_kz_max);

    /* A_0(k) */
    _reverseInterpolate(mesh, quasars, [](const CosmicQuasar *q) {return q->in;});
    mesh.rawFftX2K();

    const double rl2 = bins::USE_PP_DERIVATIVES
        ? p3d_model->getLongScale() * p3d_model->getLongScale() : 0.0;

    /* Copy the unweighted A_0 into mesh_ya: it is the n = 0 moment.
       Then fold the term-independent factors into A_0 in place (Hermitian
       double count, spectrograph window, long-range split, assignment
       window). mesh.field_k holds w A_0 after this, not A_0. */
    #pragma omp parallel for schedule(dynamic, 4)
    for (size_t jxy = 0; jxy < mesh.ngrid_xy; ++jxy) {
        // Must cover the same ranges as kbin loop reads below.
        const double kperp = mesh.getKperpFromIperp(jxy),
                     kperp2 = kperp * kperp;
        if (kperp >= KMAX_EDGE)
            continue;
        const size_t jj = mesh.ngrid_kz * jxy;
        std::copy_n(mesh.field_k.get() + jj, mesh_kz_max,
                    mesh_ya.field_k.get() + jj);

        for (size_t jz = 0; jz < mesh_kz_max; ++jz) {
            const double kz = jz * mesh.k_fund[2];
            double w = (1.0 + (jz != 0)) * _spectroWindow2[jz];
            if (rl2 != 0)
                w *= exp(-(kz * kz + kperp2) * rl2);
            if (predeconvolve_cic_window)
                w *= mesh.iasgn_window_xy2[jxy] * mesh.iasgn_window_z2[jz];
            mesh.field_k[jj + jz] *= w;
        }
    }

        /* One sweep over the k-ball for a term: lk[ik] += binned
       Re[w A_0(k) FFT[xhat^p f]*(k)] coeff khat^p, with no mu dependence
       (the Legendre coefficients are applied after binning). bin_k is a
       lambda, so each binning choice gets its own instantiation with the
       binning call inlined instead of an indirect call per mode.

       khat^p = kx^p0 ky^p1 kz^p2 (k^2)^-n with |p| = 2n: kx^p0 ky^p1 is
       constant along a row, kz^p2 depends only on jz (tabulated once per
       term), and (k^2)^-n needs no pow per mode. */
    std::vector<double> kz_pow(mesh_kz_max);
    auto sweepTerm = [&](
            auto bin_k, const std::array<int, 3> &p, double coeff, double *lk
    ) {
        const int n = (p[0] + p[1] + p[2]) / 2;
        for (size_t jz = 0; jz < mesh_kz_max; ++jz)
            kz_pow[jz] = coeff * fast_pow(jz * mesh.k_fund[2], p[2]);
        const double *kzp = kz_pow.data();

        #pragma omp parallel for reduction(+:lk[:nk]) schedule(dynamic, 4)
        for (size_t jxy = 0; jxy < mesh.ngrid_xy; ++jxy) {
            double kx, ky;
            const double kperp = mesh.getKperpFromIperp(jxy, kx, ky);

            if ((fabs(kx) < specifics::MIN_KPERP) || (fabs(ky) < specifics::MIN_KPERP))
                continue;
            if (kperp >= KMAX_EDGE)
                continue;

            const double kperp2 = kperp * kperp,
                         kxy_pow = fast_pow(kx, p[0]) * fast_pow(ky, p[1]);
            const size_t jj = mesh.ngrid_kz * jxy;

            for (size_t jz = mesh_kz_min; jz < mesh_kz_max; ++jz) {
                if ((jz == 0) && (jxy == 0))
                    continue;

                const double kz = jz * mesh.k_fund[2],
                             kt2 = kz * kz + kperp2,
                             kt = sqrt(kt2);
                if (kt < bins::KBAND_EDGES[0])  continue;
                if (kt >= KMAX_EDGE)  break;

                // coeff khat^p
                const double ikt2 = 1.0 / kt2;
                double hat = kxy_pow * kzp[jz];
                for (int m = 0; m < n; ++m)
                    hat *= ikt2;

                const auto &a = mesh.field_k[jj + jz],
                           &f = mesh_ya.field_k[jj + jz];

                // Re[w A_0(k) FFT[xhat^p f]*(k)]
                const double val = hat
                    * (a.real() * f.real() + a.imag() * f.imag());
                bin_k(val, kt, lk);
            }
        }
    };

    auto tophat_k = [](double val, double kt, double *o) {
        bins::_tophat_binning_k(val, kt, o); };
    auto triangular_k = [](double val, double kt, double *o) {
        bins::_triangular_binning_k(val, kt, o); };

    std::vector<double> lout_k(nk);
    for (int n1 = 0; n1 < bins::NUMBER_OF_MULTIPOLES; ++n1) {
        const yama::Terms &terms = yamamoto->getTerms(n1);
        const int nterms = terms.powers.size();
        std::fill(lout_k.begin(), lout_k.end(), 0);
        double *lk_ptr = lout_k.data();

        for (int t = 0; t < nterms; ++t) {
            const auto &p = terms.powers[t];
            const double coeff = terms.multinomialCoeffs[t];

            // FFT[xhat^p f]
            if (n1 > 0) {
                /* Reverse interpolates qso->in times x^alpha (Yamamoto moment a) */
                _reverseInterpolate(
                    mesh_ya, quasars,
                    [&p](const CosmicQuasar *qso) {
                        const double w = yama::getHatWeight(qso->vec.r, p);
                        double *vec = CosmicQuasar::getCovInOmp();
                        for (int i = 0; i < qso->N; ++i)
                            vec[i] = w * qso->in[i];
                        return vec;
                    }
                );
                mesh_ya.rawFftX2K();
            }

            if (bins::BINNING_IS_TOPHAT)
                sweepTerm(tophat_k, p, coeff, lk_ptr);
            else
                sweepTerm(triangular_k, p, coeff, lk_ptr);
        }

        // L_{2ell, 2n} = 0 for ell < n
        for (int ell = n1; ell < bins::NUMBER_OF_MULTIPOLES; ++ell)
            cblas_daxpy(nk, terms.legendreCoeffs[ell], lk_ptr, 1,
                        lout + ell * nk, 1);
    }

    cblas_dscal(bins::NUMBER_OF_P_BANDS, mesh.invtotalvol, lout, 1);
}
