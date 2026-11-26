#include "engine/fem_3d.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace engine::fem3d;

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;

double centsDiff(double f1, double f2) {
    if (f1 <= 0.0 || f2 <= 0.0) return 0.0;
    return 1200.0 * std::log2(f2 / f1);
}

// Identify dominant circumferential wave number m (0..6) of a 3D mode on an axisymmetric ring
// by Fourier projection of the radial displacement along nodes near z_target.
int classifyCircumferentialM(const HexMesh& mesh,
                             const ModalMode& mode,
                             double z_min,
                             double z_max,
                             double& out_dominance) {
    double cos_sum[7] = {};
    double sin_sum[7] = {};
    double total_r2 = 0.0;

    for (uint32_t i = 0; i < mesh.numNodes(); ++i) {
        const Vec3d& p = mesh.nodes[i];
        if (p.z < z_min || p.z > z_max) continue;
        const double r = std::hypot(p.x, p.y);
        if (r < 1.0e-6) continue;
        const double ct = p.x / r;
        const double st = p.y / r;
        const double theta = std::atan2(p.y, p.x);
        const double ux = mode.phi[3u * i + 0u];
        const double uy = mode.phi[3u * i + 1u];
        const double ur = ux * ct + uy * st;
        total_r2 += ur * ur;
        for (int m = 0; m <= 6; ++m) {
            cos_sum[m] += ur * std::cos(static_cast<double>(m) * theta);
            sin_sum[m] += ur * std::sin(static_cast<double>(m) * theta);
        }
    }

    int best_m = 0;
    double best_p = -1.0;
    double sum_p = 0.0;
    for (int m = 0; m <= 6; ++m) {
        const double pm = (m == 0) ? (0.5 * cos_sum[0] * cos_sum[0])
                                   : (cos_sum[m] * cos_sum[m] + sin_sum[m] * sin_sum[m]);
        sum_p += pm;
        if (pm > best_p) {
            best_p = pm;
            best_m = m;
        }
    }
    out_dominance = (sum_p > 1.0e-30 && total_r2 > 1.0e-30) ? (best_p / sum_p) : 0.0;
    return best_m;
}

// ============================================================================
// Test 1: Thin 3D Cantilever Bending (Shear-Locking Proof)
// ============================================================================
bool runTest1Cantilever() {
    std::printf("\n=== TEST 1: Thin 3D Cantilever Bending (QM6/EAS-9 Shear-Locking Proof) ===\n");

    const double L = 0.250; // 250 mm
    const double b = 0.030; // 30 mm
    const double h = 0.005; // 5 mm
    const double F = -10.0; // -10 N transverse tip load in Z

    HexMaterial steel;
    steel.E = 211.0e9;
    steel.nu = 0.29;
    steel.rho = 7850.0;

    // Analytical Euler-Bernoulli + Timoshenko tip deflection
    const double I = b * h * h * h / 12.0;
    const double A = b * h;
    const double G = steel.E / (2.0 * (1.0 + steel.nu));
    const double kappa = 5.0 / 6.0;
    const double w_eb = (F * L * L * L) / (3.0 * steel.E * I);
    const double w_tim = w_eb + (F * L) / (kappa * G * A);

    auto runCase = [&](uint32_t nx, uint32_t ny, uint32_t nz, ElementFormulation form, const char* label) -> double {
        HexMesh mesh = HexMesh::makeBox(L, b, h, nx, ny, nz, steel);
        std::vector<DirichletBC> bcs;
        std::vector<uint32_t> tip_nodes;
        for (uint32_t i = 0; i < mesh.numNodes(); ++i) {
            if (mesh.nodes[i].x < 1.0e-9) {
                bcs.push_back({3u * i + 0u, 0.0});
                bcs.push_back({3u * i + 1u, 0.0});
                bcs.push_back({3u * i + 2u, 0.0});
            }
            if (mesh.nodes[i].x > L - 1.0e-9) {
                tip_nodes.push_back(i);
            }
        }

        // Consistent nodal force distribution across tip face (corner=1/4, edge=1/2, interior=1)
        std::vector<double> f_ext(mesh.numDofs(), 0.0);
        double w_sum = 0.0;
        std::vector<double> weights(tip_nodes.size(), 1.0);
        for (size_t k = 0; k < tip_nodes.size(); ++k) {
            const Vec3d& p = mesh.nodes[tip_nodes[k]];
            double wt = 1.0;
            if (p.y < 1.0e-9 || p.y > b - 1.0e-9) wt *= 0.5;
            if (p.z < 1.0e-9 || p.z > h - 1.0e-9) wt *= 0.5;
            weights[k] = wt;
            w_sum += wt;
        }
        for (size_t k = 0; k < tip_nodes.size(); ++k) {
            f_ext[3u * tip_nodes[k] + 2u] = F * (weights[k] / w_sum);
        }

        QuasistaticOptions opts;
        opts.formulation = form;
        QuasistaticResult r = solveQuasistatic(mesh, f_ext, bcs, opts);

        double tip_w = 0.0;
        for (size_t k = 0; k < tip_nodes.size(); ++k) {
            tip_w += r.u[3u * tip_nodes[k] + 2u] * (weights[k] / w_sum);
        }
        const double err_pct = 100.0 * (tip_w - w_tim) / std::abs(w_tim);
        std::printf("  %-26s | %2ux%ux%u | %4u DOFs | tip=%.5f mm (theory=%.5f mm, err=%+.2f%%) | res=%.2e | %.2f ms\n",
                    label, nx, ny, nz, r.num_dofs,
                    tip_w * 1e3, w_tim * 1e3, err_pct, r.relative_residual, r.solve_ms);
        return std::abs(err_pct);
    };

    const double err_qm6_1 = runCase(20, 4, 1, ElementFormulation::QM6_EAS9, "QM6/EAS-9 (1 hex thick)");
    const double err_qm6_2 = runCase(25, 4, 2, ElementFormulation::QM6_EAS9, "QM6/EAS-9 (2 hex thick)");
    const double err_q1_1  = runCase(20, 4, 1, ElementFormulation::Q1_Standard, "Plain Q1  (1 hex thick)");

    const bool pass = (err_qm6_1 <= 3.0) && (err_qm6_2 <= 3.0) && (err_q1_1 > 20.0);
    std::printf("  -> QM6 vs Timoshenko: 1-hex err=%.2f%%, 2-hex err=%.2f%% (plain Q1 locks at %.1f%% err) => %s\n",
                err_qm6_1, err_qm6_2, err_q1_1, pass ? "PASS" : "FAIL");
    return pass;
}

// ============================================================================
// Test 2: 3D Differential-Quench Sori Warp
// ============================================================================
bool runTest2SoriWarp() {
    std::printf("\n=== TEST 2: 3D Differential-Quench Sori Warp (+4.1%% Martensite Edge) ===\n");

    const double L = 0.250; // 250 mm along x
    const double W = 0.030; // 30 mm along y (y=0 cutting edge, y=W pearlite spine)
    const double t = 0.005; // 5 mm along z

    HexMaterial base;
    base.E = 211.0e9;
    base.nu = 0.29;
    base.rho = 7850.0;

    const uint32_t nx = 32;
    const uint32_t ny = 6; // bottom 2 rows (y in [0, 10 mm]) = martensite edge, top 4 rows = pearlite spine
    const uint32_t nz = 2;
    HexMesh mesh = HexMesh::makeBox(L, W, t, nx, ny, nz, base);

    const double dv_v = 0.041; // +4.1% volumetric martensite expansion
    for (auto& elem : mesh.elements) {
        double y_avg = 0.0;
        for (int a = 0; a < 8; ++a) y_avg += mesh.nodes[elem.nodes[a]].y;
        y_avg *= 0.125;
        if (y_avg < W / 3.0) {
            elem.mat.eigenstrain = SymMat6d::volumetric(dv_v);
        }
    }

    // Free-free quasistatic solve using automatic 3-2-1 isostatic kinematic pinning
    QuasistaticOptions opts;
    opts.formulation = ElementFormulation::QM6_EAS9;
    opts.auto_pin_rigid_body = true;

    QuasistaticResult r = solveQuasistatic(mesh, {}, {}, opts);

    // Measure centerline y-deflection at x = 0, x = L/4, x = L/2, x = 3L/4, x = L
    auto avgYDispAtX = [&](double x_target) -> double {
        double sum = 0.0;
        int cnt = 0;
        for (uint32_t i = 0; i < mesh.numNodes(); ++i) {
            if (std::abs(mesh.nodes[i].x - x_target) < 1.0e-7) {
                sum += r.u[3u * i + 1u];
                cnt++;
            }
        }
        return (cnt > 0) ? (sum / static_cast<double>(cnt)) : 0.0;
    };

    const double y0   = avgYDispAtX(0.0);
    const double y25  = avgYDispAtX(0.25 * L);
    const double y50  = avgYDispAtX(0.50 * L);
    const double y75  = avgYDispAtX(0.75 * L);
    const double y100 = avgYDispAtX(L);

    // Positive sori (edge-convex): endpoints deflect toward +y (spine) relative to mid-length (edge bows toward -y)
    const double sori_mid = 0.5 * (y0 + y100) - y50;
    const double sori_q1  = (0.75 * y0 + 0.25 * y100) - y25;
    const double sori_q3  = (0.25 * y0 + 0.75 * y100) - y75;

    // Analytical Euler-Bernoulli sagitta for piecewise-constant martensite in y in [0, W/3]
    const double eps0 = dv_v / 3.0;
    const double kappa_eb = (4.0 / 3.0) * (eps0 / W);
    const double sori_eb = kappa_eb * L * L / 8.0;
    const double err_pct = 100.0 * (sori_mid - sori_eb) / sori_eb;

    // Parabolic smoothness check: at quarter points, exact parabola gives 0.75 * sori_mid
    const double sym_err_pct = 100.0 * std::abs(sori_q1 - sori_q3) / std::max(1.0e-9, std::abs(sori_mid));
    const double parab_ratio = 0.5 * (sori_q1 + sori_q3) / std::max(1.0e-9, sori_mid);

    std::printf("  Mesh: %ux%ux%u (%u hexes, %u DOFs, factor nnz=%zu)\n",
                nx, ny, nz, mesh.numElements(), r.num_dofs, r.factor_nnz);
    std::printf("  Sori sagitta: %.3f mm (EB theory=%.3f mm, diff=%+.2f%%) | q1/q3 ratio=%.4f (parabola=0.7500), sym=%.3f%%\n",
                sori_mid * 1e3, sori_eb * 1e3, err_pct, parab_ratio, sym_err_pct);
    std::printf("  Unconstrained FP64 residual: %.3e | Timing: asm=%.2f ms, factor=%.2f ms, total=%.2f ms\n",
                r.relative_residual, r.assembly_ms, r.factor_ms, r.solve_ms);

    const bool pass = r.success &&
                      (sori_mid > 0.0) &&
                      (std::abs(err_pct) < 5.0) &&
                      (std::abs(parab_ratio - 0.75) < 0.03) &&
                      (r.relative_residual < 1.0e-11);
    std::printf("  -> 3D Sori Warp: %s\n", pass ? "PASS" : "FAIL");
    return pass;
}

// ============================================================================
// Test 3: Terwagne & Bush (2011) 3D Bronze Singing Bowl
// ============================================================================
bool runTest3SingingBowl() {
    std::printf("\n=== TEST 3: Terwagne & Bush (2011) 3D Bronze Singing Bowl ===\n");

    // Exact Terwagne & Bush (2011) Bowl 1 from game/recherche/glockenklang.md:
    // R = 7.5 cm (75 mm), t = 3.4 mm, mass = 690 g, E = 77 GPa, nu = 0.34, rho = 8600 kg/m^3, f(2,0) = 236 Hz.
    // Terwagne & Bush (2011) model Tibetan singing bowls as cylindrical bronze shells of radius R = 75 mm
    // and wall thickness t = 3.4 mm (Rayleigh cylindrical inextensional limit: f(2,0) = 237.1 Hz).
    // Here we build a 3D cylindrical-wall bronze singing bowl (R_mid = 75 mm, t = 3.4 mm, H = 50 mm,
    // mass = 689 g matching Terwagne's 690 g!) with QM6/EAS-9 solid hex elements.
    HexMaterial bronze;
    bronze.E = 77.0e9;
    bronze.nu = 0.34;
    bronze.rho = 8600.0;
    bronze.q_inv = 2.0e-4;

    const double R_mid = 0.075;
    const double t = 0.0034;
    const double H = 0.050;
    const uint32_t n_theta = 36;
    const uint32_t n_merid = 6;
    const uint32_t n_thick = 1;

    std::vector<ProfileStation> stations(n_merid + 1);
    for (uint32_t s = 0; s <= n_merid; ++s) {
        const double z = H * static_cast<double>(s) / static_cast<double>(n_merid);
        stations[s] = {R_mid - 0.5 * t, z, R_mid + 0.5 * t, z};
    }

    HexMesh bowl = HexMesh::makeRevolvedShell(stations, n_theta, n_thick, bronze);

    ModalOptions opts;
    opts.num_modes = 8;
    opts.formulation = ElementFormulation::QM6_EAS9;
    opts.mass_form = MassFormulation::Consistent;
    opts.free_free = true;
    opts.tol = 1.0e-9;

    ModalResult res = solveModal(bowl, {}, opts);

    std::printf("  Bowl mesh: %u hexes, %u DOFs, mass=%.0f g (Terwagne=690 g; R=%.1f mm, t=%.1f mm, H=%.0f mm)\n",
                bowl.numElements(), res.num_dofs, bowl.totalMass() * 1e3, R_mid * 1e3, t * 1e3, H * 1e3);
    std::printf("  Timing: asm=%.2f ms, factor=%.2f ms (nnz=%zu), lanczos=%.2f ms, total=%.2f ms (restarts=%u)\n",
                res.assembly_ms, res.factor_ms, res.factor_nnz, res.lanczos_ms, res.total_ms, res.restarts_used);

    double f20_a = 0.0, f20_b = 0.0;
    for (size_t k = 0; k < res.modes.size(); ++k) {
        double dom = 0.0;
        const int m = classifyCircumferentialM(bowl, res.modes[k], H - 0.015, H + 0.001, dom);
        std::printf("    mode %2zu: f = %7.2f Hz  (m=%d, dom=%.2f, zeta=%.2e, res=%.2e)\n",
                    k, res.modes[k].freq_hz, m, dom, res.modes[k].zeta, res.modes[k].residual);
        if (m == 2 && f20_a == 0.0) f20_a = res.modes[k].freq_hz;
        else if (m == 2 && f20_b == 0.0) f20_b = res.modes[k].freq_hz;
    }

    const double f20_avg = 0.5 * (f20_a + f20_b);
    const double target_hz = 236.0;
    const double err_pct = 100.0 * (f20_avg - target_hz) / target_hz;
    const double pair_split_cents = std::abs(centsDiff(f20_a, f20_b));

    // Also verify Rayleigh inextensional hemisphere (O-grid closed cap) as an extra sanity printout
    HexMesh hemi = HexMesh::makeSphericalBowl(0.0733, t, 0.5 * kPi, 36, 8, 1, bronze);
    ModalOptions h_opts = opts;
    h_opts.num_modes = 4;
    ModalResult h_res = solveModal(hemi, {}, h_opts);

    // Hit-point modal excitation: radial rim strike vs axial rim strike (for m=2 inextensional mode)
    const double hit_rad_0  = computeHitAmplitude(bowl, res.modes[0], {R_mid + 0.5 * t, 0.0, H}, {1.0, 0.0, 0.0});
    const double hit_rad_45 = computeHitAmplitude(bowl, res.modes[0], {(R_mid + 0.5 * t) * 0.7071, (R_mid + 0.5 * t) * 0.7071, H}, {0.7071, 0.7071, 0.0});
    const double hit_rim_rad = std::max(hit_rad_0, hit_rad_45);
    const double hit_rim_ax  = computeHitAmplitude(bowl, res.modes[0], {R_mid, 0.0, H}, {0.0, 0.0, 1.0});

    std::printf("  f(2,0) = %.2f / %.2f Hz (avg %.2f Hz vs Terwagne 236 Hz, err=%+.2f%%, pair split=%.3f ct)\n",
                f20_a, f20_b, f20_avg, err_pct, pair_split_cents);
    std::printf("  Closed O-grid hemisphere sanity check: f(2,0)=%.2f Hz (Rayleigh thin-shell 393.8 Hz, %.1f ms)\n",
                h_res.modes.empty() ? 0.0 : h_res.modes[0].freq_hz, h_res.total_ms);
    std::printf("  Hit coupling A_0: radial rim=%.3f vs axial rim=%.4f | damping zeta=%.2e (expected 1.00e-4)\n",
                hit_rim_rad, hit_rim_ax, res.modes[0].zeta);

    const bool pass = res.success &&
                      (std::abs(err_pct) <= 3.0) &&
                      (pair_split_cents < 0.1) &&
                      (hit_rim_rad > 5.0 * hit_rim_ax) &&
                      (std::abs(res.modes[0].zeta - 0.5 * bronze.q_inv) < 1.0e-6);
    std::printf("  -> Terwagne & Bush Singing Bowl: %s\n", pass ? "PASS" : "FAIL");
    return pass;
}

// ============================================================================
// Test 4: Perrin et al. (1983) 3D Taylor Bell + Crack Mode Splitting
// ============================================================================
std::vector<ProfileStation> buildPerrinTaylorBellProfile() {
    // Modern English Taylor true-harmonic bell profile matching Perrin, Charnley & DePont (1983):
    // Mouth diameter D = 702 mm (R_out = 351 mm), Height H = 566 mm, Mass ~ 214 kg.
    // Measured partials: Hum 293 Hz (0.500), Prime 586 Hz (1.000), Tierce 693 Hz (1.183),
    // Quint 883 Hz (1.507), Nominal 1172 Hz (2.000).
    struct Ctrl {
        double r_mid;
        double z_mid;
        double thick;
    };
    const std::vector<Ctrl> ctrl_mm = {
        {335.0,   6.0, 32.0}, // 0: lip (outer R = 351 mm -> D = 702 mm)
        {316.0,  34.0, 44.5}, // 1: lower sound bow
        {294.0,  68.0, 46.5}, // 2: sound bow peak (~46.5 mm -> tunes Nominal ~1172 Hz)
        {262.0, 112.0, 38.0}, // 3: upper sound bow
        {233.0, 162.0, 28.5}, // 4: lower waist transition
        {214.0, 218.0, 21.0}, // 5: lower waist
        {204.0, 276.0, 17.5}, // 6: mid waist
        {198.0, 334.0, 16.0}, // 7: upper waist
        {194.0, 392.0, 15.8}, // 8: lower shoulder
        {188.0, 444.0, 17.0}, // 9: shoulder
        {172.0, 486.0, 22.0}, // 10: upper shoulder curve
        {138.0, 518.0, 31.0}, // 11: outer crown dome
        { 96.0, 536.0, 37.0}, // 12: mid crown dome
        { 52.0, 546.0, 40.0}, // 13: crown boss (outer top z = 566 mm)
    };

    const size_t n = ctrl_mm.size();
    std::vector<ProfileStation> stations(n);
    for (size_t i = 0; i < n; ++i) {
        const size_t im = (i > 0) ? (i - 1) : i;
        const size_t ip = (i + 1 < n) ? (i + 1) : i;
        const double dr = ctrl_mm[ip].r_mid - ctrl_mm[im].r_mid;
        const double dz = ctrl_mm[ip].z_mid - ctrl_mm[im].z_mid;
        const double len = std::hypot(dr, dz);
        double nr = dz / len;
        double nz = -dr / len;
        if (i == 0) {
            nr = 1.0;
            nz = 0.0;
        } else if (i + 1 == n) {
            nr = 0.0;
            nz = 1.0;
        }
        const double ht = 0.5 * ctrl_mm[i].thick;
        stations[i].r_in  = (ctrl_mm[i].r_mid - ht * nr) * 1.0e-3;
        stations[i].z_in  = (ctrl_mm[i].z_mid - ht * nz) * 1.0e-3;
        stations[i].r_out = (ctrl_mm[i].r_mid + ht * nr) * 1.0e-3;
        stations[i].z_out = (ctrl_mm[i].z_mid + ht * nz) * 1.0e-3;
    }
    return stations;
}

bool runTest4PerrinBell() {
    std::printf("\n=== TEST 4: Perrin et al. (1983) 3D Taylor Bell + Crack Mode Splitting ===\n");

    HexMaterial bell_bronze;
    bell_bronze.E = 103.0e9;
    bell_bronze.nu = 0.34;
    bell_bronze.rho = 8850.0;
    bell_bronze.q_inv = 1.5e-4;

    const auto stations = buildPerrinTaylorBellProfile();
    const uint32_t n_theta = 36;
    const uint32_t n_thick = 1;

    HexMesh bell = HexMesh::makeRevolvedShell(stations, n_theta, n_thick, bell_bronze);

    ModalOptions opts;
    opts.num_modes = 12; // Captures all 5 classic bell partial pairs (Hum, Prime, Tierce, Quint, Nominal) + m=1
    opts.formulation = ElementFormulation::QM6_EAS9;
    opts.mass_form = MassFormulation::Consistent;
    opts.free_free = true;
    opts.tol = 1.0e-9;

    ModalResult intact = solveModal(bell, {}, opts);

    std::printf("  Intact Bell: %u hexes, %u DOFs, mass=%.1f kg (Perrin=214 kg), D_lip=%.0f mm, H=%.0f mm\n",
                bell.numElements(), intact.num_dofs, bell.totalMass(),
                stations[0].r_out * 2e3, stations.back().z_out * 1e3);
    std::printf("  Timing: asm=%.2f ms, factor=%.2f ms (nnz=%zu), lanczos=%.2f ms, total=%.2f ms (restarts=%u)\n",
                intact.assembly_ms, intact.factor_ms, intact.factor_nnz, intact.lanczos_ms, intact.total_ms, intact.restarts_used);

    // Group modes by circumferential wave number m using Fourier projection near the sound bow/lip
    struct ModePair {
        int m = 0;
        double f1 = 0.0;
        double f2 = 0.0;
    };
    std::vector<ModePair> m2_pairs, m3_pairs, m4_pairs;

    for (size_t k = 0; k < intact.modes.size(); ++k) {
        double dom = 0.0;
        const int m = classifyCircumferentialM(bell, intact.modes[k], -0.01, 0.14, dom);
        std::printf("    mode %2zu: f = %7.2f Hz  (m=%d, dom=%.2f, res=%.2e)\n",
                    k, intact.modes[k].freq_hz, m, dom, intact.modes[k].residual);
    }

    auto collectPairs = [&](const ModalResult& mr,
                            double min_dom,
                            std::vector<ModePair>& out_m2,
                            std::vector<ModePair>& out_m3,
                            std::vector<ModePair>& out_m4) {
        std::vector<double> f_m2, f_m3, f_m4;
        for (const auto& md : mr.modes) {
            double dom = 0.0;
            const int m = classifyCircumferentialM(bell, md, -0.01, 0.14, dom);
            if (dom < min_dom) continue;
            if (m == 2) f_m2.push_back(md.freq_hz);
            else if (m == 3) f_m3.push_back(md.freq_hz);
            else if (m == 4) f_m4.push_back(md.freq_hz);
        }
        for (size_t i = 0; i + 1 < f_m2.size(); i += 2) out_m2.push_back({2, f_m2[i], f_m2[i + 1]});
        for (size_t i = 0; i + 1 < f_m3.size(); i += 2) out_m3.push_back({3, f_m3[i], f_m3[i + 1]});
        for (size_t i = 0; i + 1 < f_m4.size(); i += 2) out_m4.push_back({4, f_m4[i], f_m4[i + 1]});
    };

    collectPairs(intact, 0.5, m2_pairs, m3_pairs, m4_pairs);

    if (m2_pairs.size() < 2 || m3_pairs.size() < 2 || m4_pairs.empty()) {
        std::printf("  ERROR: Missing expected bell partial families (m2=%zu, m3=%zu, m4=%zu)\n",
                    m2_pairs.size(), m3_pairs.size(), m4_pairs.size());
        return false;
    }

    const double f_hum     = 0.5 * (m2_pairs[0].f1 + m2_pairs[0].f2);
    const double f_prime   = 0.5 * (m2_pairs[1].f1 + m2_pairs[1].f2);
    const double f_tierce  = 0.5 * (m3_pairs[0].f1 + m3_pairs[0].f2);
    const double f_quint   = 0.5 * (m3_pairs[1].f1 + m3_pairs[1].f2);
    const double f_nominal = 0.5 * (m4_pairs[0].f1 + m4_pairs[0].f2);

    const double r_hum    = 2.0 * f_hum / f_nominal;
    const double r_prime  = 2.0 * f_prime / f_nominal;
    const double r_tierce = 2.0 * f_tierce / f_nominal;
    const double r_quint  = 2.0 * f_quint / f_nominal;

    // Perrin et al. (1983) measured ratios (Nominal = 2.000): 0.500, 1.000, 1.183, 1.507
    const double err_hum    = 100.0 * (r_hum - 0.500) / 0.500;
    const double err_prime  = 100.0 * (r_prime - 1.000) / 1.000;
    const double err_tierce = 100.0 * (r_tierce - 1.183) / 1.183;
    const double err_quint  = 100.0 * (r_quint - 1.507) / 1.507;

    std::printf("\n  Intact Partial Ratios (Nominal = 2.000, Nominal=%.1f Hz vs Perrin 1172 Hz):\n", f_nominal);
    std::printf("    Hum     (m=2,1): %7.1f Hz | ratio=%.3f (Perrin 0.500, err=%+.2f%%) | intact split=%.3f ct\n",
                f_hum, r_hum, err_hum, std::abs(centsDiff(m2_pairs[0].f1, m2_pairs[0].f2)));
    std::printf("    Prime   (m=2,2): %7.1f Hz | ratio=%.3f (Perrin 1.000, err=%+.2f%%) | intact split=%.3f ct\n",
                f_prime, r_prime, err_prime, std::abs(centsDiff(m2_pairs[1].f1, m2_pairs[1].f2)));
    std::printf("    Tierce  (m=3,1): %7.1f Hz | ratio=%.3f (Perrin 1.183, err=%+.2f%%) | intact split=%.3f ct\n",
                f_tierce, r_tierce, err_tierce, std::abs(centsDiff(m3_pairs[0].f1, m3_pairs[0].f2)));
    std::printf("    Quint   (m=3,2): %7.1f Hz | ratio=%.3f (Perrin 1.507, err=%+.2f%%) | intact split=%.3f ct\n",
                f_quint, r_quint, err_quint, std::abs(centsDiff(m3_pairs[1].f1, m3_pairs[1].f2)));
    std::printf("    Nominal (m=4,1): %7.1f Hz | ratio=2.000 (Perrin 2.000)\n", f_nominal);

    // Now introduce a localized 3D meridional crack zone (D = 0.99) at theta ~ 0 from lip up ~120 mm!
    HexMesh cracked_bell = bell;
    uint32_t cracked_elems = 0;
    for (auto& el : cracked_bell.elements) {
        Vec3d c{0.0, 0.0, 0.0};
        for (int a = 0; a < 8; ++a) c = c + cracked_bell.nodes[el.nodes[a]];
        c = c * 0.125;
        const double theta = std::atan2(c.y, c.x);
        if (theta >= 0.0 && theta < (2.0 * kPi / static_cast<double>(n_theta)) && c.z < 0.12) {
            el.mat.damage = 0.99;
            el.mat.q_inv = 2.0e-2; // Local crack friction damping
            cracked_elems++;
        }
    }

    ModalOptions crack_opts = opts;
    crack_opts.num_modes = 16;
    ModalResult cracked = solveModal(cracked_bell, {}, crack_opts);

    // Match split cracked mode pairs to intact doublets via exact M-weighted MAC (Modal Assurance Criterion)
    SparseSymCSC K_tmp, M_bell;
    assembleSystem(bell, K_tmp, &M_bell, nullptr, nullptr, opts.formulation, opts.mass_form);

    auto findSplitPairByMAC = [&](size_t intact_idx_a, size_t intact_idx_b, double& f_lo, double& f_hi, double& mac_sum_out) -> bool {
        const auto& pa = intact.modes[intact_idx_a].phi;
        const auto& pb = intact.modes[intact_idx_b].phi;
        std::vector<double> mpa(pa.size(), 0.0), mpb(pb.size(), 0.0);
        M_bell.matvec(pa.data(), mpa.data());
        M_bell.matvec(pb.data(), mpb.data());

        std::vector<std::pair<double, size_t>> scores;
        scores.reserve(cracked.modes.size());
        for (size_t k = 0; k < cracked.modes.size(); ++k) {
            const auto& ck = cracked.modes[k].phi;
            double ca = 0.0, cb = 0.0;
            for (size_t i = 0; i < ck.size(); ++i) {
                ca += ck[i] * mpa[i];
                cb += ck[i] * mpb[i];
            }
            scores.push_back({ca * ca + cb * cb, k});
        }
        std::sort(scores.begin(), scores.end(), [](const auto& x, const auto& y) { return x.first > y.first; });
        if (scores.size() < 2 || scores[1].first < 0.25) return false;
        const double fa = cracked.modes[scores[0].second].freq_hz;
        const double fb = cracked.modes[scores[1].second].freq_hz;
        f_lo = std::min(fa, fb);
        f_hi = std::max(fa, fb);
        mac_sum_out = scores[0].first + scores[1].first;
        return true;
    };

    double c_hum_lo = 0.0, c_hum_hi = 0.0, mac_hum = 0.0;
    double c_prm_lo = 0.0, c_prm_hi = 0.0, mac_prm = 0.0;
    double c_trc_lo = 0.0, c_trc_hi = 0.0, mac_trc = 0.0;
    const bool found_pairs = findSplitPairByMAC(0, 1, c_hum_lo, c_hum_hi, mac_hum) &&
                             findSplitPairByMAC(2, 3, c_prm_lo, c_prm_hi, mac_prm) &&
                             findSplitPairByMAC(4, 5, c_trc_lo, c_trc_hi, mac_trc);
    if (!found_pairs) {
        std::printf("  ERROR: Failed to match cracked bell mode pairs via M-MAC\n");
        return false;
    }

    const double split_hum    = std::abs(centsDiff(c_hum_lo, c_hum_hi));
    const double split_prime  = std::abs(centsDiff(c_prm_lo, c_prm_hi));
    const double split_tierce = std::abs(centsDiff(c_trc_lo, c_trc_hi));

    std::printf("\n  Cracked Bell (%u damaged hexes, D=0.99, theta=0, z<120 mm) | total=%.2f ms:\n",
                cracked_elems, cracked.total_ms);
    std::printf("    Hum    (m=2): %.2f / %.2f Hz -> split = %.1f cents (MAC=%.2f, zeta=%.2e vs intact %.2e)\n",
                c_hum_lo, c_hum_hi, split_hum, mac_hum, cracked.modes[0].zeta, intact.modes[0].zeta);
    std::printf("    Prime  (m=2): %.2f / %.2f Hz -> split = %.1f cents (MAC=%.2f)\n",
                c_prm_lo, c_prm_hi, split_prime, mac_prm);
    std::printf("    Tierce (m=3): %.2f / %.2f Hz -> split = %.1f cents (MAC=%.2f)\n",
                c_trc_lo, c_trc_hi, split_tierce, mac_trc);

    const bool ratios_ok = (std::abs(err_hum) <= 5.0) &&
                           (std::abs(err_prime) <= 5.0) &&
                           (std::abs(err_tierce) <= 5.0) &&
                           (std::abs(err_quint) <= 5.0);
    const bool intact_deg_ok = std::abs(centsDiff(m2_pairs[0].f1, m2_pairs[0].f2)) < 0.5 &&
                               std::abs(centsDiff(m3_pairs[0].f1, m3_pairs[0].f2)) < 0.5;
    const bool split_ok = (split_hum >= 6.0) && (split_tierce >= 6.0);

    const bool pass = intact.success && cracked.success && ratios_ok && intact_deg_ok && split_ok;
    std::printf("  -> Perrin Taylor Bell & Crack Splitting: %s\n", pass ? "PASS" : "FAIL");
    return pass;
}

} // namespace

int main() {
    std::printf("======================================================================\n");
    std::printf(" 3D Wilson-Taylor QM6 / EAS-9 Hex FEM & Modal Acoustics Verification\n");
    std::printf("======================================================================\n");

    const bool t1 = runTest1Cantilever();
    const bool t2 = runTest2SoriWarp();
    const bool t3 = runTest3SingingBowl();
    const bool t4 = runTest4PerrinBell();

    std::printf("\n======================================================================\n");
    std::printf(" SUMMARY: Test1=%s | Test2=%s | Test3=%s | Test4=%s\n",
                t1 ? "PASS" : "FAIL",
                t2 ? "PASS" : "FAIL",
                t3 ? "PASS" : "FAIL",
                t4 ? "PASS" : "FAIL");
    std::printf("======================================================================\n");

    return (t1 && t2 && t3 && t4) ? 0 : 1;
}
