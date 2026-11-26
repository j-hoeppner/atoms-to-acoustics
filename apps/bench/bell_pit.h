#pragma once

// ============================================================================
// Bench 2: "The 3D Bell Pit" — Interactive Strickle-Board Mould Designer
//          + 5-Step Guided Casting (Mould -> Vent -> Pour -> Break -> Ring)
//          + Real 3D Revolved Bronze Bell (Perrin-Taylor Parametric Profile)
//          + All 18 Historical Commissions (cards/commissions/levels.txt)
//          + Real 3D Cylindrical Luftpfeifen Air Vents + Animated Molten Pour
//          + Persistent Async 3D QM6/EAS-9 Modal Worker (Zero UI-Thread Stalls)
// ============================================================================
// Included inside namespace bench in apps/bench/main.cpp after shared math,
// vertex structs, OrbitCamera, resolveAssetPath, and appendBox.
// Requires "engine/levels.h" and <condition_variable> at global scope.

struct CuSnKineticsParams {
    double x_ref_wt = 20.0;
    double rho0 = 8850.0;
    double E_ref = 103.0e9;
    double nu = 0.34;
    double cp = 370.0;
    double k_cond = 45.0;
    double T_solidus_K = 1071.0;
    double T_liquidus_K = 1163.0;
    double L_fusion = 185000.0;
    double x_alpha_max = 13.5;
    double x_alpha_scheil = 10.5;
    double x_delta_stoich = 32.6;
    double Gc_alpha_10 = 45000.0;
    double Gc_bell_20 = 2500.0;
    double Gc_brittle_25 = 350.0;
    double q_inv_alpha_10 = 0.00045;
    double q_inv_bell_20 = 0.00015;
};

enum class BellStage : int {
    Moulding   = 0, // Step 1: Shape custom loam core & cavity with 2D/3D Strickle-Board
    Venting    = 1, // Step 2: Enclosed baked loam cope; bore 3D Luftpfeifen air vents
    Pouring    = 2, // Step 3: Animated molten bronze arc + bottom-to-top fill + vent steam
    BreakMould = 3, // Step 4: Gantry lifts & breaks open baked loam cope revealing custom bell
    RingTune   = 4, // Step 5: Strike YOUR custom cast bell & inspect Perrin 5-partial pitch
};

// 5 Draggable Strickle-Board Control Handles (defaults = exact Perrin-Taylor 1983 profile!)
struct BellStrickleParams {
    float mouth_radius_mm    = 351.0f; // Lip outer radius [260..440 mm]
    float soundbow_thick_mm  = 46.5f;  // Soundbow peak wall thickness [24..78 mm]
    float waist_radius_mm    = 204.0f; // Mid-waist centerline radius [145..285 mm]
    float shoulder_radius_mm = 188.0f; // Shoulder centerline radius [130..265 mm]
    float bell_height_mm     = 566.0f; // Overall crown outer height [420..720 mm]

    static BellStrickleParams presetGloriosa() noexcept {
        return {351.0f, 46.5f, 204.0f, 188.0f, 566.0f};
    }
    static BellStrickleParams presetTheophilus() noexcept {
        // Tall Romanesque beehive bell (narrower mouth, fuller waist, taller dome)
        return {312.0f, 38.0f, 232.0f, 214.0f, 645.0f};
    }
    static BellStrickleParams presetLiberty() noexcept {
        // Wide flared soundbow, thick heavy rim (historically brittle 25% Sn)
        return {392.0f, 54.5f, 218.0f, 198.0f, 535.0f};
    }
};

struct BellVent3D {
    float theta = 0.0f;      // Azimuth around bell [rad]
    float station_u = 0.78f; // Normalized height along dome [0..1] (shoulder..crown)
    float radius_m = 0.011f; // Physical vent bore radius [m] (visual scaled)
};

struct BellElemState {
    double T_K = 295.15;
    double f_liq = 0.0;
    double f_alpha = 0.57;
    double f_delta = 0.43;
    double porosity = 0.005;
    double damage = 0.0;
    double ln_d_um = 3.80; // ~45 um cast dendrites
};

struct PerrinPartials {
    double f_hum = 293.0;
    double f_prime = 586.0;
    double f_tierce = 693.0;
    double f_quint = 883.0;
    double f_nominal = 1172.0;
    double hum_lo = 293.0, hum_hi = 293.0, hum_split_ct = 0.0;
    double prime_lo = 586.0, prime_hi = 586.0, prime_split_ct = 0.0;
    double tierce_lo = 693.0, tierce_hi = 693.0, tierce_split_ct = 0.0;
    double hum_zeta = 7.5e-5;
    double solve_ms = 0.0;
    bool valid = false;
};

// Parametric 14-station bell profile anchored to exact Perrin, Charnley & DePont (1983) Taylor profile.
// At default BellStrickleParams (351, 46.5, 204, 188, 566), reproduces the exact reference profile!
inline std::vector<engine::fem3d::ProfileStation> buildStationsFromStrickle(const BellStrickleParams& p) {
    struct Ctrl {
        double r_mid;
        double z_mid;
        double thick;
    };
    const std::vector<Ctrl> base_mm = {
        {335.0,   6.0, 32.0}, // 0: lip (outer R = 351 mm -> D = 702 mm)
        {316.0,  34.0, 44.5}, // 1: lower sound bow
        {294.0,  68.0, 46.5}, // 2: sound bow peak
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

    const double mouth_scale = std::clamp(static_cast<double>(p.mouth_radius_mm) / 351.0, 0.72, 1.28);
    const double bow_t_scale = std::clamp(static_cast<double>(p.soundbow_thick_mm) / 46.5, 0.50, 1.72);
    const double waist_scale = std::clamp(static_cast<double>(p.waist_radius_mm) / 204.0, 0.70, 1.42);
    const double shldr_scale = std::clamp(static_cast<double>(p.shoulder_radius_mm) / 188.0, 0.68, 1.45);
    const double height_scale = std::clamp(static_cast<double>(p.bell_height_mm) / 566.0, 0.72, 1.32);

    const size_t n = base_mm.size();
    std::vector<Ctrl> ctrl_mm(n);
    for (size_t i = 0; i < n; ++i) {
        const double u = static_cast<double>(i) / static_cast<double>(n - 1u);
        // Smooth radial blend weights across Mouth (0..3), Waist (4..7), Shoulder/Crown (8..13)
        double r_sc = 1.0;
        if (i <= 2u) {
            const double t = static_cast<double>(i) / 3.0;
            r_sc = mouth_scale * (1.0 - 0.18 * t) + waist_scale * (0.18 * t);
        } else if (i <= 6u) {
            const double t = static_cast<double>(i - 2u) / 4.0;
            const double s = t * t * (3.0 - 2.0 * t);
            r_sc = mouth_scale * (1.0 - s) + waist_scale * s;
        } else if (i <= 9u) {
            const double t = static_cast<double>(i - 6u) / 3.0;
            const double s = t * t * (3.0 - 2.0 * t);
            r_sc = waist_scale * (1.0 - s) + shldr_scale * s;
        } else {
            // Crown smoothly follows shoulder scale
            r_sc = shldr_scale;
        }

        // Soundbow thickness handle emphasizes stations 0..4 strongly and tapers gently into waist/crown
        const double w_bow = std::exp(-0.5 * ((u - 0.15) / 0.22) * ((u - 0.15) / 0.22));
        const double t_sc = 1.0 + (bow_t_scale - 1.0) * (0.22 + 0.78 * w_bow);

        ctrl_mm[i].r_mid = std::max(28.0, base_mm[i].r_mid * r_sc);
        ctrl_mm[i].z_mid = base_mm[i].z_mid * height_scale;
        ctrl_mm[i].thick = std::clamp(base_mm[i].thick * t_sc, 9.0, 88.0);
    }

    std::vector<engine::fem3d::ProfileStation> st(n);
    for (size_t i = 0; i < n; ++i) {
        const size_t im = (i > 0) ? (i - 1) : i;
        const size_t ip = (i + 1 < n) ? (i + 1) : i;
        const double dr = ctrl_mm[ip].r_mid - ctrl_mm[im].r_mid;
        const double dz = ctrl_mm[ip].z_mid - ctrl_mm[im].z_mid;
        const double len = std::max(std::hypot(dr, dz), 1e-6);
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
        st[i].r_in  = std::max(12.0, ctrl_mm[i].r_mid - ht * nr) * 1.0e-3;
        st[i].z_in  = std::max(0.0,  ctrl_mm[i].z_mid - ht * nz) * 1.0e-3;
        st[i].r_out = std::max(st[i].r_in * 1000.0 + 8.0, ctrl_mm[i].r_mid + ht * nr) * 1.0e-3;
        st[i].z_out = std::max(0.0,  ctrl_mm[i].z_mid + ht * nz) * 1.0e-3;
    }
    return st;
}

inline std::vector<engine::fem3d::ProfileStation> buildPerrinTaylorStations() {
    return buildStationsFromStrickle(BellStrickleParams::presetGloriosa());
}

inline double bellCentsDiff(double f1, double f2) noexcept {
    if (f1 <= 1e-6 || f2 <= 1e-6) return 0.0;
    return 1200.0 * std::log2(f2 / f1);
}

inline int classifyBellModeM(const engine::fem3d::HexMesh& mesh,
                             const engine::fem3d::ModalMode& mode,
                             double z_min,
                             double z_max,
                             double& out_dom) {
    double cos_sum[7] = {};
    double sin_sum[7] = {};
    double total_r2 = 0.0;
    for (uint32_t i = 0; i < mesh.numNodes(); ++i) {
        const auto& p = mesh.nodes[i];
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
    out_dom = (sum_p > 1.0e-30 && total_r2 > 1.0e-30) ? (best_p / sum_p) : 0.0;
    return best_m;
}

class BellPitSim {
public:
    static constexpr uint32_t kNTheta = 36u;
    static constexpr uint32_t kNThick = 1u;
    static constexpr float kVisScale = 0.46f;      // 702 mm mouth -> 323 mm in 3D pit scene
    static constexpr float kPitFloorY = -0.055f;   // Recessed bell pit hearth floor Y [m]

    explicit BellPitSim(engine::audio::ModalAudioEngine* shared_audio, bool sync_init = true)
        : audio_(shared_audio) {
        loadCuSnCard();
        loadHistoricalCommissions();
        strickle_ = BellStrickleParams::presetGloriosa();
        strickle_preset_ = 0;
        stations_ = buildStationsFromStrickle(strickle_);
        buildBaseBellMesh();
        startPersistentWorker();

        // Start on Erfurt 1497 Gloriosa (or first historical commission)
        int default_idx = 0;
        for (int i = 0; i < static_cast<int>(commissions_.size()); ++i) {
            if (commissions_[i].id == "erfurt-1497") {
                default_idx = i;
                break;
            }
        }
        selectCommission(default_idx, false);
        resetBellPit(sync_init);
    }

    ~BellPitSim() {
        stopWorkers();
    }

    BellPitSim(const BellPitSim&) = delete;
    BellPitSim& operator=(const BellPitSim&) = delete;

    void stopWorkers() {
        {
            std::lock_guard<std::mutex> lk(worker_mtx_);
            worker_stop_ = true;
            has_pending_job_ = false;
        }
        worker_cv_.notify_all();
        if (worker_thread_.joinable()) worker_thread_.join();
    }

    // Wait for any queued/in-flight modal solve to finish (ONLY used by headless autoplay & sync tests!)
    void waitWorkersIdle() {
        std::unique_lock<std::mutex> lk(worker_mtx_);
        worker_done_cv_.wait(lk, [&]() { return !worker_busy_ && !has_pending_job_; });
    }

    // Select historical commission by index (wraps across all playable bell commissions)
    void selectCommission(int idx, bool trigger_solve = true) {
        if (commissions_.empty()) return;
        const int n = static_cast<int>(commissions_.size());
        commission_idx_ = ((idx % n) + n) % n;
        const auto& L = commissions_[static_cast<size_t>(commission_idx_)];
        targets_.assign(L.bells.size(), engine::TargetState{});
        last_judge_ = {};

        // Set realistic alloy tin recipe from commission
        if (L.tin > 1.0f) {
            tin_wt_pct_ = std::clamp(static_cast<double>(L.tin), 10.0, 25.0);
        } else if (L.id == "liberty-1753") {
            tin_wt_pct_ = 25.0; // Liberty Bell 1975 assay: ~25% brittle tin!
        } else {
            tin_wt_pct_ = 20.0;
        }
        recomputeAllAlloyPhases();
        if (trigger_solve) {
            requestAsyncModal();
        }
    }

    void nextCommission() { selectCommission(commission_idx_ + 1, true); }
    void prevCommission() { selectCommission(commission_idx_ - 1, true); }

    // Interactive Strickle-Board profile update (0.1 ms rebuild + coalesced async 3D QM6 modal solve!)
    void setStrickleParams(const BellStrickleParams& p, int preset_idx = 3, bool sync_modal = false) {
        strickle_ = p;
        strickle_preset_ = preset_idx;
        stations_ = buildStationsFromStrickle(strickle_);
        buildBaseBellMesh();
        {
            std::lock_guard<std::mutex> lk(modal_mtx_);
            has_intact_ref_ = false;
        }
        if (elems_.size() != base_mesh_.numElements()) {
            elems_.assign(base_mesh_.numElements(), BellElemState{});
        }
        applyCrackField();
        recomputePorosityFromVents();
        if (sync_modal) {
            solveModalSync();
        } else {
            requestAsyncModal();
        }
    }

    void applyStricklePreset(int preset_idx, bool sync_modal = false) {
        if (preset_idx == 0) {
            setStrickleParams(BellStrickleParams::presetGloriosa(), 0, sync_modal);
        } else if (preset_idx == 1) {
            setStrickleParams(BellStrickleParams::presetTheophilus(), 1, sync_modal);
        } else if (preset_idx == 2) {
            setTinPct(25.0, false);
            setStrickleParams(BellStrickleParams::presetLiberty(), 2, sync_modal);
        } else {
            strickle_preset_ = 3;
        }
    }

    // 5-Step Guided Casting Flow transitions
    void enterStage(BellStage st) {
        stage_ = st;
        if (st == BellStage::Moulding) {
            pour_active_ = false;
            show_cope_ = false;
            cope_lift_ = 1.0f;
            cope_lift_target_ = 1.0f;
        } else if (st == BellStage::Venting) {
            pour_active_ = false;
            show_cope_ = true;
            cope_lift_ = 0.0f;
            cope_lift_target_ = 0.0f;
        } else if (st == BellStage::Pouring) {
            startPour();
        } else if (st == BellStage::BreakMould) {
            breakClayMould();
        } else if (st == BellStage::RingTune) {
            pour_active_ = false;
            pour_fill_ = 1.0;
            cope_lift_target_ = 1.0f;
            if (cope_lift_ >= 0.98f) show_cope_ = false;
        }
    }

    // Step 4: Smoothly hoist & break open the baked clay cope revealing YOUR custom bell!
    void breakClayMould() {
        stage_ = BellStage::BreakMould;
        pour_active_ = false;
        pour_fill_ = 1.0;
        cope_lift_target_ = 1.0f;
        // Cool any residual liquid to gleaming cast solid if user breaks early after pour
        for (auto& e : elems_) {
            if (e.T_K > 820.0) e.T_K = 440.0;
        }
        recomputeAllAlloyPhases();
        requestAsyncModal();
    }

    void resetBellPit(bool sync_modal = false) {
        tin_wt_pct_ = std::clamp(tin_wt_pct_, 10.0, 25.0);
        cracked_ = false;
        stage_ = BellStage::Moulding;
        show_cope_ = true;
        cope_lift_ = 0.0f;
        cope_lift_target_ = 0.0f;
        pour_active_ = false;
        pour_fill_ = 1.0;
        sim_speed_ = 1.0f;
        strike_timer_ = 0.0;
        strike_amp_ = 0.0;
        strickle_angle_ = 0.35f;
        fx_particles_.clear();
        vents_.clear();

        // Start with 4 symmetric 3D Luftpfeifen air vents ready (or user can add more!)
        for (int i = 0; i < 4; ++i) {
            const float th = 0.38f + static_cast<float>(i) * (0.5f * kPi);
            vents_.push_back({th, 0.78f, 0.0115f});
        }

        elems_.assign(base_mesh_.numElements(), BellElemState{});
        for (auto& e : elems_) {
            e.T_K = 295.15;
            e.f_liq = 0.0;
            e.damage = 0.0;
            e.ln_d_um = 3.75;
        }
        recomputeAllAlloyPhases();
        recomputePorosityFromVents();
        probe_elem_ = std::min<uint32_t>(2u * kNTheta + 2u, base_mesh_.numElements() - 1u);

        if (sync_modal) {
            solveModalSync();
        } else {
            // Never block UI thread on reset!
            requestAsyncModal();
        }
    }

    // Punch a real 3D cylindrical Luftpfeife air vent through the continuous 3D dome cope!
    void punchVent(float custom_theta = -100.0f) {
        stage_ = BellStage::Venting;
        show_cope_ = true;
        cope_lift_ = 0.0f;
        cope_lift_target_ = 0.0f;
        if (vents_.size() >= 8u) {
            // Cycle back to 1 vent if already full at 8 so user can compare 0/1 vs 4/8 vents!
            vents_.clear();
        }
        float th = custom_theta;
        if (th < -50.0f) {
            static constexpr float kPresetAngles[8] = {
                0.38f, 1.95f, 3.52f, 5.09f, 1.16f, 2.73f, 4.30f, 5.87f
            };
            th = kPresetAngles[vents_.size() % 8u];
        }
        const float u = (vents_.size() % 2u == 0u) ? 0.78f : 0.86f;
        vents_.push_back({th, u, 0.0115f});
        recomputePorosityFromVents();
        requestAsyncModal();
    }

    void clearVents() {
        vents_.clear();
        recomputePorosityFromVents();
        requestAsyncModal();
    }

    // Step 3: Pour glowing molten Cu-Sn bronze into the 3D loam bell mould!
    void startPour() {
        stage_ = BellStage::Pouring;
        pour_active_ = true;
        pour_fill_ = 0.02;
        show_cope_ = true;
        cope_lift_ = 0.0f;
        cope_lift_target_ = 0.0f;
        cracked_ = false;
        const double T_pour = 1423.15; // 1150 C glowing liquid bronze
        for (auto& e : elems_) {
            e.T_K = T_pour;
            e.f_liq = 1.0;
            e.damage = 0.0;
        }
        recomputePorosityFromVents();
        recomputeAllAlloyPhases();
        modal_dirty_ = true;
    }

    void adjustTinPct(double delta_wt) {
        setTinPct(tin_wt_pct_ + delta_wt, false);
    }

    void setTinPct(double wt, bool sync_solve = false) {
        tin_wt_pct_ = std::clamp(wt, 10.0, 25.0);
        recomputeAllAlloyPhases();
        if (sync_solve) solveModalSync();
        else requestAsyncModal();
    }

    void toggleCrack(bool sync_solve = false) {
        setCracked(!cracked_, sync_solve);
    }

    void setCracked(bool crack_on, bool sync_solve = false) {
        cracked_ = crack_on;
        applyCrackField();
        if (cracked_ && audio_) {
            (void)audio_->triggerCrackPing(1.05f, 3450.0f, 0.0f);
        }
        if (sync_solve) {
            solveModalSync();
        } else {
            requestAsyncModal();
        }
    }

    void toggleCope() noexcept {
        if (show_cope_ && cope_lift_target_ < 0.5f) {
            breakClayMould();
        } else {
            show_cope_ = true;
            cope_lift_ = 0.0f;
            cope_lift_target_ = 0.0f;
            if (stage_ == BellStage::BreakMould || stage_ == BellStage::RingTune) {
                stage_ = BellStage::Venting;
            }
        }
    }
    void setShowCope(bool v) noexcept {
        show_cope_ = v;
        cope_lift_ = v ? 0.0f : 1.0f;
        cope_lift_target_ = cope_lift_;
    }
    void setSimSpeed(float s) noexcept { sim_speed_ = std::clamp(s, 1.0f, 500.0f); }

    double liquidusK() const noexcept {
        return 1358.0 - 8.15 * tin_wt_pct_ - 0.08 * tin_wt_pct_ * tin_wt_pct_;
    }

    double solidusK() const noexcept {
        return (tin_wt_pct_ < kin_.x_alpha_max) ? (1358.0 - 21.2 * tin_wt_pct_) : kin_.T_solidus_K;
    }

    double eqDeltaFrac() const noexcept {
        return std::clamp((tin_wt_pct_ - kin_.x_alpha_scheil) / (kin_.x_delta_stoich - kin_.x_alpha_scheil), 0.0, 0.78);
    }

    double alloyGc() const noexcept {
        if (tin_wt_pct_ <= 20.0) {
            const double u = std::clamp((tin_wt_pct_ - 10.0) / 10.0, 0.0, 1.0);
            return kin_.Gc_alpha_10 * std::pow(kin_.Gc_bell_20 / kin_.Gc_alpha_10, u);
        }
        const double u = std::clamp((tin_wt_pct_ - 20.0) / 5.0, 0.0, 1.0);
        return kin_.Gc_bell_20 * std::pow(kin_.Gc_brittle_25 / kin_.Gc_bell_20, u);
    }

    double alloyQInv() const noexcept {
        const double u = std::clamp((tin_wt_pct_ - 10.0) / 10.0, 0.0, 1.0);
        return kin_.q_inv_alpha_10 + (kin_.q_inv_bell_20 - kin_.q_inv_alpha_10) * u;
    }

    // Advance 3D bell strickle sweep, pouring fill, solidification, cope lift, vent steam & modal vibration
    void stepPhysics(double wall_dt) {
        const double clamped_wall = std::clamp(wall_dt, 0.0, 0.05);
        const double phys_dt = clamped_wall * static_cast<double>(sim_speed_);

        // 1. Rotate 3D wooden strickle-board sweep arm during Step 1 (MOULDING)
        if (stage_ == BellStage::Moulding) {
            strickle_angle_ += static_cast<float>(clamped_wall * 1.15);
            if (strickle_angle_ > 2.0f * kPi) strickle_angle_ -= 2.0f * kPi;
        }

        // 2. Smooth animated gantry cope lift during Step 4 (BREAK MOULD)
        if (std::abs(cope_lift_ - cope_lift_target_) > 0.001f) {
            const float step = static_cast<float>(clamped_wall * 0.95);
            if (cope_lift_ < cope_lift_target_) {
                cope_lift_ = std::min(cope_lift_target_, cope_lift_ + step);
                emitCopeBreakDust(2);
                if (cope_lift_ >= 0.99f) {
                    show_cope_ = false;
                    stage_ = BellStage::RingTune;
                }
            } else {
                cope_lift_ = std::max(cope_lift_target_, cope_lift_ - step);
                show_cope_ = true;
            }
        }

        // 3. Animated molten pour bottom-to-top cavity fill (~3.2 s interactive fill)
        if (pour_active_) {
            pour_fill_ = std::min(1.0, pour_fill_ + clamped_wall * 0.34);
            if (pour_fill_ >= 1.0) {
                pour_active_ = false;
            }
        }

        const double T_liq = liquidusK();
        const double T_sol = solidusK();
        const double f_d_eq = eqDeltaFrac();
        const uint32_t n_stat = static_cast<uint32_t>(stations_.size()) - 1u;

        double t_max = 295.15;
        double t_sum = 0.0;
        double por_sum = 0.0;
        double f_delta_sum = 0.0;

        for (uint32_t s = 0; s < n_stat; ++s) {
            const double s_frac = (static_cast<double>(s) + 0.5) / static_cast<double>(n_stat);
            const double wall_t = 0.5 * ((stations_[s].r_out - stations_[s].r_in) + (stations_[s + 1].r_out - stations_[s + 1].r_in));
            // Smooth, visible cooling after pour (accelerated gently during post-pour interactive viewing)
            const double cool_rate = (show_cope_ ? 0.028 : 0.065) * (0.025 / std::max(wall_t, 0.012));

            for (uint32_t it = 0; it < kNTheta; ++it) {
                const uint32_t e_idx = s * kNTheta + it;
                auto& el = elems_[e_idx];

                if (pour_active_ && s_frac <= pour_fill_) {
                    el.T_K = 1415.0 - 40.0 * s_frac;
                } else if (el.T_K > 295.15) {
                    const double latent_mult = (el.T_K >= T_sol && el.T_K <= T_liq) ? 0.40 : 1.0;
                    const double dT = (295.15 - el.T_K) * (1.0 - std::exp(-cool_rate * latent_mult * phys_dt));
                    el.T_K = std::max(295.15, el.T_K + dT);
                }

                if (el.T_K >= T_liq) {
                    el.f_liq = 1.0;
                    el.f_alpha = 0.0;
                    el.f_delta = 0.0;
                } else if (el.T_K > T_sol) {
                    el.f_liq = std::clamp((el.T_K - T_sol) / std::max(T_liq - T_sol, 1.0), 0.0, 1.0);
                    const double f_sol = 1.0 - el.f_liq;
                    el.f_alpha = f_sol * (1.0 - 0.35 * f_d_eq);
                    el.f_delta = f_sol * (0.35 * f_d_eq);
                } else {
                    el.f_liq = 0.0;
                    const double eut = std::clamp((T_sol - el.T_K) / 280.0, 0.25, 1.0);
                    el.f_delta = f_d_eq * eut;
                    el.f_alpha = 1.0 - el.f_delta;
                }

                el.ln_d_um = std::log(std::clamp(22.0 + wall_t * 720.0, 18.0, 75.0));

                t_max = std::max(t_max, el.T_K);
                t_sum += el.T_K;
                por_sum += el.porosity;
                f_delta_sum += el.f_delta;
            }
        }

        max_T_K_ = t_max;
        avg_T_K_ = t_sum / static_cast<double>(elems_.size());
        avg_porosity_ = por_sum / static_cast<double>(elems_.size());
        avg_delta_ = f_delta_sum / static_cast<double>(elems_.size());

        // Brittle Liberty Bell thermal-shock auto-crack risk at >= 24.5% Sn when unmoulded hot!
        if (!cracked_ && !show_cope_ && tin_wt_pct_ >= 24.5 && avg_T_K_ > 620.0) {
            setCracked(true, false);
        }

        // Advance strike modal vibration decay
        if (strike_amp_ > 1e-4) {
            strike_timer_ += clamped_wall;
            strike_amp_ *= std::exp(-clamped_wall * (cracked_ ? 2.4 : 0.85));
        }

        // Emit real 3D steam plumes out of every punched Luftpfeife vent when hot/pouring!
        updateBellParticlesFx(clamped_wall);

        // Amortized background 3D Perrin modal refresh (non-blocking coalesced queue!)
        if (modal_dirty_ || std::abs(avg_T_K_ - last_solved_T_K_) > 65.0) {
            modal_dirty_ = false;
            requestAsyncModal();
        }
    }

    // Strike the 3D bronze bell -> plays live 3D Perrin FEM modes through ModalAudioEngine!
    void strikeBell(double theta_rad = 0.3927) {
        if (stage_ == BellStage::BreakMould && cope_lift_ >= 0.85f) {
            stage_ = BellStage::RingTune;
        }
        strike_timer_ = 0.0;
        strike_amp_ = 1.0;
        if (sim_speed_ > 1.0f) sim_speed_ = 1.0f;

        const double r_bow = stations_[2].r_out;
        const double z_bow = stations_[2].z_out;
        const engine::fem3d::Vec3d hit_pos{r_bow * std::cos(theta_rad), r_bow * std::sin(theta_rad), z_bow};
        const engine::fem3d::Vec3d hit_nrm{std::cos(theta_rad), std::sin(theta_rad), 0.0};

        {
            std::lock_guard<std::mutex> lk(modal_mtx_);
            const size_t nm = modal_result_.modes.size();
            mode_weights_.assign(nm, 0.0);
            double max_w = 1e-9;
            for (size_t k = 0; k < nm; ++k) {
                if (modal_result_.modes[k].phi.size() == base_mesh_.numDofs()) {
                    mode_weights_[k] = engine::fem3d::computeHitAmplitude(base_mesh_, modal_result_.modes[k], hit_pos, hit_nrm);
                } else {
                    mode_weights_[k] = 1.0 / (1.0 + 0.35 * static_cast<double>(k));
                }
                max_w = std::max(max_w, mode_weights_[k]);
            }
            for (double& w : mode_weights_) w /= max_w;

            if (audio_ && modal_result_.success && !modal_result_.modes.empty()) {
                engine::audio::StrikeParams sp{};
                sp.gain = 0.80f;
                sp.mallet_hardness = cracked_ ? 0.86f : 0.76f;
                sp.pan = 0.0f;
                sp.normalize_amps = true;
                sp.replace_bank = true;
                (void)audio_->strike(modal_result_, mode_weights_, sp);
            }
        }

        evaluateCommission();
    }

    void solveModalSync() {
        waitWorkersIdle();
        const engine::fem3d::HexMesh mesh = buildActiveFemMesh();
        const bool crk = cracked_;
        last_solved_T_K_ = avg_T_K_;
        const uint64_t gen = ++state_gen_;
        runModalJob(mesh, crk, gen);
    }

    // Coalescing non-blocking async modal solve on persistent worker thread (NEVER joins on UI thread!)
    void requestAsyncModal() {
        engine::fem3d::HexMesh mesh = buildActiveFemMesh();
        const bool crk = cracked_;
        last_solved_T_K_ = avg_T_K_;
        const uint64_t gen = ++state_gen_;
        {
            std::lock_guard<std::mutex> lk(worker_mtx_);
            pending_job_mesh_ = std::move(mesh);
            pending_job_cracked_ = crk;
            pending_job_gen_ = gen;
            has_pending_job_ = true;
        }
        worker_cv_.notify_one();
    }

    void launchAsyncModal() { requestAsyncModal(); }

    // World coordinate mapping: FEM (x, y, z_up) -> World (x*S, pitFloor + z_up*S, y*S)
    static Vec3 femToWorld(const engine::fem3d::Vec3d& p) noexcept {
        return {
            static_cast<float>(p.x) * kVisScale,
            kPitFloorY + static_cast<float>(p.z) * kVisScale,
            static_cast<float>(p.y) * kVisScale,
        };
    }

    float cutawayWorldX(float slice_t_norm) const noexcept {
        const float r_max = static_cast<float>(stations_[0].r_out) * kVisScale + 0.055f;
        return (std::clamp(slice_t_norm, 0.08f, 0.92f) * 2.0f - 1.0f) * r_max;
    }

    // Raycast against the 3D bell / cope bounding cylinder for probe + click-to-strike / click-to-vent
    bool raycastBell(const Vec3& ray_o, const Vec3& ray_d, float& out_theta, float& out_z_norm) {
        const float y0 = kPitFloorY;
        const float y1 = kPitFloorY + static_cast<float>(stations_.back().z_out) * kVisScale + 0.03f;
        const float r_hit = static_cast<float>(stations_[0].r_out) * kVisScale + (show_cope_ ? 0.035f : 0.0f);
        const float a = ray_d.x * ray_d.x + ray_d.z * ray_d.z;
        const float b = 2.0f * (ray_o.x * ray_d.x + ray_o.z * ray_d.z);
        const float c = ray_o.x * ray_o.x + ray_o.z * ray_o.z - r_hit * r_hit;
        const float disc = b * b - 4.0f * a * c;
        if (disc < 0.0f || a < 1e-8f) return false;
        const float t = (-b - std::sqrt(disc)) / (2.0f * a);
        if (t <= 0.0f) return false;
        const Vec3 hit = ray_o + ray_d * t;
        if (hit.y < y0 || hit.y > y1) return false;
        out_theta = std::atan2(hit.z, hit.x);
        if (out_theta < 0.0f) out_theta += 2.0f * kPi;
        out_z_norm = std::clamp((hit.y - y0) / std::max(y1 - y0, 1e-4f), 0.0f, 1.0f);
        const uint32_t n_stat = static_cast<uint32_t>(stations_.size()) - 1u;
        const uint32_t s = std::min<uint32_t>(static_cast<uint32_t>(out_z_norm * static_cast<float>(n_stat)), n_stat - 1u);
        const uint32_t it = std::min<uint32_t>(static_cast<uint32_t>((out_theta / (2.0f * kPi)) * static_cast<float>(kNTheta)), kNTheta - 1u);
        probe_elem_ = s * kNTheta + it;
        return true;
    }

    // Build all Bench 2 3D geometry: Pit diorama + Strickle Arm (Step 1) + Custom Revolved 3D Bell
    // + Loam Core/Cope (lifting in Step 4!) + 3D Luftpfeifen Vents + Parabolic Molten Pour Arc (Step 3) + Cutaway Caps!
    void buildBellRenderMeshes(std::vector<SurfaceVertex>& out_surface,
                               std::vector<SurfaceVertex>& out_cap,
                               bool cutaway_active,
                               float slice_t_norm) {
        const float slice_x = cutawayWorldX(slice_t_norm);

        // 1. Daylight Foundry Floor, Recessed Brick Bell Pit Walls, Timber Gantry & Furnace Launder
        buildFoundryPitDiorama(out_surface, cutaway_active, slice_x);

        // 2. Step 1 (MOULDING): Show Revolving Loam Core + Rotating 3D Wooden Strickle-Board Sweep Arm!
        if (stage_ == BellStage::Moulding) {
            buildStrickleArm3D(out_surface);
        }

        // 3. Compute live 3D modal Chladni vibration on bell nodes
        const uint32_t nn = base_mesh_.numNodes();
        std::vector<Vec3> modal_disp(nn, Vec3{0.0f, 0.0f, 0.0f});
        std::vector<float> modal_amp(nn, 0.0f);
        if (strike_amp_ > 1e-4) {
            std::lock_guard<std::mutex> lk(modal_mtx_);
            const size_t nm = std::min<size_t>(modal_result_.modes.size(), 6u);
            for (size_t k = 0; k < nm; ++k) {
                const auto& md = modal_result_.modes[k];
                if (md.phi.size() != base_mesh_.numDofs()) continue;
                const double w = (k < mode_weights_.size()) ? mode_weights_[k] : 0.3;
                const double vis_omega = 16.0 + 9.0 * static_cast<double>(k);
                const double env = strike_amp_ * w * std::exp(-md.zeta * md.omega * strike_timer_ * 0.15);
                const double ph = std::sin(vis_omega * strike_timer_);
                double max_phi = 1e-12;
                for (double v : md.phi) max_phi = std::max(max_phi, std::abs(v));
                const double sc = (0.0042 * env * ph) / max_phi;
                for (uint32_t i = 0; i < nn; ++i) {
                    const float dx = static_cast<float>(md.phi[3u * i + 0u] * sc);
                    const float dz = static_cast<float>(md.phi[3u * i + 1u] * sc);
                    const float dy = static_cast<float>(md.phi[3u * i + 2u] * sc);
                    modal_disp[i] += Vec3{dx, dy, dz};
                    modal_amp[i] = std::max(modal_amp[i], static_cast<float>(std::hypot(dx, dz) / 0.0032));
                }
            }
        }

        // Precompute world positions & smoothed nodal physics for the 3D revolved bronze bell
        std::vector<Vec3> pos_w(nn);
        std::vector<Vec3> x0_n(nn);
        for (uint32_t i = 0; i < nn; ++i) {
            pos_w[i] = femToWorld(base_mesh_.nodes[i]) + modal_disp[i];
            x0_n[i] = {static_cast<float>(base_mesh_.nodes[i].x),
                       static_cast<float>(base_mesh_.nodes[i].y),
                       static_cast<float>(base_mesh_.nodes[i].z)};
        }

        struct BellNodePhys {
            float T_K = 0.0f, f_delta = 0.0f, f_alpha = 0.0f, f_liq = 0.0f;
            float porosity = 0.0f, damage = 0.0f, ln_d = 0.0f, wt = 0.0f;
        };
        std::vector<BellNodePhys> np(nn);
        for (uint32_t e = 0; e < base_mesh_.numElements(); ++e) {
            const auto& he = base_mesh_.elements[e];
            const auto& el = elems_[e];
            for (int a = 0; a < 8; ++a) {
                auto& acc = np[he.nodes[a]];
                acc.T_K      += static_cast<float>(el.T_K);
                acc.f_delta  += static_cast<float>(el.f_delta);
                acc.f_alpha  += static_cast<float>(el.f_alpha);
                acc.f_liq    += static_cast<float>(el.f_liq);
                acc.porosity += static_cast<float>(el.porosity);
                acc.damage   += static_cast<float>(el.damage);
                acc.ln_d     += static_cast<float>(el.ln_d_um);
                acc.wt       += 1.0f;
            }
        }
        for (auto& acc : np) {
            if (acc.wt > 0.0f) {
                const float inv = 1.0f / acc.wt;
                acc.T_K *= inv; acc.f_delta *= inv; acc.f_alpha *= inv; acc.f_liq *= inv;
                acc.porosity *= inv; acc.damage *= inv; acc.ln_d *= inv;
            }
        }

        const uint32_t n_stat = static_cast<uint32_t>(stations_.size()) - 1u;
        auto emitBellQuad = [&](uint32_t i0, uint32_t i1, uint32_t i2, uint32_t i3) {
            const Vec3 n = norm3(cross3(pos_w[i1] - pos_w[i0], pos_w[i2] - pos_w[i0]));
            const uint32_t tris[6] = {i0, i1, i2, i0, i2, i3};
            for (uint32_t vi : tris) {
                const auto& a = np[vi];
                SurfaceVertex v{};
                v.pos_mat    = {pos_w[vi].x, pos_w[vi].y, pos_w[vi].z, 7.0f}; // matId = 7 (Cu-Sn bell bronze)
                v.nrm_stress = {n.x, n.y, n.z, 0.0f};
                v.x0_grain   = {x0_n[vi].x, x0_n[vi].y, x0_n[vi].z, a.ln_d};
                v.phys0      = {a.T_K, a.f_delta, a.f_alpha, a.f_liq};
                v.phys1      = {a.porosity, show_cope_ ? 0.22f : 0.06f, a.damage, modal_amp[vi]};
                out_surface.push_back(v);
            }
        };

        // Emit exterior & interior faces of every hex in the revolved 3D bronze bell
        // During Pouring, bronze fills smoothly bottom-lip up to crown!
        const bool show_bronze = true;
        if (show_bronze) {
            for (uint32_t s = 0; s < n_stat; ++s) {
                const double s_frac = (static_cast<double>(s) + 0.5) / static_cast<double>(n_stat);
                if (pour_active_ && s_frac > pour_fill_ + 0.03) continue;
                for (uint32_t it = 0; it < kNTheta; ++it) {
                    const auto& nd = base_mesh_.elements[s * kNTheta + it].nodes;
                    emitBellQuad(nd[1], nd[2], nd[6], nd[5]); // outer bronze wall
                    emitBellQuad(nd[0], nd[4], nd[7], nd[3]); // inner bronze wall
                    if (s == 0u)          emitBellQuad(nd[0], nd[3], nd[2], nd[1]); // bottom lip
                    if (s == n_stat - 1u) emitBellQuad(nd[4], nd[5], nd[6], nd[7]); // top crown boss
                }
            }
            if (!pour_active_ || pour_fill_ > 0.90) {
                buildBellCrownAndCannons(out_surface);
            }
        }

        // 4. Inner Loam Core (Kern) + Outer Continuous 3D Domed Loam Cope (Mantel) + 3D Luftpfeifen Vents!
        //    In Step 4 (BreakMould), cope lifts smoothly upward via cope_lift_!
        if (stage_ == BellStage::Moulding) {
            buildLoamCoreOnly(out_surface, out_cap, cutaway_active, slice_x);
        } else if (show_cope_ && cope_lift_ < 0.98f) {
            const float cope_dy = cope_lift_ * 0.23f;
            buildLoamCoreAndCope(out_surface, out_cap, cutaway_active, slice_x, cope_dy);
            buildLuftpfeifenVents3D(out_surface, cope_dy);
        }

        // 5. Animated Parabolic Molten Bronze Pouring Stream, Launder & Riser Fill!
        if (pour_active_) {
            buildAnimatedMoltenPour3D(out_surface);
        }

        // 6. Exact Solid 3D Cutaway Cross-Section Cap through the Revolved Bell Wall at X = slice_x!
        if (cutaway_active) {
            buildBellCutawayCap(out_cap, slice_x);
        }
    }

    // Accessors for HUD, UBO, UI widgets, STL/SVG export & autoplay verification
    const engine::Level& activeCommission() const noexcept { return commissions_[static_cast<size_t>(commission_idx_)]; }
    int commissionIndex() const noexcept { return commission_idx_; }
    int commissionCount() const noexcept { return static_cast<int>(commissions_.size()); }
    int historicalCommissionCount() const noexcept {
        int c = 0;
        for (const auto& lv : commissions_) if (lv.id != "sandbox") ++c;
        return c;
    }
    const std::vector<engine::fem3d::ProfileStation>& stations() const noexcept { return stations_; }
    const BellStrickleParams& strickleParams() const noexcept { return strickle_; }
    int stricklePreset() const noexcept { return strickle_preset_; }
    BellStage stage() const noexcept { return stage_; }
    float copeLift() const noexcept { return cope_lift_; }
    double pourFill() const noexcept { return pour_fill_; }

    const BellElemState& probeElem() const noexcept { return elems_[std::min<size_t>(probe_elem_, elems_.size() - 1u)]; }
    const std::vector<FxParticle>& fxParticles() const noexcept { return fx_particles_; }
    const std::vector<BellVent3D>& vents() const noexcept { return vents_; }
    const engine::JudgeResult& lastJudge() const noexcept { return last_judge_; }
    double tinWtPct() const noexcept { return tin_wt_pct_; }
    double avgPorosity() const noexcept { return avg_porosity_; }
    double avgDelta() const noexcept { return avg_delta_; }
    double avgTempK() const noexcept { return avg_T_K_; }
    double maxTempK() const noexcept { return max_T_K_; }
    double bellMassKg() const noexcept { return base_mesh_.totalMass(); }
    bool isCracked() const noexcept { return cracked_; }
    bool showCope() const noexcept { return show_cope_; }
    bool isPouring() const noexcept { return pour_active_; }
    float simSpeed() const noexcept { return sim_speed_; }

    PerrinPartials partials() const {
        std::lock_guard<std::mutex> lk(modal_mtx_);
        return partials_;
    }

    engine::fem3d::ModalResult modalResultCopy() const {
        std::lock_guard<std::mutex> lk(modal_mtx_);
        return modal_result_;
    }

    engine::fem3d::HexMesh buildActiveFemMeshCopy() const {
        return buildActiveFemMesh();
    }

private:
    void startPersistentWorker() {
        worker_thread_ = std::thread([this]() {
            while (true) {
                engine::fem3d::HexMesh mesh{};
                bool crk = false;
                uint64_t gen = 0u;
                {
                    std::unique_lock<std::mutex> lk(worker_mtx_);
                    worker_cv_.wait(lk, [&]() { return worker_stop_ || has_pending_job_; });
                    if (worker_stop_) break;
                    mesh = std::move(pending_job_mesh_);
                    crk = pending_job_cracked_;
                    gen = pending_job_gen_;
                    has_pending_job_ = false;
                    worker_busy_ = true;
                }
                runModalJob(mesh, crk, gen);
                {
                    std::lock_guard<std::mutex> lk(worker_mtx_);
                    worker_busy_ = false;
                }
                worker_done_cv_.notify_all();
            }
        });
    }

    void runModalJob(const engine::fem3d::HexMesh& mesh, bool is_cracked, uint64_t gen) {
        engine::fem3d::ModalOptions opts;
        opts.num_modes = 18u;
        opts.formulation = engine::fem3d::ElementFormulation::QM6_EAS9;
        opts.mass_form = engine::fem3d::MassFormulation::Consistent;
        opts.free_free = true;
        opts.tol = 1.0e-8;
        auto res = engine::fem3d::solveModal(mesh, {}, opts);
        if (gen == state_gen_.load()) {
            applyModalResult(mesh, is_cracked, std::move(res));
        }
    }

    void loadCuSnCard() {
        const auto card_dir = resolveAssetPath("cards/cu_sn_bronze");
        cu_sn_card_ = engine::loadCardDirectory(card_dir);
        std::ifstream ifs(card_dir / "card.json");
        if (!ifs) return;
        std::ostringstream oss;
        oss << ifs.rdbuf();
        const engine::Json root = engine::Json::parse(oss.str());
        if (root.has("reference_state")) {
            const auto& rs = root["reference_state"];
            kin_.x_ref_wt     = rs["x_ref_wt_pct"].asNumber(20.0);
            kin_.rho0         = rs["rho0_kg_m3"].asNumber(8850.0);
            kin_.E_ref        = rs["E_Pa"].asNumber(103.0e9);
            kin_.nu           = rs["nu"].asNumber(0.34);
            kin_.cp           = rs["c_p_J_kgK"].asNumber(370.0);
            kin_.k_cond       = rs["k_W_mK"].asNumber(45.0);
            kin_.T_solidus_K  = rs["T_solidus_K"].asNumber(1071.0);
            kin_.T_liquidus_K = rs["T_liquidus_K"].asNumber(1163.0);
            kin_.L_fusion     = rs["L_fusion_J_kg"].asNumber(185000.0);
        }
        if (root.has("phase_kinetics")) {
            const auto& pk = root["phase_kinetics"];
            kin_.x_alpha_max    = pk["x_alpha_max_wt_pct"].asNumber(13.5);
            kin_.x_alpha_scheil = pk["x_alpha_scheil_eff_wt_pct"].asNumber(10.5);
            kin_.x_delta_stoich = pk["x_delta_stoich_wt_pct"].asNumber(32.6);
        }
        if (root.has("fracture_acoustics")) {
            const auto& fa = root["fracture_acoustics"];
            kin_.Gc_alpha_10    = fa["Gc_alpha_10wt_J_m2"].asNumber(45000.0);
            kin_.Gc_bell_20     = fa["Gc_bell_20wt_J_m2"].asNumber(2500.0);
            kin_.Gc_brittle_25  = fa["Gc_brittle_25wt_J_m2"].asNumber(350.0);
            kin_.q_inv_alpha_10 = fa["internal_friction_Q_inv_alpha_10wt"].asNumber(0.00045);
            kin_.q_inv_bell_20  = fa["internal_friction_Q_inv_bell_20wt"].asNumber(0.00015);
        }
    }

    void loadHistoricalCommissions() {
        std::string err;
        const auto levels_path = resolveAssetPath("cards/commissions/levels.txt");
        const auto loaded = engine::loadLevels(levels_path.string(), err);
        commissions_.clear();
        for (const auto& lv : loaded) {
            if (lv.playable()) {
                commissions_.push_back(lv);
            }
        }
        if (commissions_.empty()) {
            engine::Level fallback{};
            fallback.id = "sandbox";
            fallback.title = "Free Pit";
            fallback.year = "any time";
            fallback.place = "Bell Pit";
            commissions_.push_back(fallback);
        }
    }

    void buildBaseBellMesh() {
        engine::fem3d::HexMaterial mat{};
        mat.E = kin_.E_ref;
        mat.nu = kin_.nu;
        mat.rho = kin_.rho0;
        mat.q_inv = kin_.q_inv_bell_20;
        base_mesh_ = engine::fem3d::HexMesh::makeRevolvedShell(stations_, kNTheta, kNThick, mat);
    }

    void recomputeAllAlloyPhases() {
        const double f_d = eqDeltaFrac();
        for (auto& e : elems_) {
            if (e.T_K >= liquidusK()) {
                e.f_liq = 1.0; e.f_alpha = 0.0; e.f_delta = 0.0;
            } else {
                e.f_liq = 0.0;
                e.f_delta = f_d;
                e.f_alpha = 1.0 - f_d;
            }
        }
        avg_delta_ = f_d;
    }

    void recomputePorosityFromVents() {
        const uint32_t n_stat = static_cast<uint32_t>(stations_.size()) - 1u;
        const double base_por = 0.16 * std::exp(-0.68 * static_cast<double>(vents_.size()));
        double sum = 0.0;
        for (uint32_t s = 0; s < n_stat; ++s) {
            const double h_fac = 0.45 + 1.05 * (static_cast<double>(s) / static_cast<double>(std::max(1u, n_stat - 1u)));
            for (uint32_t it = 0; it < kNTheta; ++it) {
                const double th = (static_cast<double>(it) + 0.5) * (2.0 * kPiD / static_cast<double>(kNTheta));
                double local_vent_relief = 1.0;
                for (const auto& v : vents_) {
                    double dth = std::abs(th - static_cast<double>(v.theta));
                    if (dth > kPiD) dth = 2.0 * kPiD - dth;
                    local_vent_relief *= (1.0 - 0.55 * std::exp(-0.5 * (dth / 0.48) * (dth / 0.48)));
                }
                const double por = std::clamp(base_por * h_fac * (0.45 + 0.55 * local_vent_relief), 0.001, 0.24);
                elems_[s * kNTheta + it].porosity = por;
                sum += por;
            }
        }
        avg_porosity_ = sum / static_cast<double>(std::max<size_t>(1u, elems_.size()));
    }

    void applyCrackField() {
        const double sector = 2.0 * kPiD / static_cast<double>(kNTheta);
        const double crack_th0 = 1.50;
        const double crack_z_max = 0.23 * static_cast<double>(strickle_.bell_height_mm) * 1e-3;
        for (uint32_t e = 0; e < base_mesh_.numElements(); ++e) {
            if (!cracked_) {
                elems_[e].damage = 0.0;
                continue;
            }
            const auto& he = base_mesh_.elements[e];
            engine::fem3d::Vec3d c{0.0, 0.0, 0.0};
            for (int a = 0; a < 8; ++a) c = c + base_mesh_.nodes[he.nodes[a]];
            c = c * 0.125;
            double th = std::atan2(c.y, c.x);
            if (th < 0.0) th += 2.0 * kPiD;
            if (th >= crack_th0 && th < (crack_th0 + sector) && c.z < crack_z_max) {
                elems_[e].damage = 0.99;
            } else {
                elems_[e].damage = 0.0;
            }
        }
    }

    engine::fem3d::HexMesh buildActiveFemMesh() const {
        engine::fem3d::HexMesh mesh = base_mesh_;
        const double E_alloy = kin_.E_ref * (1.0 - 0.0055 * (tin_wt_pct_ - 20.0));
        const double q_alloy = alloyQInv();
        for (uint32_t e = 0; e < mesh.numElements(); ++e) {
            const auto& el = elems_[e];
            auto& mat = mesh.elements[e].mat;
            const double t_soft = std::clamp(1.0 - 3.2e-4 * std::max(el.T_K - 293.15, 0.0), 0.35, 1.0);
            const double por_soft = std::clamp(1.0 - 2.0 * el.porosity, 0.50, 1.0);
            mat.E = E_alloy * t_soft * por_soft;
            mat.nu = kin_.nu;
            mat.rho = kin_.rho0 * (1.0 - el.porosity);
            mat.damage = el.damage;
            if (el.damage > 0.5) {
                mat.q_inv = 2.0e-2;
            } else {
                mat.q_inv = q_alloy + 0.020 * el.porosity + 1.5e-6 * std::max(el.T_K - 293.15, 0.0);
            }
        }
        return mesh;
    }

    void applyModalResult(const engine::fem3d::HexMesh& mesh, bool is_cracked, engine::fem3d::ModalResult res) {
        PerrinPartials pp{};
        bool use_mac = false;
        std::vector<engine::fem3d::ModalMode> ref_modes_copy;
        engine::fem3d::SparseSymCSC mass_copy;
        {
            std::lock_guard<std::mutex> lk(modal_mtx_);
            pp = partials_;
            if (is_cracked && has_intact_ref_ && intact_ref_modes_.size() >= 10u &&
                !res.modes.empty() && res.modes[0].phi.size() == intact_ref_modes_[0].phi.size()) {
                use_mac = true;
                ref_modes_copy = intact_ref_modes_;
                mass_copy = mass_ref_;
            }
        }
        pp.solve_ms = res.total_ms;

        if (res.success && res.modes.size() >= 8u) {
            if (!is_cracked && res.modes.size() >= 10u) {
                engine::fem3d::SparseSymCSC K_tmp;
                engine::fem3d::SparseSymCSC M_new;
                engine::fem3d::assembleSystem(mesh, K_tmp, &M_new, nullptr, nullptr,
                                              engine::fem3d::ElementFormulation::QM6_EAS9,
                                              engine::fem3d::MassFormulation::Consistent);
                std::lock_guard<std::mutex> lk(modal_mtx_);
                intact_ref_modes_ = res.modes;
                mass_ref_ = std::move(M_new);
                has_intact_ref_ = true;
            }

            const double z_rim_max = std::max(0.15, 0.28 * mesh.nodes.back().z);

            if (use_mac) {
                auto matchPairByMAC = [&](size_t ia, size_t ib, double& f_lo, double& f_hi, double& split_ct) -> bool {
                    const auto& pa = ref_modes_copy[ia].phi;
                    const auto& pb = ref_modes_copy[ib].phi;
                    std::vector<double> mpa(pa.size(), 0.0), mpb(pb.size(), 0.0);
                    mass_copy.matvec(pa.data(), mpa.data());
                    mass_copy.matvec(pb.data(), mpb.data());

                    std::vector<std::pair<double, size_t>> scores;
                    scores.reserve(res.modes.size());
                    for (size_t k = 0; k < res.modes.size(); ++k) {
                        const auto& ck = res.modes[k].phi;
                        double ca = 0.0, cb = 0.0;
                        for (size_t i = 0; i < ck.size(); ++i) {
                            ca += ck[i] * mpa[i];
                            cb += ck[i] * mpb[i];
                        }
                        scores.push_back({ca * ca + cb * cb, k});
                    }
                    std::sort(scores.begin(), scores.end(), [](const auto& x, const auto& y) { return x.first > y.first; });
                    if (scores.size() < 2u || scores[1].first < 0.15) return false;
                    const double fa = res.modes[scores[0].second].freq_hz;
                    const double fb = res.modes[scores[1].second].freq_hz;
                    f_lo = std::min(fa, fb);
                    f_hi = std::max(fa, fb);
                    split_ct = std::abs(bellCentsDiff(f_lo, f_hi));
                    return true;
                };

                std::vector<size_t> i_m2, i_m3, i_m4;
                for (size_t k = 0; k < ref_modes_copy.size(); ++k) {
                    double dom = 0.0;
                    const int m = classifyBellModeM(mesh, ref_modes_copy[k], -0.01, z_rim_max, dom);
                    if (dom < 0.45) continue;
                    if (m == 2) i_m2.push_back(k);
                    else if (m == 3) i_m3.push_back(k);
                    else if (m == 4) i_m4.push_back(k);
                }
                if (i_m2.size() >= 2u && matchPairByMAC(i_m2[0], i_m2[1], pp.hum_lo, pp.hum_hi, pp.hum_split_ct)) {
                    pp.f_hum = 0.5 * (pp.hum_lo + pp.hum_hi);
                    pp.valid = true;
                }
                if (i_m2.size() >= 4u && matchPairByMAC(i_m2[2], i_m2[3], pp.prime_lo, pp.prime_hi, pp.prime_split_ct)) {
                    pp.f_prime = 0.5 * (pp.prime_lo + pp.prime_hi);
                }
                if (i_m3.size() >= 2u && matchPairByMAC(i_m3[0], i_m3[1], pp.tierce_lo, pp.tierce_hi, pp.tierce_split_ct)) {
                    pp.f_tierce = 0.5 * (pp.tierce_lo + pp.tierce_hi);
                }
                if (i_m3.size() >= 4u) {
                    double q_lo = 0.0, q_hi = 0.0, q_sp = 0.0;
                    if (matchPairByMAC(i_m3[2], i_m3[3], q_lo, q_hi, q_sp)) pp.f_quint = 0.5 * (q_lo + q_hi);
                }
                if (i_m4.size() >= 2u) {
                    double n_lo = 0.0, n_hi = 0.0, n_sp = 0.0;
                    if (matchPairByMAC(i_m4[0], i_m4[1], n_lo, n_hi, n_sp)) pp.f_nominal = 0.5 * (n_lo + n_hi);
                }
                pp.hum_zeta = res.modes[0].zeta;
            } else {
                std::vector<double> f_m2, f_m3, f_m4;
                for (const auto& md : res.modes) {
                    double dom = 0.0;
                    const int m = classifyBellModeM(mesh, md, -0.01, z_rim_max, dom);
                    if (dom < 0.30) continue;
                    if (m == 2) f_m2.push_back(md.freq_hz);
                    else if (m == 3) f_m3.push_back(md.freq_hz);
                    else if (m == 4) f_m4.push_back(md.freq_hz);
                }
                if (f_m2.size() >= 2u) {
                    pp.hum_lo = f_m2[0]; pp.hum_hi = f_m2[1];
                    pp.f_hum = 0.5 * (pp.hum_lo + pp.hum_hi);
                    pp.hum_split_ct = std::abs(bellCentsDiff(pp.hum_lo, pp.hum_hi));
                    pp.valid = true;
                }
                if (f_m2.size() >= 4u) {
                    pp.prime_lo = f_m2[2]; pp.prime_hi = f_m2[3];
                    pp.f_prime = 0.5 * (pp.prime_lo + pp.prime_hi);
                    pp.prime_split_ct = std::abs(bellCentsDiff(pp.prime_lo, pp.prime_hi));
                }
                if (f_m3.size() >= 2u) {
                    pp.tierce_lo = f_m3[0]; pp.tierce_hi = f_m3[1];
                    pp.f_tierce = 0.5 * (pp.tierce_lo + pp.tierce_hi);
                    pp.tierce_split_ct = std::abs(bellCentsDiff(pp.tierce_lo, pp.tierce_hi));
                }
                if (f_m3.size() >= 4u) {
                    pp.f_quint = 0.5 * (f_m3[2] + f_m3[3]);
                }
                if (f_m4.size() >= 2u) {
                    pp.f_nominal = 0.5 * (f_m4[0] + f_m4[1]);
                }
                pp.hum_zeta = res.modes[0].zeta;
            }
        }
        std::lock_guard<std::mutex> lk(modal_mtx_);
        modal_result_ = std::move(res);
        if (pp.valid) partials_ = pp;
    }

    void evaluateCommission() {
        const auto& L = activeCommission();
        const auto pp = partials();
        engine::BellSample sample{};
        sample.found = true;
        sample.liquid = (max_T_K_ > solidusK());
        sample.hot = (avg_T_K_ > 500.0);
        sample.lump = (avg_porosity_ > 0.12);
        sample.ringsClear = (!cracked_ && avg_porosity_ < 0.045 && !sample.liquid && !sample.hot && pp.hum_split_ct < 6.0);
        if (cracked_) {
            sample.verdict = "CRACKED: DOUBLET BEATING";
        } else if (avg_porosity_ >= 0.045) {
            sample.verdict = "POROUS: ADD LUFTPFEIFEN VENTS";
        } else if (sample.hot) {
            sample.verdict = "STILL HOT IN PIT";
        } else {
            sample.verdict = "RINGS CLEAR";
        }
        sample.massKg = static_cast<float>(base_mesh_.totalMass());
        sample.strikeHz = static_cast<float>(pp.f_prime);
        sample.trueTinPct = static_cast<float>(tin_wt_pct_);
        sample.elapsedHours = 12.0;
        last_judge_ = engine::judgeBell(L, sample, targets_);
    }

    float randf() noexcept {
        fx_rng_ = fx_rng_ * 1664525u + 1013904223u;
        return static_cast<float>(fx_rng_ & 0xFFFFu) / 65535.0f;
    }

    void emitCopeBreakDust(int count) {
        for (int k = 0; k < count && fx_particles_.size() < 260u; ++k) {
            const float ang = randf() * 2.0f * kPi;
            const float rad = 0.08f + randf() * 0.11f;
            FxParticle p{};
            p.kind = 2; // dust / clay crumb plume
            p.pos = {std::cos(ang) * rad, kPitFloorY + 0.08f + cope_lift_ * 0.16f, std::sin(ang) * rad};
            p.vel = {std::cos(ang) * 0.09f, 0.04f + randf() * 0.08f, std::sin(ang) * 0.09f};
            p.size = 0.011f + randf() * 0.012f;
            p.max_life = 0.55f + randf() * 0.50f;
            p.temp_K = 340.0f;
            fx_particles_.push_back(p);
        }
    }

    void updateBellParticlesFx(double dt) {
        for (size_t i = 0; i < fx_particles_.size();) {
            auto& p = fx_particles_[i];
            p.life += static_cast<float>(dt);
            if (p.life >= p.max_life) {
                fx_particles_[i] = fx_particles_.back();
                fx_particles_.pop_back();
            } else {
                p.pos += p.vel * static_cast<float>(dt);
                if (p.kind == 2) {
                    p.size += static_cast<float>(dt) * 0.024f;
                    p.vel.x += (randf() - 0.5f) * 0.045f * static_cast<float>(dt);
                    p.vel.z += (randf() - 0.5f) * 0.045f * static_cast<float>(dt);
                }
                ++i;
            }
        }

        // Vigorous steam plumes shooting out of every 3D Luftpfeife vent during pour & hot cooling!
        const bool steam_active = (avg_T_K_ > 370.0 || pour_active_);
        if (steam_active && show_cope_ && cope_lift_ < 0.2f && !vents_.empty() && fx_particles_.size() < 260u) {
            for (const auto& v : vents_) {
                if (fx_particles_.size() >= 260u) break;
                if (randf() < (pour_active_ ? 0.92f : 0.45f)) {
                    const Vec3 mouth = ventTopWorldPos(v);
                    FxParticle p{};
                    p.kind = 2; // steam
                    p.pos = mouth + Vec3{(randf() - 0.5f) * 0.008f, 0.006f, (randf() - 0.5f) * 0.008f};
                    p.vel = {(randf() - 0.5f) * 0.035f, (pour_active_ ? 0.24f : 0.16f) + randf() * 0.16f, (randf() - 0.5f) * 0.035f};
                    p.size = 0.011f + randf() * 0.013f;
                    p.max_life = 0.70f + randf() * 0.70f;
                    p.temp_K = static_cast<float>(avg_T_K_);
                    fx_particles_.push_back(p);
                }
            }
        }

        // Bright pouring sparks & incandescent embers above sprue funnel during pour!
        if ((pour_active_ || avg_T_K_ > 850.0) && fx_particles_.size() < 260u && randf() < (pour_active_ ? 0.95f : 0.65f)) {
            const float top_y = kPitFloorY + static_cast<float>(stations_.back().z_out) * kVisScale + 0.072f;
            FxParticle p{};
            p.kind = 3; // glowing spark
            p.pos = {(randf() - 0.5f) * 0.035f, top_y, (randf() - 0.5f) * 0.035f};
            p.vel = {(randf() - 0.5f) * 0.20f, 0.20f + randf() * 0.22f, (randf() - 0.5f) * 0.20f};
            p.size = 0.0032f + randf() * 0.0034f;
            p.max_life = 0.45f + randf() * 0.50f;
            p.temp_K = 1340.0f + randf() * 180.0f;
            fx_particles_.push_back(p);
        }
    }

    Vec3 ventBaseWorldPos(const BellVent3D& v) const noexcept {
        const size_t si = std::min<size_t>(
            static_cast<size_t>(std::clamp(v.station_u, 0.60f, 0.94f) * static_cast<float>(stations_.size() - 1u)),
            stations_.size() - 1u);
        const float r = static_cast<float>(stations_[si].r_out) * kVisScale;
        const float y = kPitFloorY + static_cast<float>(stations_[si].z_out) * kVisScale;
        return {r * std::cos(v.theta), y, r * std::sin(v.theta)};
    }

    Vec3 ventTopWorldPos(const BellVent3D& v) const noexcept {
        const Vec3 base = ventBaseWorldPos(v);
        const float cope_top = kPitFloorY + static_cast<float>(stations_.back().z_out) * kVisScale + 0.072f;
        return {base.x * 1.12f, std::max(base.y + 0.075f, cope_top), base.z * 1.12f};
    }

    void buildFoundryPitDiorama(std::vector<SurfaceVertex>& dst, bool cutaway_active, float slice_x) const {
        // 1. Daylight foundry studio backdrop wall & ground floor (matId = 5)
        appendBox(dst, {0.0f, -0.34f, 0.0f}, {1.6f, 0.02f, 1.4f}, 5.0f);
        appendBox(dst, {0.0f, 0.30f, -0.56f}, {1.6f, 0.72f, 0.02f}, 5.0f);

        // 2. Foundry deck surrounding the recessed bell pit (stone & oak, matId = 1 & 4)
        const float deck_y = 0.045f;
        appendBox(dst, { 0.00f, kPitFloorY - 0.015f,  0.00f}, {0.29f, 0.015f, 0.29f}, 1.0f);
        appendBox(dst, {-0.43f, deck_y - 0.055f,  0.00f}, {0.16f, 0.060f, 0.38f}, 1.0f);
        appendBox(dst, { 0.43f, deck_y - 0.055f,  0.00f}, {0.16f, 0.060f, 0.38f}, 1.0f);
        appendBox(dst, { 0.00f, deck_y - 0.055f, -0.33f}, {0.58f, 0.060f, 0.07f}, 1.0f);
        appendBox(dst, { 0.00f, deck_y - 0.075f,  0.33f}, {0.58f, 0.040f, 0.07f}, 1.0f);

        // 3. Heavy timber foundry lifting gantry & beam (matId = 4) + iron hoist chains (matId = 3)
        appendBox(dst, {-0.34f, 0.22f, -0.18f}, {0.022f, 0.18f, 0.022f}, 4.0f);
        appendBox(dst, { 0.34f, 0.22f, -0.18f}, {0.022f, 0.18f, 0.022f}, 4.0f);
        appendBox(dst, { 0.00f, 0.39f, -0.18f}, {0.38f, 0.024f, 0.024f}, 4.0f);
        if (stage_ == BellStage::BreakMould && cope_lift_ < 0.98f) {
            // Visible iron hoist hook/cable pulling the cope upward!
            const float hook_y = kPitFloorY + static_cast<float>(stations_.back().z_out) * kVisScale + 0.075f + cope_lift_ * 0.23f;
            const float beam_y = 0.38f;
            const float cy = 0.5f * (hook_y + beam_y);
            const float hy = std::max(0.01f, 0.5f * (beam_y - hook_y));
            appendBox(dst, {0.0f, cy, -0.02f}, {0.005f, hy, 0.005f}, 3.0f);
            appendBox(dst, {0.0f, hook_y, 0.0f}, {0.045f, 0.008f, 0.010f}, 3.0f);
        }

        // 4. Reverberatory bronze furnace spout on left side feeding pit launder (matId = 1 & 2)
        appendBox(dst, {-0.40f, 0.14f, -0.02f}, {0.095f, 0.085f, 0.095f}, 1.0f);
        appendBox(dst, {-0.31f, 0.19f, -0.02f}, {0.016f, 0.028f, 0.036f}, 2.0f);

        // 5. Sleek brass cutaway frame indicator when cutaway is active (matId = 6)
        if (cutaway_active) {
            const float cy = kPitFloorY + 0.145f;
            const float half_h = 0.195f;
            const float half_z = 0.215f;
            appendBox(dst, {slice_x, cy - half_h, 0.0f}, {0.0018f, 0.0022f, half_z}, 6.0f);
            appendBox(dst, {slice_x, cy + half_h, 0.0f}, {0.0018f, 0.0022f, half_z}, 6.0f);
            appendBox(dst, {slice_x, cy, -half_z},       {0.0018f, half_h, 0.0022f}, 6.0f);
            appendBox(dst, {slice_x, cy,  half_z},       {0.0018f, half_h, 0.0022f}, 6.0f);
        }
    }

    // Step 1: 3D Vertical Iron Spindle & Rotating Wooden Strickle-Board Sweep Arm matching YOUR custom profile!
    void buildStrickleArm3D(std::vector<SurfaceVertex>& dst) const {
        const float top_y = kPitFloorY + static_cast<float>(stations_.back().z_out) * kVisScale + 0.095f;
        // Central iron vertical compass spindle (matId = 3)
        const float sp_cy = 0.5f * (kPitFloorY + top_y);
        const float sp_hy = 0.5f * (top_y - kPitFloorY);
        appendBox(dst, {0.0f, sp_cy, 0.0f}, {0.006f, sp_hy, 0.006f}, 3.0f);
        // Brass top pivot collar (matId = 6)
        appendBox(dst, {0.0f, top_y - 0.010f, 0.0f}, {0.016f, 0.010f, 0.016f}, 6.0f);

        // Wooden strickle board arm sweeping cleanly along outer bell contour at azimuth strickle_angle_
        const float ca = std::cos(strickle_angle_);
        const float sa = std::sin(strickle_angle_);
        const float board_outer_r = static_cast<float>(stations_[0].r_out) * kVisScale + 0.055f;
        const float half_t = 0.0055f;
        const Vec3 tang{-sa * half_t, 0.0f, ca * half_t};

        auto emitBoardQuad = [&](Vec3 p0, Vec3 p1, Vec3 p2, Vec3 p3, float mat_id) {
            const Vec3 n = norm3(cross3(p1 - p0, p2 - p0));
            const Vec3 pts[6] = {p0, p1, p2, p0, p2, p3};
            for (const auto& p : pts) {
                SurfaceVertex sv{};
                sv.pos_mat = {p.x, p.y, p.z, mat_id};
                sv.nrm_stress = {n.x, n.y, n.z, 0.0f};
                sv.x0_grain = {p.x, p.y, p.z, 3.0f};
                sv.phys0 = {295.0f, 0.0f, 1.0f, 0.0f};
                dst.push_back(sv);
            }
        };

        for (size_t s = 0; s + 1 < stations_.size(); ++s) {
            const float r0 = static_cast<float>(stations_[s].r_out) * kVisScale + 0.003f;
            const float y0 = kPitFloorY + static_cast<float>(stations_[s].z_out) * kVisScale;
            const float r1 = static_cast<float>(stations_[s + 1].r_out) * kVisScale + 0.003f;
            const float y1 = kPitFloorY + static_cast<float>(stations_[s + 1].z_out) * kVisScale;

            const Vec3 a0{r0 * ca, y0, r0 * sa};
            const Vec3 b0{board_outer_r * ca, y0, board_outer_r * sa};
            const Vec3 b1{board_outer_r * ca, y1, board_outer_r * sa};
            const Vec3 a1{r1 * ca, y1, r1 * sa};

            // Front & back wooden strickle faces (matId = 4 oak)
            emitBoardQuad(a0 + tang, b0 + tang, b1 + tang, a1 + tang, 4.0f);
            emitBoardQuad(b0 - tang, a0 - tang, a1 - tang, b1 - tang, 4.0f);
            // Brass cutting edge lining the exact custom bell profile! (matId = 6)
            emitBoardQuad(a0 - tang, a0 + tang, a1 + tang, a1 - tang, 6.0f);
            // Outer spine of strickle board
            emitBoardQuad(b0 + tang, b0 - tang, b1 - tang, b1 + tang, 4.0f);
        }
        // Horizontal wooden pivot arm tying top of strickle board back to vertical spindle
        const float arm_y = top_y - 0.018f;
        const Vec3 h0{0.0f, arm_y - 0.009f, 0.0f};
        const Vec3 h1{board_outer_r * ca, arm_y - 0.009f, board_outer_r * sa};
        const Vec3 h2{board_outer_r * ca, arm_y + 0.009f, board_outer_r * sa};
        const Vec3 h3{0.0f, arm_y + 0.009f, 0.0f};
        emitBoardQuad(h0 + tang, h1 + tang, h2 + tang, h3 + tang, 4.0f);
        emitBoardQuad(h1 - tang, h0 - tang, h3 - tang, h2 - tang, 4.0f);
    }

    // Step 3: Unmistakable Glowing Parabolic Molten Bronze Stream from Furnace Launder -> Sprue Funnel + Risers!
    void buildAnimatedMoltenPour3D(std::vector<SurfaceVertex>& dst) const {
        const float top_y = kPitFloorY + static_cast<float>(stations_.back().z_out) * kVisScale + 0.062f;

        // Clay-lined inclined pouring launder trough from furnace mouth (-0.31, 0.25) toward (-0.08, top_y+0.075)
        const float trough_y = top_y + 0.078f;
        appendBox(dst, {-0.205f, trough_y - 0.012f, 0.0f}, {0.125f, 0.012f, 0.024f}, 8.0f);
        appendBox(dst, {-0.205f, trough_y + 0.002f, 0.0f}, {0.120f, 0.008f, 0.015f}, 10.0f); // glowing bronze channel!

        // Smooth 10-segment parabolic molten bronze arc pouring from spout (-0.085, trough_y) -> sprue (0.0, top_y-0.015)!
        const Vec3 p_start{-0.085f, trough_y + 0.002f, 0.0f};
        const Vec3 p_end  { 0.000f, top_y - 0.012f,    0.0f};
        constexpr int kArcSegs = 10;
        constexpr int kRingSegs = 8;

        auto arcPos = [&](float t) -> Vec3 {
            // Parabolic gravity fall curve
            const float x = p_start.x + (p_end.x - p_start.x) * t;
            const float y = p_start.y * (1.0f - t * t) + p_end.y * (t * t);
            return {x, y, 0.0f};
        };

        for (int s = 0; s < kArcSegs; ++s) {
            const float t0 = static_cast<float>(s) / static_cast<float>(kArcSegs);
            const float t1 = static_cast<float>(s + 1) / static_cast<float>(kArcSegs);
            const Vec3 c0 = arcPos(t0);
            const Vec3 c1 = arcPos(t1);
            const Vec3 dir = norm3(c1 - c0);
            const Vec3 side{0.0f, 0.0f, 1.0f};
            const Vec3 up_n = norm3(cross3(side, dir));
            const float r0 = 0.013f - 0.003f * t0;
            const float r1 = 0.013f - 0.003f * t1;

            for (int k = 0; k < kRingSegs; ++k) {
                const float a0 = static_cast<float>(k) * (2.0f * kPi / static_cast<float>(kRingSegs));
                const float a1 = static_cast<float>(k + 1) * (2.0f * kPi / static_cast<float>(kRingSegs));
                const Vec3 d0 = side * std::cos(a0) + up_n * std::sin(a0);
                const Vec3 d1 = side * std::cos(a1) + up_n * std::sin(a1);
                const Vec3 q0 = c0 + d0 * r0;
                const Vec3 q1 = c0 + d1 * r0;
                const Vec3 q2 = c1 + d1 * r1;
                const Vec3 q3 = c1 + d0 * r1;
                const Vec3 n = norm3(cross3(q1 - q0, q2 - q0));
                const Vec3 pts[6] = {q0, q1, q2, q0, q2, q3};
                for (const auto& pt : pts) {
                    SurfaceVertex sv{};
                    sv.pos_mat    = {pt.x, pt.y, pt.z, 10.0f}; // matId = 10 glowing molten bronze!
                    sv.nrm_stress = {n.x, n.y, n.z, 0.0f};
                    sv.x0_grain   = {pt.x, pt.y, pt.z, 3.0f};
                    sv.phys0      = {1410.0f, 0.0f, 0.0f, 1.0f};
                    dst.push_back(sv);
                }
            }
        }

        // Glowing sprue basin pool atop the crown
        appendBox(dst, {0.0f, top_y - 0.006f, 0.0f}, {0.030f, 0.012f, 0.030f}, 10.0f);

        // Glowing bronze risers emerging at top of 3D vents once cavity exceeds 85% full!
        if (pour_fill_ > 0.85) {
            const float rise = static_cast<float>((pour_fill_ - 0.85) / 0.15) * 0.022f;
            for (const auto& v : vents_) {
                const Vec3 mouth = ventTopWorldPos(v);
                appendBox(dst, {mouth.x, mouth.y + rise * 0.5f, mouth.z}, {0.006f, std::max(0.004f, rise * 0.5f), 0.006f}, 10.0f);
            }
        }
    }

    void buildBellCrownAndCannons(std::vector<SurfaceVertex>& dst) const {
        const auto& top_st = stations_.back();
        const float r_top = static_cast<float>(top_st.r_out) * kVisScale;
        const float y_top = kPitFloorY + static_cast<float>(top_st.z_out) * kVisScale;
        const float y_in  = kPitFloorY + static_cast<float>(top_st.z_in) * kVisScale;
        const auto& c_top = elems_.back();

        auto pushBronzeTri = [&](Vec3 p0, Vec3 p1, Vec3 p2) {
            const Vec3 n = norm3(cross3(p1 - p0, p2 - p0));
            const Vec3 pts[3] = {p0, p1, p2};
            for (const auto& p : pts) {
                SurfaceVertex v{};
                v.pos_mat    = {p.x, p.y, p.z, 7.0f};
                v.nrm_stress = {n.x, n.y, n.z, 0.0f};
                v.x0_grain   = {p.x / kVisScale, p.z / kVisScale, (p.y - kPitFloorY) / kVisScale, static_cast<float>(c_top.ln_d_um)};
                v.phys0      = {static_cast<float>(c_top.T_K), static_cast<float>(c_top.f_delta),
                                static_cast<float>(c_top.f_alpha), static_cast<float>(c_top.f_liq)};
                v.phys1      = {static_cast<float>(c_top.porosity), 0.12f, 0.0f, 0.0f};
                dst.push_back(v);
            }
        };

        const Vec3 center_top{0.0f, y_top + 0.004f, 0.0f};
        const Vec3 center_bot{0.0f, y_in, 0.0f};
        for (uint32_t it = 0; it < kNTheta; ++it) {
            const float t0 = static_cast<float>(it) * (2.0f * kPi / static_cast<float>(kNTheta));
            const float t1 = static_cast<float>(it + 1u) * (2.0f * kPi / static_cast<float>(kNTheta));
            const Vec3 a0{r_top * std::cos(t0), y_top, r_top * std::sin(t0)};
            const Vec3 a1{r_top * std::cos(t1), y_top, r_top * std::sin(t1)};
            pushBronzeTri(center_top, a1, a0);
            const Vec3 b0{r_top * 0.92f * std::cos(t0), y_in, r_top * 0.92f * std::sin(t0)};
            const Vec3 b1{r_top * 0.92f * std::cos(t1), y_in, r_top * 0.92f * std::sin(t1)};
            pushBronzeTri(center_bot, b0, b1);
        }

        // Traditional 4-loop crown cannons (Krone) rising above the crown boss
        for (int k = 0; k < 4; ++k) {
            const float th = static_cast<float>(k) * (0.5f * kPi) + 0.785f;
            const float cx = 0.020f * std::cos(th);
            const float cz = 0.020f * std::sin(th);
            appendBox(dst, {cx, y_top + 0.018f, cz}, {0.007f, 0.018f, 0.007f}, 7.0f);
        }
        appendBox(dst, {0.0f, y_top + 0.036f, 0.0f}, {0.024f, 0.007f, 0.024f}, 7.0f);
    }

    // Step 1: Inner Loam Core (Kern) alone while shaping with the Strickle-Board
    void buildLoamCoreOnly(std::vector<SurfaceVertex>& dst,
                           std::vector<SurfaceVertex>& out_cap,
                           bool cutaway_active,
                           float slice_x) const {
        const size_t ns = stations_.size();
        const float core_gap = 0.0018f;

        auto emitLoamQuad = [&](Vec3 p0, Vec3 p1, Vec3 p2, Vec3 p3) {
            const Vec3 n = norm3(cross3(p1 - p0, p2 - p0));
            const Vec3 pts[6] = {p0, p1, p2, p0, p2, p3};
            for (const auto& p : pts) {
                SurfaceVertex v{};
                v.pos_mat    = {p.x, p.y, p.z, 8.0f};
                v.nrm_stress = {n.x, n.y, n.z, 0.0f};
                v.x0_grain   = {p.x, p.z, p.y, 4.0f};
                v.phys0      = {310.0f, 0.0f, 1.0f, 0.0f};
                v.phys1      = {0.0f, 0.20f, 0.0f, 0.0f};
                dst.push_back(v);
            }
        };

        for (size_t s = 0; s + 1 < ns; ++s) {
            const float r0 = std::max(0.01f, static_cast<float>(stations_[s].r_in) * kVisScale - core_gap);
            const float y0 = kPitFloorY + static_cast<float>(stations_[s].z_in) * kVisScale;
            const float r1 = std::max(0.01f, static_cast<float>(stations_[s + 1].r_in) * kVisScale - core_gap);
            const float y1 = kPitFloorY + static_cast<float>(stations_[s + 1].z_in) * kVisScale;
            for (uint32_t it = 0; it < kNTheta; ++it) {
                const float t0 = static_cast<float>(it) * (2.0f * kPi / static_cast<float>(kNTheta));
                const float t1 = static_cast<float>(it + 1u) * (2.0f * kPi / static_cast<float>(kNTheta));
                emitLoamQuad({r0 * std::cos(t0), y0, r0 * std::sin(t0)},
                             {r0 * std::cos(t1), y0, r0 * std::sin(t1)},
                             {r1 * std::cos(t1), y1, r1 * std::sin(t1)},
                             {r1 * std::cos(t0), y1, r1 * std::sin(t0)});
            }
        }

        if (cutaway_active) {
            for (size_t s = 0; s + 1 < ns; ++s) {
                const float r0 = std::max(0.0f, static_cast<float>(stations_[s].r_in) * kVisScale - core_gap);
                const float r1 = std::max(0.0f, static_cast<float>(stations_[s + 1].r_in) * kVisScale - core_gap);
                if (std::abs(slice_x) >= r0 && std::abs(slice_x) >= r1) continue;
                const float y0 = kPitFloorY + static_cast<float>(stations_[s].z_in) * kVisScale;
                const float y1 = kPitFloorY + static_cast<float>(stations_[s + 1].z_in) * kVisScale;
                const float z0 = std::sqrt(std::max(0.0f, r0 * r0 - slice_x * slice_x));
                const float z1 = std::sqrt(std::max(0.0f, r1 * r1 - slice_x * slice_x));
                const Vec3 pts[6] = {{slice_x, y0, -z0}, {slice_x, y0, z0}, {slice_x, y1, z1},
                                     {slice_x, y0, -z0}, {slice_x, y1, z1}, {slice_x, y1, -z1}};
                for (const auto& pt : pts) {
                    SurfaceVertex sv{};
                    sv.pos_mat = {pt.x, pt.y, pt.z, 0.25f};
                    sv.nrm_stress = {1.0f, 0.0f, 0.0f, 0.0f};
                    sv.x0_grain = {pt.x, pt.z, pt.y, 4.0f};
                    sv.phys0 = {310.0f, 0.0f, 1.0f, 0.0f};
                    sv.phys1 = {0.0f, 1.0f, 0.0f, 0.25f};
                    out_cap.push_back(sv);
                }
            }
        }
    }

    // Continuous 3D revolved loam core (Kern) & outer domed loam cope (Mantel) with smooth gantry lift cope_dy!
    void buildLoamCoreAndCope(std::vector<SurfaceVertex>& dst,
                              std::vector<SurfaceVertex>& out_cap,
                              bool cutaway_active,
                              float slice_x,
                              float cope_dy = 0.0f) const {
        const size_t ns = stations_.size();
        const float cope_thick = 0.036f;
        const float core_gap   = 0.0015f;
        const float T_mould = static_cast<float>(std::min(avg_T_K_, 1050.0));

        auto emitLoamQuad = [&](Vec3 p0, Vec3 p1, Vec3 p2, Vec3 p3, float hot_face, float is_outer_cope) {
            const Vec3 n = norm3(cross3(p1 - p0, p2 - p0));
            const Vec3 pts[6] = {p0, p1, p2, p0, p2, p3};
            for (const auto& p : pts) {
                SurfaceVertex v{};
                v.pos_mat    = {p.x, p.y, p.z, 8.0f};
                v.nrm_stress = {n.x, n.y, n.z, 0.0f};
                v.x0_grain   = {p.x, p.z, p.y, 4.0f};
                v.phys0      = {T_mould, 0.0f, 1.0f, 0.0f};
                v.phys1      = {0.0f, hot_face, is_outer_cope, 0.0f};
                dst.push_back(v);
            }
        };

        struct RingPt { float r_in, y_in, r_out, y_out; };
        std::vector<RingPt> cope_rings(ns + 1);
        for (size_t s = 0; s < ns; ++s) {
            const float ri = static_cast<float>(stations_[s].r_out) * kVisScale + core_gap;
            const float yi = kPitFloorY + static_cast<float>(stations_[s].z_out) * kVisScale + cope_dy;
            cope_rings[s] = {ri, yi, ri + cope_thick, yi + ((s == ns - 1) ? 0.028f : 0.0f)};
        }
        const float top_y = kPitFloorY + static_cast<float>(stations_.back().z_out) * kVisScale + 0.048f + cope_dy;
        cope_rings[ns] = {0.018f, top_y, 0.062f, top_y + 0.014f};

        for (size_t s = 0; s < ns; ++s) {
            for (uint32_t it = 0; it < kNTheta; ++it) {
                const float t0 = static_cast<float>(it) * (2.0f * kPi / static_cast<float>(kNTheta));
                const float t1 = static_cast<float>(it + 1u) * (2.0f * kPi / static_cast<float>(kNTheta));
                const float c0 = std::cos(t0), s0 = std::sin(t0);
                const float c1 = std::cos(t1), s1 = std::sin(t1);

                emitLoamQuad(
                    {cope_rings[s].r_out * c0,     cope_rings[s].y_out,     cope_rings[s].r_out * s0},
                    {cope_rings[s].r_out * c1,     cope_rings[s].y_out,     cope_rings[s].r_out * s1},
                    {cope_rings[s + 1].r_out * c1, cope_rings[s + 1].y_out, cope_rings[s + 1].r_out * s1},
                    {cope_rings[s + 1].r_out * c0, cope_rings[s + 1].y_out, cope_rings[s + 1].r_out * s0},
                    0.05f, 1.0f);
                emitLoamQuad(
                    {cope_rings[s].r_in * c1,     cope_rings[s].y_in,     cope_rings[s].r_in * s1},
                    {cope_rings[s].r_in * c0,     cope_rings[s].y_in,     cope_rings[s].r_in * s0},
                    {cope_rings[s + 1].r_in * c0, cope_rings[s + 1].y_in, cope_rings[s + 1].r_in * s0},
                    {cope_rings[s + 1].r_in * c1, cope_rings[s + 1].y_in, cope_rings[s + 1].r_in * s1},
                    0.95f, 1.0f);
                if (s == ns - 1u) {
                    emitLoamQuad(
                        {cope_rings[ns].r_in * c0,  cope_rings[ns].y_in,  cope_rings[ns].r_in * s0},
                        {cope_rings[ns].r_out * c0, cope_rings[ns].y_out, cope_rings[ns].r_out * s0},
                        {cope_rings[ns].r_out * c1, cope_rings[ns].y_out, cope_rings[ns].r_out * s1},
                        {cope_rings[ns].r_in * c1,  cope_rings[ns].y_in,  cope_rings[ns].r_in * s1},
                        0.25f, 1.0f);
                }

                // Inner loam core (Kern) stays seated until cope is mostly lifted
                if (s + 1 < ns && cope_lift_ < 0.45f) {
                    const float r0 = std::max(0.01f, static_cast<float>(stations_[s].r_in) * kVisScale - core_gap);
                    const float y0 = kPitFloorY + static_cast<float>(stations_[s].z_in) * kVisScale;
                    const float r1 = std::max(0.01f, static_cast<float>(stations_[s + 1].r_in) * kVisScale - core_gap);
                    const float y1 = kPitFloorY + static_cast<float>(stations_[s + 1].z_in) * kVisScale;
                    emitLoamQuad(
                        {r0 * c0, y0, r0 * s0},
                        {r0 * c1, y0, r0 * s1},
                        {r1 * c1, y1, r1 * s1},
                        {r1 * c0, y1, r1 * s0},
                        0.85f, 0.0f);
                }
            }
        }

        if (cutaway_active) {
            auto emitCapQuad = [&](Vec3 p0, Vec3 p1, Vec3 p2, Vec3 p3) {
                const Vec3 pts[6] = {p0, p1, p2, p0, p2, p3};
                const float rims[6] = {0.0f, 0.0f, 0.5f, 0.0f, 0.5f, 0.5f};
                for (int k = 0; k < 6; ++k) {
                    SurfaceVertex sv{};
                    sv.pos_mat    = {pts[k].x, pts[k].y, pts[k].z, rims[k]};
                    sv.nrm_stress = {1.0f, 0.0f, 0.0f, 0.0f};
                    sv.x0_grain   = {pts[k].x, pts[k].z, pts[k].y, 4.0f};
                    sv.phys0      = {T_mould, 0.0f, 1.0f, 0.0f};
                    sv.phys1      = {0.0f, 1.0f, 0.0f, rims[k]};
                    out_cap.push_back(sv);
                }
            };

            const float cope_slice_x = slice_x - 0.060f;
            for (int side : {-1, 1}) {
                for (size_t s = 0; s < ns; ++s) {
                    const auto& a = cope_rings[s];
                    const auto& b = cope_rings[s + 1];
                    if (std::abs(cope_slice_x) >= a.r_out && std::abs(cope_slice_x) >= b.r_out) continue;
                    const float z0_out = static_cast<float>(side) * std::sqrt(std::max(0.0f, a.r_out * a.r_out - cope_slice_x * cope_slice_x));
                    const float z1_out = static_cast<float>(side) * std::sqrt(std::max(0.0f, b.r_out * b.r_out - cope_slice_x * cope_slice_x));
                    const float z0_in  = static_cast<float>(side) * std::sqrt(std::max(0.0f, a.r_in * a.r_in - cope_slice_x * cope_slice_x));
                    const float z1_in  = static_cast<float>(side) * std::sqrt(std::max(0.0f, b.r_in * b.r_in - cope_slice_x * cope_slice_x));
                    emitCapQuad({cope_slice_x, a.y_in, z0_in}, {cope_slice_x, a.y_out, z0_out},
                                {cope_slice_x, b.y_out, z1_out}, {cope_slice_x, b.y_in, z1_in});
                }
            }
            if (cope_lift_ < 0.45f) {
                for (size_t s = 0; s + 1 < ns; ++s) {
                    const float r0 = std::max(0.0f, static_cast<float>(stations_[s].r_in) * kVisScale - core_gap);
                    const float r1 = std::max(0.0f, static_cast<float>(stations_[s + 1].r_in) * kVisScale - core_gap);
                    if (std::abs(slice_x) >= r0 && std::abs(slice_x) >= r1) continue;
                    const float y0 = kPitFloorY + static_cast<float>(stations_[s].z_in) * kVisScale;
                    const float y1 = kPitFloorY + static_cast<float>(stations_[s + 1].z_in) * kVisScale;
                    const float z0 = std::sqrt(std::max(0.0f, r0 * r0 - slice_x * slice_x));
                    const float z1 = std::sqrt(std::max(0.0f, r1 * r1 - slice_x * slice_x));
                    emitCapQuad({slice_x, y0, -z0}, {slice_x, y0, z0}, {slice_x, y1, z1}, {slice_x, y1, -z1});
                }
            }
        }
    }

    // Real 3D cylindrical Luftpfeifen air vents passing cleanly straight through the continuous 3D dome cope!
    void buildLuftpfeifenVents3D(std::vector<SurfaceVertex>& dst, float cope_dy = 0.0f) const {
        constexpr int kSegs = 14;
        const float T_vent = static_cast<float>(std::min(avg_T_K_, 980.0));
        for (const auto& v : vents_) {
            const Vec3 p0 = ventBaseWorldPos(v) + Vec3{0.0f, cope_dy, 0.0f};
            const Vec3 p1 = ventTopWorldPos(v)  + Vec3{0.0f, cope_dy, 0.0f};
            const Vec3 axis = norm3(p1 - p0);
            const Vec3 ref = (std::abs(axis.y) < 0.9f) ? Vec3{0.0f, 1.0f, 0.0f} : Vec3{1.0f, 0.0f, 0.0f};
            const Vec3 u_ax = norm3(cross3(axis, ref));
            const Vec3 v_ax = cross3(axis, u_ax);
            const float r_in = v.radius_m * 0.62f;
            const float r_out = v.radius_m * 1.15f;

            auto emitVentQuad = [&](Vec3 a, Vec3 b, Vec3 c, Vec3 d, float is_bore) {
                const Vec3 n = norm3(cross3(b - a, c - a));
                const Vec3 pts[6] = {a, b, c, a, c, d};
                for (const auto& pt : pts) {
                    SurfaceVertex sv{};
                    sv.pos_mat    = {pt.x, pt.y, pt.z, 9.0f};
                    sv.nrm_stress = {n.x, n.y, n.z, 0.0f};
                    sv.x0_grain   = {pt.x, pt.y, pt.z, 3.0f};
                    sv.phys0      = {T_vent, 0.0f, 1.0f, 0.0f};
                    sv.phys1      = {0.0f, is_bore, 0.0f, 0.0f};
                    dst.push_back(sv);
                }
            };

            for (int i = 0; i < kSegs; ++i) {
                const float a0 = static_cast<float>(i) * (2.0f * kPi / static_cast<float>(kSegs));
                const float a1 = static_cast<float>(i + 1) * (2.0f * kPi / static_cast<float>(kSegs));
                const Vec3 dir0 = u_ax * std::cos(a0) + v_ax * std::sin(a0);
                const Vec3 dir1 = u_ax * std::cos(a1) + v_ax * std::sin(a1);

                emitVentQuad(p0 + dir0 * r_out, p0 + dir1 * r_out, p1 + dir1 * r_out, p1 + dir0 * r_out, 0.0f);
                emitVentQuad(p0 + dir1 * r_in, p0 + dir0 * r_in, p1 + dir0 * r_in, p1 + dir1 * r_in, 1.0f);
                emitVentQuad(p1 + dir0 * r_in, p1 + dir0 * r_out, p1 + dir1 * r_out, p1 + dir1 * r_in, 0.15f);
            }
        }
    }

    // Solid bronze wall cutaway cross-section cap at plane X = slice_x (respects pour_fill_!)
    void buildBellCutawayCap(std::vector<SurfaceVertex>& out_cap, float slice_x) const {
        const size_t ns = stations_.size();
        const uint32_t n_stat = static_cast<uint32_t>(ns) - 1u;

        for (int side : {-1, 1}) {
            for (uint32_t s = 0; s < n_stat; ++s) {
                const double s_frac = (static_cast<double>(s) + 0.5) / static_cast<double>(n_stat);
                if (pour_active_ && s_frac > pour_fill_ + 0.03) continue;

                const auto& st0 = stations_[s];
                const auto& st1 = stations_[s + 1u];
                const float r0_in  = static_cast<float>(st0.r_in)  * kVisScale;
                const float r0_out = static_cast<float>(st0.r_out) * kVisScale;
                const float r1_in  = static_cast<float>(st1.r_in)  * kVisScale;
                const float r1_out = static_cast<float>(st1.r_out) * kVisScale;
                if (std::abs(slice_x) >= r0_out && std::abs(slice_x) >= r1_out) continue;

                const float y0_in  = kPitFloorY + static_cast<float>(st0.z_in)  * kVisScale;
                const float y0_out = kPitFloorY + static_cast<float>(st0.z_out) * kVisScale;
                const float y1_in  = kPitFloorY + static_cast<float>(st1.z_in)  * kVisScale;
                const float y1_out = kPitFloorY + static_cast<float>(st1.z_out) * kVisScale;

                const float z0_in  = static_cast<float>(side) * std::sqrt(std::max(0.0f, r0_in  * r0_in  - slice_x * slice_x));
                const float z0_out = static_cast<float>(side) * std::sqrt(std::max(0.0f, r0_out * r0_out - slice_x * slice_x));
                const float z1_in  = static_cast<float>(side) * std::sqrt(std::max(0.0f, r1_in  * r1_in  - slice_x * slice_x));
                const float z1_out = static_cast<float>(side) * std::sqrt(std::max(0.0f, r1_out * r1_out - slice_x * slice_x));

                const float th_mid = std::atan2(0.5f * (z0_out + z1_out), slice_x);
                const float th_pos = (th_mid < 0.0f) ? (th_mid + 2.0f * kPi) : th_mid;
                const uint32_t it = std::min<uint32_t>(
                    static_cast<uint32_t>((th_pos / (2.0f * kPi)) * static_cast<float>(kNTheta)),
                    kNTheta - 1u);
                const auto& el = elems_[s * kNTheta + it];

                const Vec3 q[4] = {
                    {slice_x, y0_in,  z0_in},
                    {slice_x, y0_out, z0_out},
                    {slice_x, y1_out, z1_out},
                    {slice_x, y1_in,  z1_in},
                };
                const int tri[6] = {0, 1, 2, 0, 2, 3};
                for (int idx : tri) {
                    const Vec3& p = q[idx];
                    SurfaceVertex sv{};
                    sv.pos_mat    = {p.x, p.y, p.z, 0.0f};
                    sv.nrm_stress = {1.0f, 0.0f, 0.0f, 0.0f};
                    sv.x0_grain   = {p.x / kVisScale, p.z / kVisScale, (p.y - kPitFloorY) / kVisScale, static_cast<float>(el.ln_d_um)};
                    sv.phys0      = {static_cast<float>(el.T_K), static_cast<float>(el.f_delta),
                                     static_cast<float>(el.f_alpha), static_cast<float>(el.f_liq)};
                    sv.phys1      = {static_cast<float>(el.porosity), 0.0f, static_cast<float>(el.damage), 0.05f};
                    out_cap.push_back(sv);
                }
            }
        }
    }

    engine::audio::ModalAudioEngine* audio_ = nullptr;
    engine::MaterialCard cu_sn_card_{};
    CuSnKineticsParams kin_{};
    std::vector<engine::Level> commissions_;
    int commission_idx_ = 0;
    std::vector<engine::TargetState> targets_;
    engine::JudgeResult last_judge_{};

    BellStrickleParams strickle_{};
    int strickle_preset_ = 0;
    BellStage stage_ = BellStage::Moulding;
    float strickle_angle_ = 0.35f;
    float cope_lift_ = 0.0f;
    float cope_lift_target_ = 0.0f;

    std::vector<engine::fem3d::ProfileStation> stations_;
    engine::fem3d::HexMesh base_mesh_{};
    std::vector<BellElemState> elems_;
    std::vector<BellVent3D> vents_;
    uint32_t probe_elem_ = 0u;

    double tin_wt_pct_ = 20.0;
    double avg_T_K_ = 295.15;
    double max_T_K_ = 295.15;
    double last_solved_T_K_ = 295.15;
    double avg_porosity_ = 0.005;
    double avg_delta_ = 0.43;
    bool cracked_ = false;
    bool show_cope_ = true;
    bool pour_active_ = false;
    double pour_fill_ = 1.0;
    float sim_speed_ = 1.0f;
    double strike_timer_ = 0.0;
    double strike_amp_ = 0.0;
    bool modal_dirty_ = false;

    // Persistent background modal worker (ZERO .join() on UI thread!)
    std::atomic<uint64_t> state_gen_{0u};
    std::mutex worker_mtx_;
    std::condition_variable worker_cv_;
    std::condition_variable worker_done_cv_;
    bool worker_stop_ = false;
    bool worker_busy_ = false;
    bool has_pending_job_ = false;
    engine::fem3d::HexMesh pending_job_mesh_{};
    bool pending_job_cracked_ = false;
    uint64_t pending_job_gen_ = 0u;
    std::thread worker_thread_;

    mutable std::mutex modal_mtx_;
    engine::fem3d::ModalResult modal_result_{};
    std::vector<engine::fem3d::ModalMode> intact_ref_modes_;
    engine::fem3d::SparseSymCSC mass_ref_{};
    bool has_intact_ref_ = false;
    std::vector<double> mode_weights_;
    PerrinPartials partials_{};

    std::vector<FxParticle> fx_particles_;
    uint32_t fx_rng_ = 0x2468ACE1u;
};

// Build camera-facing steam/ember FX geometry for Bench 2 (no glass quench tank!)
inline void buildBellPitFxGeometry(std::vector<FxVertex>& dst,
                                   const std::vector<FxParticle>& particles,
                                   const OrbitCamera& cam) {
    const Vec3 fwd = norm3(cam.target - cam.eye());
    const Vec3 right = norm3(cross3(fwd, {0.0f, 1.0f, 0.0f}));
    const Vec3 up = cross3(right, fwd);

    for (const auto& p : particles) {
        const float u = std::clamp(p.life / std::max(p.max_life, 0.01f), 0.0f, 1.0f);
        const float alpha = std::sin(u * kPi) * ((p.kind == 2) ? 0.62f : 0.95f);
        const Vec3 rx = right * p.size;
        const Vec3 uy = up * p.size;
        const Vec3 c0 = p.pos - rx - uy;
        const Vec3 c1 = p.pos + rx - uy;
        const Vec3 c2 = p.pos + rx + uy;
        const Vec3 c3 = p.pos - rx + uy;
        const Vec3 corners[6] = {c0, c1, c2, c0, c2, c3};
        const Vec2 uvs[6] = {{-1, -1}, {1, -1}, {1, 1}, {-1, -1}, {1, 1}, {-1, 1}};
        for (int k = 0; k < 6; ++k) {
            FxVertex v{};
            v.pos_kind = {corners[k].x, corners[k].y, corners[k].z, static_cast<float>(p.kind)};
            v.nrm_alpha = {uvs[k].x, uvs[k].y, p.size, alpha};
            v.color_temp = {1.0f, 1.0f, 1.0f, p.temp_K};
            dst.push_back(v);
        }
    }
}
