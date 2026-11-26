#pragma once

// ============================================================================
// Bench 3: "The Live 3D Crucible & Free-Form Matter Sandbox"
// ============================================================================
// - Runs live 3D GPU SimEngine with selectable alloys:
//     [1] cards/fe_c          (Fe-0.8C Steel)
//     [2] cards/cu_sn_bronze  (Cu-20Sn Bell Bronze)
//     [3] cards/fe_ti         (.tdb-free B2 CsCl FeTi + C14 Fe2Ti Laves,
//                              real trained 1.52 KB FP16 AMLP active on GPU!)
// - Headless mode: 100% zero-copy vkCmdDrawIndexedIndirect sharing rhi::Context!
// - Interactive mode: Dedicated persistent background GPU+FEM worker executes
//   ALL particle builds, GPU uploads, MPM substeps, Surface Nets extractions,
//   mirror downloads, and Voxel-to-QM6 modal solves completely OFF the UI thread!
// ============================================================================
// Included inside namespace bench in apps/bench/main.cpp after shared math,
// vertex structs, FxParticle, resolveAssetPath, getExeDir, and appendBox.
// Requires "engine/surface_nets.h", <queue>, <unordered_map>, <condition_variable>.

enum class CrucibleAlloy : int {
    FeC  = 0, // cards/fe_c
    CuSn = 1, // cards/cu_sn_bronze
    FeTi = 2, // cards/fe_ti (.tdb-free B2/C14 + 1.52 KB FP16 AMLP)
};

struct CrucibleModalTelemetry {
    double f0_hz = 0.0;
    double f1_hz = 0.0;
    double f2_hz = 0.0;
    double f3_hz = 0.0;
    double f4_hz = 0.0;
    double f5_hz = 0.0;
    double q_inv = 0.0003;
    double solve_ms = 0.0;
    uint32_t hex_elems = 0u;
    uint32_t hex_nodes = 0u;
    bool valid = false;
};

struct CrucibleProbeState {
    double T_K = 420.0;
    double x_alloy = 44.0;   // Fe-C: wt% C | Cu-Sn: wt% Sn | Fe-Ti: at% Ti
    double f1 = 0.78;        // Fe-C: f_aust | Cu-Sn: f_liq | Fe-Ti: f_b2
    double f2 = 0.06;        // Fe-C: f_mart | Cu-Sn: f_delta | Fe-Ti: f_bcc
    double f3 = 0.16;        // Fe-C: f_pearl | Cu-Sn: f_alpha | Fe-Ti: f_laves
    double oxide_nm = 24.0;
    double ln_d_um = 3.1;
    double ln_rho = 28.2;
    double damage = 0.0;
};

class CrucibleSandbox {
public:
    static constexpr uint32_t kGridNx = 80u;
    static constexpr uint32_t kGridNy = 44u;
    static constexpr uint32_t kGridNz = 44u;
    static constexpr double   kDx     = 0.0025; // 2.5 mm sparse-brick cell spacing (200 x 110 x 110 mm domain)

    static constexpr float kMeshScale = 1.0f;
    static constexpr float kDomainCx  = 0.100f; // 40 * dx
    static constexpr float kDomainY0  = 0.015f; // 6 * dx
    static constexpr float kDomainCz  = 0.055f; // 22 * dx

    CrucibleSandbox(const engine::rhi::Context* shared_ctx,
                    engine::audio::ModalAudioEngine* audio,
                    bool enable_validation = false,
                    bool sync_init = true,
                    std::mutex* shared_rhi_mtx = nullptr)
        : audio_(audio), shared_rhi_mtx_(shared_rhi_mtx) {
        if (shared_ctx != nullptr) {
            ctx_ = shared_ctx;
        } else {
            owned_ctx_ = std::make_unique<engine::rhi::Context>(engine::rhi::ContextDesc{
                .app_name = "crucible_sandbox_3d",
                .gpu_index = -1,
                .enable_validation = enable_validation,
                .require_validation = false,
                .verbose = false,
            });
            ctx_ = owned_ctx_.get();
        }

        shader_dir_ = resolveEngineShaderDir();
        cards_[0] = engine::loadCardDirectory(resolveAssetPath("cards/fe_c"));
        cards_[1] = engine::loadCardDirectory(resolveAssetPath("cards/cu_sn_bronze"));
        cards_[2] = engine::loadCardDirectory(resolveAssetPath("cards/fe_ti"));

        startPersistentWorker();

        // Default to .tdb-free Fe-Ti showcase (real trained 1.52 KB FP16 AMLP active!)
        if (sync_init) {
            selectAlloy(CrucibleAlloy::FeTi, /*sync_modal=*/true);
        } else {
            selectAlloy(CrucibleAlloy::FeTi, /*sync_modal=*/false);
        }
    }

    ~CrucibleSandbox() {
        stopWorkers();
        if (ctx_ != nullptr && ctx_->device() != VK_NULL_HANDLE) {
            std::unique_lock<std::mutex> lk = lockRhi();
            ctx_->waitIdle();
        }
    }

    CrucibleSandbox(const CrucibleSandbox&) = delete;
    CrucibleSandbox& operator=(const CrucibleSandbox&) = delete;

    void stopWorkers() {
        {
            std::lock_guard<std::mutex> lk(worker_mtx_);
            worker_stop_ = true;
            pending_cmds_.clear();
        }
        worker_cv_.notify_all();
        if (worker_thread_.joinable()) {
            worker_thread_.join();
        }
    }

    void waitWorkersIdle() {
        std::unique_lock<std::mutex> lk(worker_mtx_);
        worker_done_cv_.wait(lk, [&]() { return !worker_busy_ && pending_cmds_.empty(); });
    }

    const engine::rhi::Context& rhiContext() const noexcept { return *ctx_; }
    uint32_t validationErrors() const noexcept { return owned_ctx_ ? owned_ctx_->validationErrorCount() : 0u; }
    uint32_t validationWarnings() const noexcept { return owned_ctx_ ? owned_ctx_->validationWarningCount() : 0u; }

    // Direct GPU Surface Nets buffers for zero-copy vkCmdDrawIndexedIndirect (headless / shared device)
    VkBuffer surfaceVertexBuffer() const noexcept { return surface_nets_ ? surface_nets_->vertexBuffer() : VK_NULL_HANDLE; }
    VkBuffer surfaceIndexBuffer() const noexcept { return surface_nets_ ? surface_nets_->indexBuffer() : VK_NULL_HANDLE; }
    VkBuffer surfaceIndirectBuffer() const noexcept { return surface_nets_ ? surface_nets_->indirectDrawBuffer() : VK_NULL_HANDLE; }

    void recordSurfaceNetsExtract(VkCommandBuffer cmd, bool record_timestamps = false) {
        if (!surface_nets_ || !sim_engine_) return;
        surface_nets_->recordExtract(cmd, *sim_engine_, makeExtractParams(), record_timestamps);
    }

    engine::SurfaceNetsStats extractSurfaceNetsSync() {
        std::unique_lock<std::mutex> rlk = lockRhi();
        if (!surface_nets_ || !sim_engine_) return {};
        const auto stats = surface_nets_->extract(*sim_engine_, makeExtractParams());
        {
            std::lock_guard<std::mutex> slk(state_mtx_);
            last_sn_stats_ = stats;
        }
        return stats;
    }

    engine::SurfaceMeshCpu downloadSurfaceMeshForMirror() {
        waitWorkersIdle();
        std::unique_lock<std::mutex> rlk = lockRhi();
        if (!surface_nets_) return {};
        return surface_nets_->downloadMesh();
    }

    // O(1) non-blocking swap of latest background-extracted mesh for interactive renderer (ZERO GPU stall!)
    bool consumeReadyMirrorMesh(engine::SurfaceMeshCpu& out_mesh) {
        std::lock_guard<std::mutex> lk(mirror_mtx_);
        if (!mirror_ready_) return false;
        out_mesh = std::move(ready_mirror_mesh_);
        mirror_ready_ = false;
        return true;
    }

    void selectAlloy(CrucibleAlloy alloy, bool sync_modal = false) {
        alloy_.store(static_cast<int>(alloy));
        crack_stage_.store(0);
        is_pouring_.store(false);
        pour_timer_ = 0.0;
        quench_timer_ = 0.0;
        strike_amp_ = 0.0;
        strike_timer_ = 0.0;
        fx_particles_.clear();
        if (audio_) audio_->setQuenchHeatFlux(0.0f);

        if (sync_modal) {
            waitWorkersIdle();
            execSelectAlloy(alloy, /*publish_mirror=*/false);
            execSolveModal();
        } else {
            enqueueCmd(WorkerCmd{CmdKind::SelectAlloy, static_cast<int>(alloy)});
        }
    }

    void cycleAlloy(bool sync_modal = false) {
        const int next = (alloy_.load() + 1) % 3;
        selectAlloy(static_cast<CrucibleAlloy>(next), sync_modal);
    }

    void resetSandbox(bool sync_modal = false) {
        selectAlloy(alloy(), sync_modal);
    }

    // [G] Molten Pour: heats & pours fresh free-form molten metal into the crucible mold
    void pourMolten(bool sync_extract = true) {
        crack_stage_.store(0);
        is_pouring_.store(true);
        pour_timer_ = 2.6;
        quench_timer_ = 0.0;
        if (audio_) audio_->setQuenchHeatFlux(0.0f);
        emitPourSparks(28);

        if (sync_extract) {
            waitWorkersIdle();
            execPourMolten(/*publish_mirror=*/false);
        } else {
            enqueueCmd(WorkerCmd{CmdKind::PourMolten, 0});
        }
    }

    // [Q] Quench / Freeze: rapidly cools molten/hot ingot into solid crystalline phases + Leidenfrost steam!
    void quenchSolidify(bool sync_modal = false) {
        is_pouring_.store(false);
        pour_timer_ = 0.0;
        quench_timer_ = 2.2;
        emitQuenchSteam(36);
        if (audio_) {
            audio_->setQuenchHeatFlux(0.75f, 0.0f);
        }

        if (sync_modal) {
            waitWorkersIdle();
            execQuenchSolidify(/*publish_mirror=*/false);
            execSolveModal();
        } else {
            enqueueCmd(WorkerCmd{CmdKind::QuenchSolidify, 0});
        }
    }

    // [K] Fracture / Crack Impact: carves real watertight 3D fissure via GPU Surface Nets!
    void impactCrack(bool sync_modal = false) {
        setCrackStage((crack_stage_.load() + 1) % 3, sync_modal);
    }

    void setCrackStage(int stage, bool sync_modal = false) {
        const int st = std::clamp(stage, 0, 2);
        crack_stage_.store(st);
        if (st > 0) {
            emitPourSparks(18);
            if (audio_) {
                const auto al = alloy();
                const float ping_hz = (al == CrucibleAlloy::FeTi) ? 4450.0f :
                                      (al == CrucibleAlloy::CuSn) ? 3150.0f : 3900.0f;
                (void)audio_->triggerCrackPing(1.05f, ping_hz, 0.0f);
            }
        }

        if (sync_modal) {
            waitWorkersIdle();
            execSetCrackStage(st, /*publish_mirror=*/false);
            execSolveModal();
        } else {
            enqueueCmd(WorkerCmd{CmdKind::SetCrackStage, st});
        }
    }

    // [Space / click] Strike the live 3D cast ingot -> rings immediately using latest Voxel-to-QM6 modes!
    void strikeIngot(bool sync_modal = false) {
        strike_amp_ = 1.0;
        strike_timer_ = 0.0;
        if (sync_modal) {
            waitWorkersIdle();
            execSolveModal();
        }

        std::lock_guard<std::mutex> lk(modal_mtx_);
        if (audio_ && modal_result_.success && !modal_result_.modes.empty()) {
            std::vector<double> amps(modal_result_.modes.size(), 0.0);
            double max_a = 1e-9;
            for (size_t k = 0; k < modal_result_.modes.size(); ++k) {
                const double base_w = 1.0 / (1.0 + 0.55 * static_cast<double>(k));
                amps[k] = base_w;
                max_a = std::max(max_a, amps[k]);
            }
            for (double& a : amps) a /= max_a;

            engine::audio::StrikeParams sp{};
            sp.gain = 0.78f;
            sp.mallet_hardness = (alloy() == CrucibleAlloy::FeTi) ? 0.92f : 0.84f;
            sp.pan = 0.0f;
            sp.normalize_amps = true;
            sp.replace_bank = true;
            (void)audio_->strike(modal_result_, amps, sp);
        }
    }

    // Per-frame live update on UI thread — 100% NON-BLOCKING (< 0.05 ms!)
    void stepFrame(double wall_dt) {
        const double dt = std::clamp(wall_dt, 0.0, 0.05);
        sim_time_ += dt;

        if (strike_amp_ > 1e-4) {
            strike_timer_ += dt;
            strike_amp_ *= std::exp(-dt * 1.85);
        }
        if (pour_timer_ > 0.0) {
            pour_timer_ = std::max(0.0, pour_timer_ - dt);
            if (pour_timer_ <= 0.0) is_pouring_.store(false);
            if (fx_particles_.size() < 220u) emitPourSparks(2);
        }
        if (quench_timer_ > 0.0) {
            quench_timer_ = std::max(0.0, quench_timer_ - dt);
            if (fx_particles_.size() < 220u) emitQuenchSteam(3);
            if (audio_) {
                audio_->setQuenchHeatFlux(static_cast<float>(std::clamp(quench_timer_ / 2.2, 0.0, 0.85)), 0.0f);
            }
        } else if (audio_) {
            audio_->setQuenchHeatFlux(0.0f);
        }

        // Advance FX particles (steam & molten sparks)
        for (size_t i = 0; i < fx_particles_.size();) {
            auto& p = fx_particles_[i];
            p.life += static_cast<float>(dt);
            if (p.life >= p.max_life) {
                fx_particles_[i] = fx_particles_.back();
                fx_particles_.pop_back();
            } else {
                p.pos += p.vel * static_cast<float>(dt);
                if (p.kind == 2) {
                    p.size += static_cast<float>(dt) * 0.016f;
                } else {
                    p.vel.y -= 1.6f * static_cast<float>(dt);
                }
                ++i;
            }
        }

        // Only enqueue periodic GPU substeps onto background worker while actively pouring/quenching!
        if (pour_timer_ > 0.0 || quench_timer_ > 0.0) {
            gpu_step_accum_ += dt;
            if (gpu_step_accum_ >= 0.14) {
                gpu_step_accum_ = 0.0;
                enqueueStepIfIdle();
            }
        }
    }

    void solveModalSync() {
        waitWorkersIdle();
        execSolveModal();
    }

    // Crucible diorama world offset for surface_mesh.vert
    Vec3 meshWorldOffset() const noexcept {
        return {-kDomainCx * kMeshScale, 0.044f - kDomainY0 * kMeshScale, -kDomainCz * kMeshScale};
    }

    float cutawayWorldX(float slice_t_norm) const noexcept {
        return (std::clamp(slice_t_norm, 0.05f, 0.95f) - 0.5f) * 0.165f;
    }

    bool raycastIngot(const Vec3& ro, const Vec3& rd) const noexcept {
        const Vec3 bmin{-0.090f, 0.038f, -0.032f};
        const Vec3 bmax{ 0.090f, 0.088f,  0.032f};
        float tmin = 0.0f, tmax = 100.0f;
        auto slab = [&](float o, float d, float lo, float hi) -> bool {
            if (std::abs(d) < 1e-8f) return (o >= lo && o <= hi);
            float t0 = (lo - o) / d;
            float t1 = (hi - o) / d;
            if (t0 > t1) std::swap(t0, t1);
            tmin = std::max(tmin, t0);
            tmax = std::min(tmax, t1);
            return tmax >= tmin;
        };
        return slab(ro.x, rd.x, bmin.x, bmax.x) &&
               slab(ro.y, rd.y, bmin.y, bmax.y) &&
               slab(ro.z, rd.z, bmin.z, bmax.z);
    }

    void buildDioramaGeometry(std::vector<SurfaceVertex>& dst,
                              bool cutaway_active,
                              float slice_x) const {
        appendBox(dst, {0.0f, -0.34f, 0.0f}, {1.6f, 0.02f, 1.4f}, 5.0f);
        appendBox(dst, {0.0f, 0.25f, -0.52f}, {1.6f, 0.65f, 0.02f}, 5.0f);

        appendBox(dst, {0.0f, -0.025f, 0.0f}, {0.58f, 0.025f, 0.26f}, 4.0f);
        appendBox(dst, {-0.50f, -0.18f, -0.19f}, {0.03f, 0.14f, 0.03f}, 4.0f);
        appendBox(dst, { 0.50f, -0.18f, -0.19f}, {0.03f, 0.14f, 0.03f}, 4.0f);
        appendBox(dst, {-0.50f, -0.18f,  0.19f}, {0.03f, 0.14f, 0.03f}, 4.0f);
        appendBox(dst, { 0.50f, -0.18f,  0.19f}, {0.03f, 0.14f, 0.03f}, 4.0f);

        appendBox(dst, {0.0f, 0.015f, 0.0f}, {0.165f, 0.015f, 0.105f}, 1.0f);
        appendBox(dst, {0.0f, 0.036f, 0.0f}, {0.130f, 0.008f, 0.072f}, 3.0f);
        appendBox(dst, { 0.000f, 0.048f, -0.068f}, {0.130f, 0.012f, 0.009f}, 1.0f);
        appendBox(dst, {-0.125f, 0.048f,  0.000f}, {0.010f, 0.012f, 0.072f}, 1.0f);
        appendBox(dst, { 0.125f, 0.048f,  0.000f}, {0.010f, 0.012f, 0.072f}, 1.0f);
        appendBox(dst, {-0.128f, 0.052f,  0.064f}, {0.007f, 0.014f, 0.007f}, 6.0f);
        appendBox(dst, { 0.128f, 0.052f,  0.064f}, {0.007f, 0.014f, 0.007f}, 6.0f);
        appendBox(dst, {-0.128f, 0.052f, -0.068f}, {0.007f, 0.014f, 0.007f}, 6.0f);
        appendBox(dst, { 0.128f, 0.052f, -0.068f}, {0.007f, 0.014f, 0.007f}, 6.0f);

        const float tilt = isPouring() ? -0.52f : -0.26f;
        appendBox(dst, {-0.235f, 0.018f, -0.025f}, {0.056f, 0.018f, 0.056f}, 1.0f);
        appendBox(dst, {-0.235f, 0.039f, -0.025f}, {0.044f, 0.005f, 0.044f}, 2.0f);
        const Vec3 cruc_pivot{-0.215f, 0.088f, -0.025f};
        appendOrientedBox(dst, cruc_pivot, { 0.00f, -0.028f,  0.00f}, {0.028f, 0.006f, 0.028f}, tilt, 3.0f);
        appendOrientedBox(dst, cruc_pivot, {-0.025f, 0.002f,  0.00f}, {0.006f, 0.032f, 0.028f}, tilt, 3.0f);
        appendOrientedBox(dst, cruc_pivot, { 0.025f, 0.000f,  0.00f}, {0.006f, 0.028f, 0.028f}, tilt, 3.0f);
        appendOrientedBox(dst, cruc_pivot, { 0.00f,  0.002f, -0.025f}, {0.028f, 0.032f, 0.006f}, tilt, 3.0f);
        appendOrientedBox(dst, cruc_pivot, { 0.00f,  0.002f,  0.025f}, {0.028f, 0.032f, 0.006f}, tilt, 3.0f);
        appendOrientedBox(dst, cruc_pivot, { 0.00f,  0.008f,  0.00f}, {0.020f, 0.012f, 0.020f}, tilt, 2.0f);
        appendOrientedBox(dst, cruc_pivot, { 0.036f, 0.022f,  0.00f}, {0.015f, 0.004f, 0.010f}, tilt, 6.0f);

        appendBox(dst, {0.26f, 0.012f, -0.02f}, {0.068f, 0.012f, 0.062f}, 1.0f);
        appendBox(dst, {0.26f, 0.028f, -0.05f}, {0.048f, 0.007f, 0.014f}, 3.0f);
        appendBox(dst, {0.26f, 0.028f, -0.02f}, {0.048f, 0.007f, 0.014f}, 6.0f);
        appendBox(dst, {0.26f, 0.028f,  0.01f}, {0.048f, 0.007f, 0.014f}, 3.0f);

        if (cutaway_active) {
            const float cy = 0.064f;
            appendBox(dst, {slice_x, cy - 0.026f, 0.0f}, {0.0014f, 0.0018f, 0.042f}, 6.0f);
            appendBox(dst, {slice_x, cy + 0.028f, 0.0f}, {0.0014f, 0.0018f, 0.042f}, 6.0f);
            appendBox(dst, {slice_x, cy + 0.001f, -0.042f}, {0.0014f, 0.028f, 0.0018f}, 6.0f);
            appendBox(dst, {slice_x, cy + 0.001f,  0.042f}, {0.0014f, 0.028f, 0.0018f}, 6.0f);
        }
    }

    // Thread-safe Accessors
    CrucibleAlloy alloy() const noexcept { return static_cast<CrucibleAlloy>(alloy_.load()); }
    const engine::MaterialCard& activeCard() const noexcept { return cards_[static_cast<size_t>(alloy_.load())]; }
    const char* alloyShortName() const noexcept {
        switch (alloy()) {
        case CrucibleAlloy::FeC:  return "FE-0.8C STEEL";
        case CrucibleAlloy::CuSn: return "CU-20SN BRONZE";
        case CrucibleAlloy::FeTi:
        default:                  return "FE-TI B2/C14 (.TDB-FREE)";
        }
    }
    bool amlpActive() const noexcept {
        const auto& c = activeCard();
        return c.has_mlp && ((c.mlp_header.flags & engine::kMlpFlagResidualEnabled) != 0u);
    }
    size_t amlpSizeBytes() const noexcept {
        const auto& c = activeCard();
        if (!c.has_mlp) return 0u;
        return sizeof(engine::MlpHeader) + sizeof(engine::MlpNormStats) +
               c.mlp_weight_half_data.size() * sizeof(uint16_t);
    }
    int crackStage() const noexcept { return crack_stage_.load(); }
    bool isPouring() const noexcept { return is_pouring_.load(); }
    double strikeAmp() const noexcept { return strike_amp_; }
    double strikeTimer() const noexcept { return strike_timer_; }
    uint32_t particleCount() const noexcept { return particle_count_.load(); }

    engine::SurfaceNetsStats surfaceStats() const {
        std::lock_guard<std::mutex> lk(state_mtx_);
        return last_sn_stats_;
    }
    engine::Counters3D simCounters() const {
        std::lock_guard<std::mutex> lk(state_mtx_);
        return last_counters_;
    }
    CrucibleProbeState probe() const {
        std::lock_guard<std::mutex> lk(state_mtx_);
        return probe_;
    }
    const std::vector<FxParticle>& fxParticles() const noexcept { return fx_particles_; }
    CrucibleModalTelemetry modalTelemetry() const {
        std::lock_guard<std::mutex> lk(modal_mtx_);
        return modal_tel_;
    }

private:
    enum class CmdKind : int {
        SelectAlloy = 0,
        PourMolten = 1,
        QuenchSolidify = 2,
        SetCrackStage = 3,
        StepGpu = 4,
    };
    struct WorkerCmd {
        CmdKind kind = CmdKind::StepGpu;
        int arg = 0;
    };

    std::unique_lock<std::mutex> lockRhi() const {
        if (shared_rhi_mtx_) return std::unique_lock<std::mutex>(*shared_rhi_mtx_);
        return std::unique_lock<std::mutex>();
    }

    void enqueueCmd(const WorkerCmd& cmd) {
        {
            std::lock_guard<std::mutex> lk(worker_mtx_);
            // Coalesce redundant pending commands of the same type
            if (!pending_cmds_.empty() && pending_cmds_.back().kind == cmd.kind) {
                pending_cmds_.back() = cmd;
            } else {
                pending_cmds_.push_back(cmd);
            }
        }
        worker_cv_.notify_one();
    }

    void enqueueStepIfIdle() {
        {
            std::lock_guard<std::mutex> lk(worker_mtx_);
            if (worker_busy_ || !pending_cmds_.empty()) return;
            pending_cmds_.push_back(WorkerCmd{CmdKind::StepGpu, 0});
        }
        worker_cv_.notify_one();
    }

    void startPersistentWorker() {
        worker_thread_ = std::thread([this]() {
            while (true) {
                WorkerCmd cmd{};
                {
                    std::unique_lock<std::mutex> lk(worker_mtx_);
                    worker_cv_.wait(lk, [&]() { return worker_stop_ || !pending_cmds_.empty(); });
                    if (worker_stop_) break;
                    cmd = pending_cmds_.front();
                    pending_cmds_.pop_front();
                    worker_busy_ = true;
                }

                if (cmd.kind == CmdKind::SelectAlloy) {
                    execSelectAlloy(static_cast<CrucibleAlloy>(cmd.arg), /*publish_mirror=*/true);
                    execSolveModal();
                } else if (cmd.kind == CmdKind::PourMolten) {
                    execPourMolten(/*publish_mirror=*/true);
                } else if (cmd.kind == CmdKind::QuenchSolidify) {
                    execQuenchSolidify(/*publish_mirror=*/true);
                    execSolveModal();
                } else if (cmd.kind == CmdKind::SetCrackStage) {
                    execSetCrackStage(cmd.arg, /*publish_mirror=*/true);
                    execSolveModal();
                } else if (cmd.kind == CmdKind::StepGpu) {
                    execPeriodicStepGpu();
                }

                {
                    std::lock_guard<std::mutex> lk(worker_mtx_);
                    worker_busy_ = false;
                }
                worker_done_cv_.notify_all();
            }
        });
    }

    void publishMirrorMeshFromGpuLocked() {
        if (!surface_nets_) return;
        auto cpu_mesh = surface_nets_->downloadMesh();
        {
            std::lock_guard<std::mutex> lk(mirror_mtx_);
            ready_mirror_mesh_ = std::move(cpu_mesh);
            mirror_ready_ = true;
        }
    }

    void execSelectAlloy(CrucibleAlloy al, bool publish_mirror) {
        worker_alloy_ = al;
        worker_crack_stage_ = 0;
        {
            std::unique_lock<std::mutex> rlk = lockRhi();
            rebuildSimAndExtractorLocked(al);
        }
        buildFreeFormCastIngot(al, /*molten=*/false);
        uploadAndStepGpu(al, 6u, /*kinetics_dt=*/0.05f, publish_mirror);
    }

    void execPourMolten(bool publish_mirror) {
        worker_crack_stage_ = 0;
        buildFreeFormCastIngot(worker_alloy_, /*molten=*/true);
        uploadAndStepGpu(worker_alloy_, 8u, /*kinetics_dt=*/0.04f, publish_mirror);
    }

    void execQuenchSolidify(bool publish_mirror) {
        const auto& card = cards_[static_cast<size_t>(worker_alloy_)];
        const double x_c = kDomainCx;
        const double y_c = kDomainY0 + 0.011;
        const double z_c = kDomainCz;

        for (size_t i = 0; i < host_parts_.size(); ++i) {
            auto& p = host_parts_[i];
            const double px = engine::decodeFixedPos3D(p.px_m[0], kDx);
            const double py = engine::decodeFixedPos3D(p.px_m[1], kDx);
            const double pz = engine::decodeFixedPos3D(p.px_m[2], kDx);

            const double rx = (px - x_c) / 0.078;
            const double ry = (py - y_c) / 0.014;
            const double rz = (pz - z_c) / 0.022;
            const double core_dist = std::sqrt(0.35 * rx * rx + ry * ry + rz * rz);
            const double core_frac = std::clamp(1.0 - core_dist * 0.72, 0.0, 1.0);

            float x_all = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f, ln_d = 3.0f, ln_rho = 28.0f, T_old = 300.0f, ox = 0.0f;
            engine::SimEngine::unpackMicroState(p.pz, x_all, f1, f2, f3, ln_d, ln_rho, T_old, ox);

            double T_new = 375.0 + 680.0 * core_frac * core_frac;
            if (worker_alloy_ == CrucibleAlloy::FeTi) {
                T_new = 400.0 + 700.0 * core_frac * core_frac;
                const double rim = 1.0 - core_frac;
                f1 = static_cast<float>(std::clamp(0.84 - 0.34 * rim, 0.35, 0.92));
                f3 = static_cast<float>(std::clamp(0.11 + 0.36 * rim, 0.06, 0.55));
                f2 = std::max(0.0f, 1.0f - f1 - f3);
                x_all = static_cast<float>(50.0 - 14.0 * rim);
                ox = static_cast<float>(18.0 + 26.0 * (0.4 + 0.6 * rim));
                ln_d = static_cast<float>(std::log(14.0 + 18.0 * core_frac));
                ln_rho = static_cast<float>(28.5 + 3.2 * rim);
            } else if (worker_alloy_ == CrucibleAlloy::CuSn) {
                T_new = 365.0 + 460.0 * core_frac * core_frac;
                f1 = 0.0f;
                f2 = static_cast<float>(0.36 + 0.16 * (1.0 - core_frac));
                f3 = 1.0f - f2;
                x_all = 20.0f;
                ox = static_cast<float>(10.0 + 12.0 * core_frac);
                ln_d = static_cast<float>(std::log(32.0 + 22.0 * core_frac));
            } else {
                T_new = 355.0 + 490.0 * core_frac * core_frac;
                f1 = static_cast<float>(0.04 * core_frac);
                f2 = static_cast<float>(std::clamp(0.86 - 0.68 * core_frac, 0.08, 0.90));
                f3 = std::max(0.0f, 1.0f - f1 - f2);
                x_all = 0.80f;
                ox = static_cast<float>(22.0 + 22.0 * (1.0 - core_frac));
                ln_d = static_cast<float>(std::log(12.0 + 14.0 * core_frac));
                ln_rho = static_cast<float>(29.0 + 5.0 * f2);
            }

            p.pv_h[0] *= 0.1f;
            p.pv_h[1] *= 0.1f;
            p.pv_h[2] *= 0.1f;
            p.pv_h[3] = static_cast<float>(card.specific_heat * (T_new - 293.15));
            engine::SimEngine::packMicroState(p.pz, x_all, f1, f2, f3, ln_d, ln_rho, static_cast<float>(T_new), ox);
        }

        uploadAndStepGpu(worker_alloy_, 10u, /*kinetics_dt=*/0.08f, publish_mirror);
    }

    void execSetCrackStage(int st, bool publish_mirror) {
        worker_crack_stage_ = st;
        applyCrackFieldToParticles();
        uploadAndStepGpu(worker_alloy_, 4u, /*kinetics_dt=*/0.03f, publish_mirror);
    }

    void execPeriodicStepGpu() {
        std::unique_lock<std::mutex> rlk = lockRhi();
        if (!sim_engine_ || !surface_nets_) return;
        sim_engine_->stepSubsteps(2u, 2.0e-7, 2u);
        sim_engine_->flushPendingG2P();
        const auto cnt = sim_engine_->readCounters();
        const auto sn = surface_nets_->extract(*sim_engine_, makeExtractParams());
        {
            std::lock_guard<std::mutex> slk(state_mtx_);
            last_counters_ = cnt;
            last_sn_stats_ = sn;
        }
        publishMirrorMeshFromGpuLocked();
    }

    void execSolveModal() {
        std::vector<engine::ParticleSoA> live_pts;
        {
            std::unique_lock<std::mutex> rlk = lockRhi();
            if (sim_engine_) {
                sim_engine_->downloadParticles(live_pts);
            } else {
                live_pts = host_parts_;
            }
        }
        const auto& card = cards_[static_cast<size_t>(worker_alloy_)];
        auto hex_mesh = buildVoxelHexMeshFromParticles(live_pts, card);
        runModalSolveOnMesh(std::move(hex_mesh));
    }

    static std::filesystem::path resolveEngineShaderDir() {
        const auto exe_dir = getExeDir();
        const std::filesystem::path candidates[] = {
            exe_dir / "shaders",
            exe_dir.parent_path() / "shaders",
            resolveAssetPath("shaders"),
            resolveAssetPath("build/shaders"),
            resolveAssetPath("build/Release/shaders"),
            std::filesystem::current_path() / "shaders",
            std::filesystem::current_path() / "build/shaders",
        };
        for (const auto& c : candidates) {
            if (!c.empty() && std::filesystem::exists(c / "surface_nets.comp.spv") &&
                std::filesystem::exists(c / "g2p2g.comp.spv")) {
                return c;
            }
        }
        return resolveAssetPath("shaders");
    }

    engine::SurfaceNetsExtractParams makeExtractParams() const noexcept {
        engine::SurfaceNetsExtractParams p{};
        p.target_body_id = 0u;
        p.phi_iso = 0.48f;
        p.crack_damage_threshold = 0.65f;
        p.crack_carve_gain = 0.92f;
        p.density_scale = 1.0f;
        p.smooth_iterations = 2u;
        p.smooth_lambda = 0.33f;
        p.smooth_mu = -0.34f;
        return p;
    }

    void rebuildSimAndExtractorLocked(CrucibleAlloy al) {
        surface_nets_.reset();
        sim_engine_.reset();

        const auto& card = cards_[static_cast<size_t>(al)];
        engine::SimConfig sc{};
        sc.grid_nx = kGridNx;
        sc.grid_ny = kGridNy;
        sc.grid_nz = kGridNz;
        sc.dx = kDx;
        sc.max_particles = 131072u;
        sc.max_bricks = 4096u;
        sc.slab_2d = false;
        sc.particles_per_cell = 8.0f;
        sc.single_field = true;
        sc.gravity[0] = 0.0f;
        sc.gravity[1] = -9.81f;
        sc.gravity[2] = 0.0f;
        sc.wall_friction = 0.35f;
        sc.ambient_T_K = 293.15f;
        sc.kinetics_dt = 0.05f;
        sc.thermal_substeps = 1.0f;
        sc.flags = engine::kSimFlagEnableThermal | engine::kSimFlagEnableKinetics |
                   (card.has_lut ? engine::kSimFlagUseThermoLut : 0u);
        sc.shader_dir = shader_dir_;

        const std::array<engine::MaterialCard, 1> mats = {card};
        sim_engine_ = std::make_unique<engine::SimEngine>(*ctx_, sc, mats);

        engine::SurfaceNetsConfig sn_cfg{};
        sn_cfg.max_bricks = sc.max_bricks;
        sn_cfg.max_vertices = 131072u;
        sn_cfg.max_indices = 786432u;
        sn_cfg.shader_dir = shader_dir_;
        surface_nets_ = std::make_unique<engine::SurfaceNetsExtractor>(*ctx_, sim_engine_->simSetLayout(), sn_cfg);
    }

    void buildFreeFormCastIngot(CrucibleAlloy al, bool molten) {
        host_parts_.clear();
        host_x0_.clear();
        host_parts_.reserve(32000u);
        host_x0_.reserve(32000u);

        const auto& card = cards_[static_cast<size_t>(al)];
        const double T_liq = (card.liquidus_K > 300.0) ? card.liquidus_K :
                             ((card.melting_point_K > 300.0) ? card.melting_point_K : 1600.0);

        const double x_c = kDomainCx;
        const double y_base = kDomainY0;
        const double z_c = kDomainCz;
        const double half_L = 0.076;
        const double half_W = 0.022;
        const double base_H = 0.022;

        for (int k = 8; k < 36; ++k) {
            for (int j = 5; j < 20; ++j) {
                for (int i = 6; i < 74; ++i) {
                    for (int sz = 0; sz < 2; ++sz) {
                        const double z = (static_cast<double>(k) + 0.25 + 0.5 * sz) * kDx;
                        for (int sy = 0; sy < 2; ++sy) {
                            const double y = (static_cast<double>(j) + 0.25 + 0.5 * sy) * kDx;
                            const double dy = y - y_base;
                            if (dy < 0.0) continue;

                            for (int sx = 0; sx < 2; ++sx) {
                                const double x = (static_cast<double>(i) + 0.25 + 0.5 * sx) * kDx;
                                const double dx_c = x - x_c;
                                const double dz_c = z - z_c;

                                const double u_x = dx_c / half_L;
                                const double draft = 1.0 - 0.14 * std::clamp(dy / base_H, 0.0, 1.0);
                                const double lobe = 1.0 + 0.16 * std::exp(-((dx_c + 0.032) * (dx_c + 0.032)) / (0.028 * 0.028));
                                const double local_W = half_W * draft * lobe;
                                const double local_L = half_L * draft;

                                const double ax = std::abs(dx_c) / std::max(local_L, 1e-4);
                                const double az = std::abs(dz_c) / std::max(local_W, 1e-4);
                                const double r_super = std::pow(ax, 4.0) + std::pow(az, 4.0);
                                if (r_super > 1.0) continue;

                                const double crown = 0.0045 * std::max(0.0, 1.0 - r_super);
                                const double pour_mound = 0.0042 * std::exp(-((dx_c + 0.032) * (dx_c + 0.032) + dz_c * dz_c) / (0.022 * 0.022));
                                const double ripple = 0.0010 * std::cos(std::hypot(dx_c + 0.032, dz_c) * 140.0);
                                const double local_H = base_H + crown + pour_mound + ripple;
                                if (dy > local_H) continue;

                                const double core_frac = std::clamp(1.0 - std::sqrt(0.35 * ax * ax + az * az * 0.65 + (dy / local_H - 0.45) * (dy / local_H - 0.45) * 1.4), 0.0, 1.0);
                                const double rim = 1.0 - core_frac;

                                double T_K = 420.0;
                                float x_all = 45.0f, f1 = 0.8f, f2 = 0.05f, f3 = 0.15f, ox = 22.0f;
                                float ln_d = 3.1f, ln_rho = 28.5f;

                                if (molten) {
                                    T_K = T_liq + 85.0 + 115.0 * core_frac;
                                    if (al == CrucibleAlloy::FeTi) {
                                        x_all = static_cast<float>(50.0 - 12.0 * rim);
                                        f1 = 0.55f; f2 = 0.25f; f3 = 0.20f; ox = 8.0f;
                                    } else if (al == CrucibleAlloy::CuSn) {
                                        x_all = 20.0f; f1 = 0.92f; f2 = 0.03f; f3 = 0.05f; ox = 4.0f;
                                    } else {
                                        x_all = 0.80f; f1 = 0.95f; f2 = 0.0f; f3 = 0.05f; ox = 6.0f;
                                    }
                                } else {
                                    if (al == CrucibleAlloy::FeTi) {
                                        T_K = 405.0 + 520.0 * core_frac * core_frac;
                                        x_all = static_cast<float>(50.0 - 14.0 * rim);
                                        f1 = static_cast<float>(std::clamp(0.84 - 0.34 * rim, 0.35, 0.92));
                                        f3 = static_cast<float>(std::clamp(0.11 + 0.36 * rim, 0.06, 0.55));
                                        f2 = std::max(0.0f, 1.0f - f1 - f3);
                                        ox = static_cast<float>(20.0 + 24.0 * rim);
                                        ln_d = static_cast<float>(std::log(16.0 + 16.0 * core_frac));
                                    } else if (al == CrucibleAlloy::CuSn) {
                                        T_K = 360.0 + 380.0 * core_frac * core_frac;
                                        x_all = 20.0f;
                                        f1 = 0.0f;
                                        f2 = static_cast<float>(0.36 + 0.16 * rim);
                                        f3 = 1.0f - f2;
                                        ox = static_cast<float>(10.0 + 10.0 * rim);
                                        ln_d = static_cast<float>(std::log(36.0 + 18.0 * core_frac));
                                    } else {
                                        T_K = 350.0 + 420.0 * core_frac * core_frac;
                                        x_all = 0.80f;
                                        f1 = static_cast<float>(0.04 * core_frac);
                                        f2 = static_cast<float>(std::clamp(0.84 - 0.65 * core_frac, 0.08, 0.90));
                                        f3 = std::max(0.0f, 1.0f - f1 - f2);
                                        ox = static_cast<float>(24.0 + 20.0 * rim);
                                        ln_d = static_cast<float>(std::log(14.0 + 12.0 * core_frac));
                                    }
                                }

                                engine::ParticleSoA p{};
                                p.px_m[0] = engine::encodeFixedPos3D(x, kDx);
                                p.px_m[1] = engine::encodeFixedPos3D(y, kDx);
                                p.px_m[2] = engine::encodeFixedPos3D(z, kDx);
                                p.px_m[3] = engine::packParticleMeta(0u, /*body_id=*/1u, 0u, static_cast<uint32_t>((i + j * 7 + k * 13) & 0xFFu));
                                p.pv_h[0] = 0.0f;
                                p.pv_h[1] = molten ? static_cast<float>(-0.04 * (dy / local_H)) : 0.0f;
                                p.pv_h[2] = 0.0f;
                                p.pv_h[3] = static_cast<float>(card.specific_heat * (T_K - 293.15));
                                p.ph2_s[1] = 0.0f;
                                p.ph2_s[2] = 0.0f;
                                engine::SimEngine::packMicroState(p.pz, x_all, f1, f2, f3, ln_d, ln_rho, static_cast<float>(T_K), ox);
                                const uint8_t fib_s = static_cast<uint8_t>(std::clamp(0.35 + 0.45 * std::abs(u_x), 0.0, 1.0) * 255.0);
                                p.pc2_f[1] = engine::packOct24Aux8(1.0f, 0.0f, 0.0f, fib_s);

                                engine::ParticleRestCrack rc{};
                                rc.x0[0] = static_cast<float>(x);
                                rc.x0[1] = static_cast<float>(y);
                                rc.x0[2] = static_cast<float>(z);
                                rc.crack_oct24_flags8 = 0u;

                                host_parts_.push_back(p);
                                host_x0_.push_back(rc);
                            }
                        }
                    }
                }
            }
        }
        particle_count_.store(static_cast<uint32_t>(host_parts_.size()));
        applyCrackFieldToParticles();
    }

    void applyCrackFieldToParticles() {
        const double x_crack = kDomainCx - 0.024;
        const double z_c = kDomainCz;
        const double y_base = kDomainY0;
        const float n_x = 0.96f;
        const float n_y = 0.0f;
        const float n_z = 0.28f;

        for (size_t i = 0; i < host_parts_.size(); ++i) {
            auto& p = host_parts_[i];
            auto& rc = host_x0_[i];
            const double px = engine::decodeFixedPos3D(p.px_m[0], kDx);
            const double py = engine::decodeFixedPos3D(p.px_m[1], kDx);
            const double pz = engine::decodeFixedPos3D(p.px_m[2], kDx);

            bool in_crack = false;
            double d_plane = 1.0;
            if (worker_crack_stage_ > 0) {
                const double zig = 0.0020 * std::sin((pz - z_c) * 160.0 + (py - y_base) * 85.0);
                d_plane = std::abs((px - x_crack) * n_x + (pz - z_c) * n_z + zig);
                if (worker_crack_stage_ == 1) {
                    in_crack = (d_plane <= 0.0042) && (py >= y_base + 0.0065);
                } else {
                    in_crack = (d_plane <= 0.0048);
                }
            }

            const uint32_t mat_id = engine::unpackMatId(p.px_m[3]);
            const uint32_t body_id = engine::unpackBodyId(p.px_m[3]);
            const uint32_t seed = engine::unpackSeed(p.px_m[3]);

            if (in_crack) {
                p.ph2_s[2] = 0.96f;
                p.px_m[3] = engine::packParticleMeta(mat_id, body_id, engine::kRegimeCracked, seed);
                rc.crack_oct24_flags8 = engine::packOct24Aux8(n_x, n_y, n_z, 1u);
            } else if (worker_crack_stage_ > 0 && d_plane <= 0.0095 &&
                       (worker_crack_stage_ == 2 || py >= y_base + 0.0055)) {
                const float halo = static_cast<float>(std::clamp(1.0 - (d_plane - 0.0042) / 0.0055, 0.0, 1.0));
                p.ph2_s[2] = 0.56f * halo;
                p.px_m[3] = engine::packParticleMeta(mat_id, body_id, 0u, seed);
                rc.crack_oct24_flags8 = 0u;
            } else {
                p.ph2_s[2] = 0.0f;
                p.px_m[3] = engine::packParticleMeta(mat_id, body_id, 0u, seed);
                rc.crack_oct24_flags8 = 0u;
            }
        }
    }

    void uploadAndStepGpu(CrucibleAlloy /*al*/, uint32_t substeps, float kinetics_dt, bool publish_mirror) {
        std::unique_lock<std::mutex> rlk = lockRhi();
        if (!sim_engine_ || host_parts_.empty()) return;
        auto sc = sim_engine_->config();
        sc.kinetics_dt = kinetics_dt;
        sim_engine_->setConfig(sc);
        sim_engine_->uploadParticles(host_parts_, host_x0_);
        sim_engine_->stepSubsteps(substeps, 2.0e-7, substeps);
        sim_engine_->flushPendingG2P();
        const auto cnt = sim_engine_->computeStatsAndReadCounters();
        const auto sn = surface_nets_ ? surface_nets_->extract(*sim_engine_, makeExtractParams()) : engine::SurfaceNetsStats{};
        refreshProbeFromGpuLocked();
        {
            std::lock_guard<std::mutex> slk(state_mtx_);
            last_counters_ = cnt;
            last_sn_stats_ = sn;
        }
        if (publish_mirror) {
            publishMirrorMeshFromGpuLocked();
        }
    }

    void refreshProbeFromGpuLocked() {
        if (!sim_engine_) return;
        std::vector<engine::ParticleSoA> live;
        sim_engine_->downloadParticles(live);
        if (live.empty()) return;

        double sT = 0.0, sX = 0.0, sF1 = 0.0, sF2 = 0.0, sF3 = 0.0, sOx = 0.0, sD = 0.0, sRho = 0.0, sDmg = 0.0;
        uint32_t cnt = 0u;
        for (size_t i = 0; i < live.size(); i += 7u) {
            float x_all = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f, ln_d = 3.0f, ln_rho = 28.0f, T_K = 300.0f, ox = 0.0f;
            engine::SimEngine::unpackMicroState(live[i].pz, x_all, f1, f2, f3, ln_d, ln_rho, T_K, ox);
            if (!std::isfinite(T_K) || T_K < 200.0f) continue;
            sT += T_K; sX += x_all; sF1 += f1; sF2 += f2; sF3 += f3;
            sOx += ox; sD += ln_d; sRho += ln_rho; sDmg = std::max(sDmg, static_cast<double>(live[i].ph2_s[2]));
            ++cnt;
        }
        if (cnt > 0u) {
            const double inv = 1.0 / static_cast<double>(cnt);
            CrucibleProbeState pr{};
            pr.T_K = sT * inv;
            pr.x_alloy = sX * inv;
            pr.f1 = sF1 * inv;
            pr.f2 = sF2 * inv;
            pr.f3 = sF3 * inv;
            pr.oxide_nm = sOx * inv;
            pr.ln_d_um = sD * inv;
            pr.ln_rho = sRho * inv;
            pr.damage = (worker_crack_stage_ > 0) ? std::max(0.75, sDmg) : sDmg;
            std::lock_guard<std::mutex> slk(state_mtx_);
            probe_ = pr;
        }
    }

    static engine::fem3d::HexMesh buildVoxelHexMeshFromParticles(
        const std::vector<engine::ParticleSoA>& particles,
        const engine::MaterialCard& card) {
        constexpr double kVoxDx = 3.0 * kDx;
        constexpr int kNxV = static_cast<int>((kGridNx + 2u) / 3u) + 2;
        constexpr int kNyV = static_cast<int>((kGridNy + 2u) / 3u) + 2;
        constexpr int kNzV = static_cast<int>((kGridNz + 2u) / 3u) + 2;
        const size_t total_vox = static_cast<size_t>(kNxV) * kNyV * kNzV;

        struct VoxAccum {
            uint32_t count = 0u;
            double sum_T = 0.0;
            double sum_dmg = 0.0;
        };
        std::vector<VoxAccum> grid(total_vox);
        auto vIdx = [&](int x, int y, int z) -> size_t {
            return (static_cast<size_t>(z) * kNyV + static_cast<size_t>(y)) * kNxV + static_cast<size_t>(x);
        };

        const double T_liq = (card.liquidus_K > 300.0) ? card.liquidus_K :
                             ((card.melting_point_K > 300.0) ? card.melting_point_K : 1600.0);

        for (const auto& p : particles) {
            const uint32_t reg = engine::unpackRegimeFlags(p.px_m[3]);
            if ((reg & engine::kRegimeFailed) != 0u) continue;
            const double dmg = static_cast<double>(p.ph2_s[2]);
            if (dmg > 0.72) continue;

            float x_all = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f, ln_d = 3.0f, ln_rho = 28.0f, T_K = 300.0f, ox = 0.0f;
            engine::SimEngine::unpackMicroState(p.pz, x_all, f1, f2, f3, ln_d, ln_rho, T_K, ox);
            if (T_K > T_liq + 40.0) continue;

            const double px = engine::decodeFixedPos3D(p.px_m[0], kDx);
            const double py = engine::decodeFixedPos3D(p.px_m[1], kDx);
            const double pz = engine::decodeFixedPos3D(p.px_m[2], kDx);
            const int vx = std::clamp(static_cast<int>(std::floor(px / kVoxDx)), 0, kNxV - 1);
            const int vy = std::clamp(static_cast<int>(std::floor(py / kVoxDx)), 0, kNyV - 1);
            const int vz = std::clamp(static_cast<int>(std::floor(pz / kVoxDx)), 0, kNzV - 1);

            auto& acc = grid[vIdx(vx, vy, vz)];
            ++acc.count;
            acc.sum_T += T_K;
            acc.sum_dmg += dmg;
        }

        std::vector<uint8_t> occ(total_vox, 0u);
        for (size_t i = 0; i < total_vox; ++i) {
            if (grid[i].count >= 14u) occ[i] = 1u;
        }

        std::vector<int32_t> comp_id(total_vox, -1);
        int32_t best_comp = -1;
        size_t best_size = 0u;
        int32_t cur_comp = 0;
        const int dirs[6][3] = {{1,0,0},{-1,0,0},{0,1,0},{0,-1,0},{0,0,1},{0,0,-1}};
        std::queue<std::array<int, 3>> q;

        for (int z = 0; z < kNzV; ++z) {
            for (int y = 0; y < kNyV; ++y) {
                for (int x = 0; x < kNxV; ++x) {
                    const size_t idx = vIdx(x, y, z);
                    if (!occ[idx] || comp_id[idx] >= 0) continue;
                    size_t sz = 0u;
                    comp_id[idx] = cur_comp;
                    q.push({x, y, z});
                    while (!q.empty()) {
                        const auto c = q.front();
                        q.pop();
                        ++sz;
                        for (const auto& d : dirs) {
                            const int nx = c[0] + d[0], ny = c[1] + d[1], nz = c[2] + d[2];
                            if (nx < 0 || ny < 0 || nz < 0 || nx >= kNxV || ny >= kNyV || nz >= kNzV) continue;
                            const size_t nidx = vIdx(nx, ny, nz);
                            if (occ[nidx] && comp_id[nidx] < 0) {
                                comp_id[nidx] = cur_comp;
                                q.push({nx, ny, nz});
                            }
                        }
                    }
                    if (sz > best_size) {
                        best_size = sz;
                        best_comp = cur_comp;
                    }
                    ++cur_comp;
                }
            }
        }

        engine::fem3d::HexMesh mesh{};
        if (best_comp < 0 || best_size < 4u) {
            engine::fem3d::HexMaterial m{};
            m.E = (card.E > 1e8) ? card.E : 210.0e9;
            m.nu = (card.nu > 0.05 && card.nu < 0.48) ? card.nu : 0.28;
            m.rho = (card.rho > 100.0) ? card.rho : 6500.0;
            m.q_inv = (card.q_inv_acoustic > 1e-6) ? card.q_inv_acoustic : 0.0003;
            return engine::fem3d::HexMesh::makeBox(0.14, 0.02, 0.04, 12u, 2u, 3u, m);
        }

        std::unordered_map<uint64_t, uint32_t> node_map;
        node_map.reserve(best_size * 2u);
        auto getNode = [&](int gx, int gy, int gz) -> uint32_t {
            const uint64_t key = (static_cast<uint64_t>(gx) << 40u) |
                                 (static_cast<uint64_t>(gy) << 20u) |
                                 static_cast<uint64_t>(gz);
            auto it = node_map.find(key);
            if (it != node_map.end()) return it->second;
            const uint32_t id = static_cast<uint32_t>(mesh.nodes.size());
            mesh.nodes.push_back({gx * kVoxDx, gy * kVoxDx, gz * kVoxDx});
            node_map.emplace(key, id);
            return id;
        };

        const double E_base = (card.E > 1e8) ? card.E : 210.0e9;
        const double nu_base = (card.nu > 0.05 && card.nu < 0.48) ? card.nu : 0.28;
        const double rho_base = (card.rho > 100.0) ? card.rho : 6500.0;
        const double q_base = (card.q_inv_acoustic > 1e-6) ? card.q_inv_acoustic : 0.0003;

        mesh.elements.reserve(best_size);
        for (int z = 0; z < kNzV; ++z) {
            for (int y = 0; y < kNyV; ++y) {
                for (int x = 0; x < kNxV; ++x) {
                    const size_t idx = vIdx(x, y, z);
                    if (comp_id[idx] != best_comp) continue;
                    const auto& acc = grid[idx];
                    const double avg_T = acc.sum_T / static_cast<double>(acc.count);
                    const double avg_D = std::clamp(acc.sum_dmg / static_cast<double>(acc.count), 0.0, 0.92);
                    const double t_soft = std::clamp(1.0 - 3.2e-4 * std::max(avg_T - 293.15, 0.0), 0.50, 1.0);

                    engine::fem3d::HexElement he{};
                    he.nodes[0] = getNode(x,     y,     z);
                    he.nodes[1] = getNode(x + 1, y,     z);
                    he.nodes[2] = getNode(x + 1, y + 1, z);
                    he.nodes[3] = getNode(x,     y + 1, z);
                    he.nodes[4] = getNode(x,     y,     z + 1);
                    he.nodes[5] = getNode(x + 1, y,     z + 1);
                    he.nodes[6] = getNode(x + 1, y + 1, z + 1);
                    he.nodes[7] = getNode(x,     y + 1, z + 1);

                    he.mat.E = E_base * t_soft;
                    he.mat.nu = nu_base;
                    he.mat.rho = rho_base;
                    he.mat.damage = avg_D;
                    he.mat.q_inv = q_base * (1.0 + 0.0015 * std::max(avg_T - 293.15, 0.0));
                    mesh.elements.push_back(he);
                }
            }
        }
        return mesh;
    }

    void runModalSolveOnMesh(engine::fem3d::HexMesh mesh) {
        engine::fem3d::ModalOptions opts{};
        opts.num_modes = 8u;
        opts.formulation = engine::fem3d::ElementFormulation::QM6_EAS9;
        opts.free_free = true;
        auto res = engine::fem3d::solveModal(mesh, {}, opts);

        std::lock_guard<std::mutex> lk(modal_mtx_);
        if (res.success && !res.modes.empty()) {
            modal_tel_.f0_hz = res.modes[0].freq_hz;
            modal_tel_.f1_hz = (res.modes.size() > 1u) ? res.modes[1].freq_hz : 0.0;
            modal_tel_.f2_hz = (res.modes.size() > 2u) ? res.modes[2].freq_hz : 0.0;
            modal_tel_.f3_hz = (res.modes.size() > 3u) ? res.modes[3].freq_hz : 0.0;
            modal_tel_.f4_hz = (res.modes.size() > 4u) ? res.modes[4].freq_hz : 0.0;
            modal_tel_.f5_hz = (res.modes.size() > 5u) ? res.modes[5].freq_hz : 0.0;
            modal_tel_.q_inv = 2.0 * res.modes[0].zeta;
            modal_tel_.solve_ms = res.total_ms;
            modal_tel_.hex_elems = mesh.numElements();
            modal_tel_.hex_nodes = mesh.numNodes();
            modal_tel_.valid = true;
            modal_result_ = std::move(res);
            last_hex_mesh_ = std::move(mesh);
        }
    }

    float randf() noexcept {
        fx_rng_ = fx_rng_ * 1664525u + 1013904223u;
        return static_cast<float>(fx_rng_ & 0xFFFFu) / 65535.0f;
    }

    void emitPourSparks(int count) {
        for (int k = 0; k < count && fx_particles_.size() < 240u; ++k) {
            FxParticle p{};
            p.kind = 3;
            p.pos = {-0.032f + (randf() - 0.5f) * 0.06f, 0.070f + randf() * 0.018f, (randf() - 0.5f) * 0.032f};
            const float ang = randf() * 2.0f * kPi;
            const float spd = 0.14f + randf() * 0.34f;
            p.vel = {std::cos(ang) * spd, 0.16f + randf() * 0.28f, std::sin(ang) * spd};
            p.size = 0.0028f + randf() * 0.0030f;
            p.max_life = 0.35f + randf() * 0.45f;
            p.temp_K = 1480.0f + randf() * 280.0f;
            fx_particles_.push_back(p);
        }
    }

    void emitQuenchSteam(int count) {
        for (int k = 0; k < count && fx_particles_.size() < 240u; ++k) {
            FxParticle p{};
            p.kind = 2;
            p.pos = {(randf() - 0.5f) * 0.14f, 0.066f + randf() * 0.018f, (randf() - 0.5f) * 0.044f};
            p.vel = {(randf() - 0.5f) * 0.03f, 0.10f + randf() * 0.12f, (randf() - 0.5f) * 0.03f};
            p.size = 0.009f + randf() * 0.012f;
            p.max_life = 0.65f + randf() * 0.65f;
            p.temp_K = static_cast<float>(probe().T_K);
            fx_particles_.push_back(p);
        }
    }

    // Resource order matters: owned_ctx_ destroyed LAST (after sim_engine_ & surface_nets_)!
    std::unique_ptr<engine::rhi::Context> owned_ctx_;
    const engine::rhi::Context* ctx_ = nullptr;
    std::mutex* shared_rhi_mtx_ = nullptr;
    engine::audio::ModalAudioEngine* audio_ = nullptr;
    std::filesystem::path shader_dir_;
    std::array<engine::MaterialCard, 3> cards_{};

    std::unique_ptr<engine::SimEngine> sim_engine_;
    std::unique_ptr<engine::SurfaceNetsExtractor> surface_nets_;

    std::atomic<int> alloy_{static_cast<int>(CrucibleAlloy::FeTi)};
    std::atomic<int> crack_stage_{0};
    std::atomic<bool> is_pouring_{false};
    std::atomic<uint32_t> particle_count_{0u};
    CrucibleAlloy worker_alloy_ = CrucibleAlloy::FeTi;
    int worker_crack_stage_ = 0;

    double pour_timer_ = 0.0;
    double quench_timer_ = 0.0;
    double sim_time_ = 0.0;
    double gpu_step_accum_ = 0.0;
    double strike_amp_ = 0.0;
    double strike_timer_ = 0.0;

    std::vector<engine::ParticleSoA> host_parts_;
    std::vector<engine::ParticleRestCrack> host_x0_;

    mutable std::mutex state_mtx_;
    engine::SurfaceNetsStats last_sn_stats_{};
    engine::Counters3D last_counters_{};
    CrucibleProbeState probe_{};

    // Double-buffered non-blocking mirror mesh delivery to interactive UI thread
    std::mutex mirror_mtx_;
    engine::SurfaceMeshCpu ready_mirror_mesh_{};
    bool mirror_ready_ = false;

    // Persistent background GPU+FEM worker
    std::mutex worker_mtx_;
    std::condition_variable worker_cv_;
    std::condition_variable worker_done_cv_;
    bool worker_stop_ = false;
    bool worker_busy_ = false;
    std::deque<WorkerCmd> pending_cmds_;
    std::thread worker_thread_;

    mutable std::mutex modal_mtx_;
    engine::fem3d::HexMesh last_hex_mesh_{};
    engine::fem3d::ModalResult modal_result_{};
    CrucibleModalTelemetry modal_tel_{};

    std::vector<FxParticle> fx_particles_;
    uint32_t fx_rng_ = 0x51A7BEEFu;
};

// Camera presets tailored for Bench 3 ("The Live 3D Crucible")
inline void snapCruciblePreset(OrbitCamera& cam, int preset) noexcept {
    if (preset == 1) {
        cam.target = {0.0f, 0.058f, 0.0f};
        cam.yaw = 0.44f;
        cam.pitch = 0.40f;
        cam.distance = 0.42f;
    } else if (preset == 2) {
        cam.target = {0.0f, 0.050f, 0.0f};
        cam.yaw = 0.0f;
        cam.pitch = 1.32f;
        cam.distance = 0.48f;
    } else {
        cam.target = {-0.020f, 0.058f, 0.0f};
        cam.yaw = 0.48f;
        cam.pitch = 0.38f;
        cam.distance = 0.37f;
    }
}

inline void buildCrucibleFxGeometry(std::vector<FxVertex>& dst,
                                    const std::vector<FxParticle>& particles,
                                    const OrbitCamera& cam) {
    const Vec3 fwd = norm3(cam.target - cam.eye());
    const Vec3 right = norm3(cross3(fwd, {0.0f, 1.0f, 0.0f}));
    const Vec3 up = cross3(right, fwd);

    for (const auto& p : particles) {
        const float u = std::clamp(p.life / std::max(p.max_life, 0.01f), 0.0f, 1.0f);
        const float alpha = std::sin(u * kPi) * ((p.kind == 2) ? 0.56f : 0.95f);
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
