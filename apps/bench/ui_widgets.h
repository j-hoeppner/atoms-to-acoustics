#pragma once

// ============================================================================
// Immediate-Mode Mouse-First 2D Workshop UI & Interactive Strickle-Board Editor
// ============================================================================
// Included inside namespace bench in apps/bench/main.cpp right after
// pushHudRect / pushHudText and BellPitSim / BellStrickleParams.
// Renders cleanly through the existing Vulkan HUD pipeline (hud.vert/frag):
//   mode 0 = flat solid rect / polygon / line segment
//   mode 1 = 5x7 crisp bitmap font atlas
//   mode 5 = anti-aliased circular knob / draggable strickle handle
//   mode 6 = subtly shaded workshop button / tab panel
// ============================================================================

struct UiRect {
    float x = 0.0f;
    float y = 0.0f;
    float w = 0.0f;
    float h = 0.0f;

    bool contains(float px, float py) const noexcept {
        return px >= x && px <= (x + w) && py >= y && py <= (y + h);
    }
};

struct UiPalette {
    Vec4 panelBg     {0.96f, 0.95f, 0.92f, 0.92f};
    Vec4 panelHeader {0.16f, 0.18f, 0.22f, 0.94f};
    Vec4 panelDark   {0.13f, 0.15f, 0.19f, 0.90f};
    Vec4 borderWarm  {0.62f, 0.48f, 0.24f, 0.96f};
    Vec4 borderMuted {0.68f, 0.66f, 0.61f, 0.92f};
    Vec4 btnIdle     {0.91f, 0.89f, 0.85f, 0.95f};
    Vec4 btnHover    {0.98f, 0.94f, 0.84f, 0.98f};
    Vec4 btnActive   {0.84f, 0.44f, 0.14f, 0.98f};
    Vec4 btnDone     {0.82f, 0.92f, 0.84f, 0.96f};
    Vec4 inkDark     {0.11f, 0.12f, 0.15f, 1.00f};
    Vec4 inkMuted    {0.34f, 0.36f, 0.40f, 1.00f};
    Vec4 inkLight    {0.97f, 0.96f, 0.93f, 1.00f};
    Vec4 accentAmber {0.82f, 0.38f, 0.10f, 1.00f};
    Vec4 accentGold  {0.84f, 0.62f, 0.18f, 1.00f};
    Vec4 accentBlue  {0.14f, 0.46f, 0.78f, 1.00f};
    Vec4 accentGreen {0.16f, 0.56f, 0.30f, 1.00f};
    Vec4 accentRed   {0.78f, 0.16f, 0.12f, 1.00f};
};

inline void pushHudBorder(std::vector<HudVertex>& dst, const UiRect& r, float t, Vec4 col) {
    pushHudRect(dst, r.x, r.y, r.w, t, col, 0.0f);
    pushHudRect(dst, r.x, r.y + r.h - t, r.w, t, col, 0.0f);
    pushHudRect(dst, r.x, r.y + t, t, std::max(0.0f, r.h - 2.0f * t), col, 0.0f);
    pushHudRect(dst, r.x + r.w - t, r.y + t, t, std::max(0.0f, r.h - 2.0f * t), col, 0.0f);
}

inline void pushHudCircle(std::vector<HudVertex>& dst, float cx, float cy, float rad, Vec4 col) {
    pushHudRect(dst, cx - rad, cy - rad, rad * 2.0f, rad * 2.0f, col, 5.0f);
}

inline void pushHudLine(std::vector<HudVertex>& dst, Vec2 a, Vec2 b, float thickness, Vec4 col) {
    const float dx = b.x - a.x;
    const float dy = b.y - a.y;
    const float len = std::hypot(dx, dy);
    if (len < 1e-4f) return;
    const float nx = (-dy / len) * (thickness * 0.5f);
    const float ny = ( dx / len) * (thickness * 0.5f);
    const HudVertex v0{{a.x + nx, a.y + ny, 0.0f, 0.0f}, col, 0.0f, {}};
    const HudVertex v1{{b.x + nx, b.y + ny, 1.0f, 0.0f}, col, 0.0f, {}};
    const HudVertex v2{{b.x - nx, b.y - ny, 1.0f, 1.0f}, col, 0.0f, {}};
    const HudVertex v3{{a.x - nx, a.y - ny, 0.0f, 1.0f}, col, 0.0f, {}};
    dst.push_back(v0); dst.push_back(v1); dst.push_back(v2);
    dst.push_back(v0); dst.push_back(v2); dst.push_back(v3);
}

inline void pushHudQuad2D(std::vector<HudVertex>& dst, Vec2 p0, Vec2 p1, Vec2 p2, Vec2 p3, Vec4 col) {
    const HudVertex v0{{p0.x, p0.y, 0.0f, 0.0f}, col, 0.0f, {}};
    const HudVertex v1{{p1.x, p1.y, 1.0f, 0.0f}, col, 0.0f, {}};
    const HudVertex v2{{p2.x, p2.y, 1.0f, 1.0f}, col, 0.0f, {}};
    const HudVertex v3{{p3.x, p3.y, 0.0f, 1.0f}, col, 0.0f, {}};
    dst.push_back(v0); dst.push_back(v1); dst.push_back(v2);
    dst.push_back(v0); dst.push_back(v2); dst.push_back(v3);
}

inline float hudTextWidth(const std::string& text, float scale) noexcept {
    return static_cast<float>(text.size()) * 6.0f * scale;
}

class UiContext {
public:
    UiPalette pal{};
    float mx = -1000.0f;
    float my = -1000.0f;
    bool lmb_down = false;
    bool lmb_pressed = false;
    bool lmb_released = false;
    uint32_t active_id = 0u;
    uint32_t hovered_id = 0u;
    bool pointer_over_ui = false;
    std::string tooltip;

    void beginFrame(float mouse_x, float mouse_y, bool down, bool pressed, bool released) noexcept {
        mx = mouse_x;
        my = mouse_y;
        lmb_down = down;
        lmb_pressed = pressed;
        lmb_released = released;
        hovered_id = 0u;
        pointer_over_ui = (active_id != 0u);
        tooltip.clear();
    }

    void endFrame() noexcept {
        if (!lmb_down && !lmb_pressed) {
            active_id = 0u;
        }
    }

    bool wantsMouse() const noexcept {
        return pointer_over_ui || (active_id != 0u);
    }

    void registerPanel(std::vector<HudVertex>& dst, const UiRect& r, Vec4 bg, Vec4 top_accent) {
        if (r.contains(mx, my)) pointer_over_ui = true;
        pushHudRect(dst, r.x, r.y, r.w, r.h, bg, 6.0f);
        pushHudBorder(dst, r, 1.0f, pal.borderMuted);
        if (top_accent.w > 0.01f) {
            pushHudRect(dst, r.x, r.y, r.w, 3.0f, top_accent, 0.0f);
        }
    }

    bool tabButton(std::vector<HudVertex>& dst,
                   uint32_t id,
                   const UiRect& r,
                   const std::string& label,
                   bool active,
                   const char* tip = nullptr) {
        const bool over = r.contains(mx, my);
        if (over) {
            pointer_over_ui = true;
            hovered_id = id;
            if (tip) tooltip = tip;
        }
        bool clicked = false;
        if (over && lmb_pressed) {
            active_id = id;
            clicked = true;
        }

        const Vec4 bg = active ? Vec4{0.98f, 0.96f, 0.92f, 0.98f} :
                        over   ? Vec4{0.24f, 0.27f, 0.33f, 0.95f} :
                                 Vec4{0.15f, 0.17f, 0.21f, 0.92f};
        pushHudRect(dst, r.x, r.y, r.w, r.h, bg, 6.0f);
        if (active) {
            pushHudRect(dst, r.x, r.y, r.w, 3.5f, pal.accentAmber, 0.0f);
            pushHudBorder(dst, r, 1.2f, pal.borderWarm);
        } else {
            pushHudBorder(dst, r, 1.0f, over ? pal.accentGold : Vec4{0.32f, 0.35f, 0.40f, 0.9f});
        }
        const float sc = 1.25f;
        const float tw = hudTextWidth(label, sc);
        const float tx = r.x + std::max(6.0f, 0.5f * (r.w - tw));
        const float ty = r.y + 0.5f * (r.h - 7.0f * sc) + 1.0f;
        pushHudText(dst, tx, ty, sc, active ? pal.inkDark : pal.inkLight, label);
        return clicked;
    }

    bool actionButton(std::vector<HudVertex>& dst,
                      uint32_t id,
                      const UiRect& r,
                      const std::string& label,
                      bool is_active,
                      bool is_suggested,
                      const char* tip = nullptr,
                      Vec4 accent = {0.82f, 0.38f, 0.10f, 1.0f}) {
        const bool over = r.contains(mx, my);
        if (over) {
            pointer_over_ui = true;
            hovered_id = id;
            if (tip) tooltip = tip;
        }
        bool clicked = false;
        if (over && lmb_pressed) {
            active_id = id;
            clicked = true;
        }

        Vec4 bg = pal.btnIdle;
        Vec4 fg = pal.inkDark;
        if (is_active) {
            bg = accent;
            fg = pal.inkLight;
        } else if (over) {
            bg = pal.btnHover;
            fg = pal.inkDark;
        } else if (is_suggested) {
            bg = Vec4{0.97f, 0.93f, 0.82f, 0.98f};
            fg = pal.inkDark;
        }

        pushHudRect(dst, r.x, r.y, r.w, r.h, bg, 6.0f);
        if (is_active) {
            pushHudBorder(dst, r, 1.5f, Vec4{1.0f, 0.88f, 0.55f, 1.0f});
        } else if (is_suggested) {
            pushHudRect(dst, r.x, r.y, 4.0f, r.h, accent, 0.0f);
            pushHudBorder(dst, r, 1.2f, accent);
        } else {
            pushHudBorder(dst, r, 1.0f, over ? accent : pal.borderMuted);
        }

        const float sc = 1.18f;
        const float tx = r.x + 8.0f;
        const float ty = r.y + 0.5f * (r.h - 7.0f * sc);
        pushHudText(dst, tx, ty, sc, fg, label);
        return clicked;
    }

    bool pillButton(std::vector<HudVertex>& dst,
                    uint32_t id,
                    const UiRect& r,
                    const std::string& label,
                    bool is_on,
                    const char* tip = nullptr,
                    Vec4 on_col = {0.14f, 0.46f, 0.78f, 1.0f}) {
        const bool over = r.contains(mx, my);
        if (over) {
            pointer_over_ui = true;
            hovered_id = id;
            if (tip) tooltip = tip;
        }
        bool clicked = false;
        if (over && lmb_pressed) {
            active_id = id;
            clicked = true;
        }

        const Vec4 bg = is_on ? on_col :
                        over  ? pal.btnHover :
                                Vec4{0.86f, 0.84f, 0.80f, 0.94f};
        pushHudRect(dst, r.x, r.y, r.w, r.h, bg, 6.0f);
        pushHudBorder(dst, r, 1.0f, is_on ? Vec4{0.96f, 0.92f, 0.78f, 0.95f} : (over ? on_col : pal.borderMuted));
        const float sc = 1.08f;
        const float tw = hudTextWidth(label, sc);
        const float tx = r.x + std::max(3.0f, 0.5f * (r.w - tw));
        const float ty = r.y + 0.5f * (r.h - 7.0f * sc);
        pushHudText(dst, tx, ty, sc, is_on ? pal.inkLight : pal.inkDark, label);
        return clicked;
    }

    bool sliderFloat(std::vector<HudVertex>& dst,
                     uint32_t id,
                     const UiRect& r,
                     const std::string& label,
                     float& value,
                     float vmin,
                     float vmax,
                     const char* val_fmt,
                     const char* tip = nullptr,
                     bool log_scale = false) {
        const bool over = r.contains(mx, my);
        if (over) {
            pointer_over_ui = true;
            hovered_id = id;
            if (tip) tooltip = tip;
        }
        if (over && lmb_pressed) {
            active_id = id;
        }

        const float pad_x = 8.0f;
        const float track_x0 = r.x + pad_x;
        const float track_x1 = r.x + r.w - pad_x;
        const float track_w = std::max(10.0f, track_x1 - track_x0);
        const float track_y = r.y + r.h - 8.5f;

        bool changed = false;
        if (active_id == id && lmb_down) {
            pointer_over_ui = true;
            if (tip) tooltip = tip;
            const float t = std::clamp((mx - track_x0) / track_w, 0.0f, 1.0f);
            float next_val = value;
            if (log_scale && vmin > 0.0f && vmax > vmin) {
                next_val = vmin * std::pow(vmax / vmin, t);
            } else {
                next_val = vmin + (vmax - vmin) * t;
            }
            if (std::abs(next_val - value) > 1e-5f) {
                value = std::clamp(next_val, vmin, vmax);
                changed = true;
            }
        }

        float norm_t = 0.0f;
        if (log_scale && vmin > 0.0f && vmax > vmin) {
            norm_t = std::clamp(std::log(std::max(value, vmin) / vmin) / std::log(vmax / vmin), 0.0f, 1.0f);
        } else if (vmax > vmin) {
            norm_t = std::clamp((value - vmin) / (vmax - vmin), 0.0f, 1.0f);
        }

        // Subtle card well
        const Vec4 well_bg = (active_id == id || over) ? Vec4{0.97f, 0.95f, 0.90f, 0.96f} : Vec4{0.92f, 0.90f, 0.86f, 0.92f};
        pushHudRect(dst, r.x, r.y, r.w, r.h, well_bg, 6.0f);
        pushHudBorder(dst, r, 1.0f, (active_id == id) ? pal.accentAmber : pal.borderMuted);

        // Label left + formatted value right
        char vbuf[64]{};
        std::snprintf(vbuf, sizeof(vbuf), val_fmt, value);
        pushHudText(dst, r.x + 7.0f, r.y + 4.0f, 1.05f, pal.inkDark, label);
        const std::string vstr(vbuf);
        const float vw = hudTextWidth(vstr, 1.05f);
        pushHudText(dst, r.x + r.w - vw - 7.0f, r.y + 4.0f, 1.05f, pal.accentBlue, vstr);

        // Track & filled bar
        pushHudRect(dst, track_x0, track_y - 2.0f, track_w, 4.0f, {0.72f, 0.70f, 0.66f, 1.0f}, 0.0f);
        pushHudRect(dst, track_x0, track_y - 2.0f, track_w * norm_t, 4.0f, pal.accentAmber, 0.0f);

        // Anti-aliased circular knob (mode 5)
        const float kx = track_x0 + track_w * norm_t;
        const float krad = (active_id == id || over) ? 6.5f : 5.5f;
        pushHudCircle(dst, kx, track_y, krad, (active_id == id) ? pal.accentAmber : pal.accentBlue);
        return changed;
    }

    // Interactive 2D Strickle-Board Bell Mould Designer (Bottom-Left Panel in Bench 2)
    // Displays half cross-section of the bell wall, loam core, wooden strickle sweep board,
    // 4 clickable Commission Presets, and 5 bright draggable circular control handles!
    bool strickleDesigner(std::vector<HudVertex>& dst,
                          const UiRect& r,
                          BellStrickleParams& params,
                          int& preset_idx,
                          const std::vector<engine::fem3d::ProfileStation>& stations,
                          double mass_kg,
                          double f_hum,
                          double f_prime,
                          int& out_preset_clicked) {
        out_preset_clicked = -1;
        registerPanel(dst, r, pal.panelBg, pal.accentGold);

        pushHudText(dst, r.x + 8.0f, r.y + 7.0f, 1.15f, pal.inkDark, "STRICKLE MOULD EDITOR");
        char info[96]{};
        std::snprintf(info, sizeof(info), "%.0fKG | %.0fHZ", mass_kg, f_hum);
        const float iw = hudTextWidth(info, 1.02f);
        pushHudText(dst, r.x + r.w - iw - 8.0f, r.y + 8.0f, 1.02f, pal.accentAmber, info);

        // 4 Clickable Commission Presets row
        static constexpr const char* kPresetNames[4] = {"GLORIOSA", "THEOPHIL", "LIBERTY", "CUSTOM"};
        const float py = r.y + 22.0f;
        const float pw = (r.w - 16.0f - 9.0f) * 0.25f;
        for (int i = 0; i < 4; ++i) {
            const UiRect pr{r.x + 8.0f + static_cast<float>(i) * (pw + 3.0f), py, pw, 18.0f};
            if (pillButton(dst, 9100u + static_cast<uint32_t>(i), pr, kPresetNames[i],
                           preset_idx == i, "SELECT BELL PROFILE PRESET", pal.accentGold)) {
                out_preset_clicked = i;
            }
        }

        // 2D Cross-Section Drafting Canvas
        const UiRect plot{r.x + 10.0f, r.y + 45.0f, r.w - 20.0f, r.h - 72.0f};
        pushHudRect(dst, plot.x, plot.y, plot.w, plot.h, {0.97f, 0.96f, 0.93f, 0.98f}, 0.0f);
        pushHudBorder(dst, plot, 1.0f, pal.borderMuted);

        // Coordinate mapping: R in [0 .. 480 mm] -> plot.x + 22 .. plot.x + plot.w - 18
        //                     Z in [0 .. 760 mm] -> plot.y + plot.h - 10 .. plot.y + 10
        const float x_axis = plot.x + 22.0f;
        const float x_span = plot.w - 40.0f;
        const float y_base = plot.y + plot.h - 10.0f;
        const float y_span = plot.h - 20.0f;
        const float r_max_mm = 470.0f;
        const float z_max_mm = 760.0f;

        auto toScreen = [&](float r_mm, float z_mm) -> Vec2 {
            return {
                x_axis + (r_mm / r_max_mm) * x_span,
                y_base - (z_mm / z_max_mm) * y_span
            };
        };

        // Subtle mm drafting grid + center vertical spindle axis (R = 0)
        for (int gm = 100; gm <= 400; gm += 100) {
            const Vec2 a = toScreen(static_cast<float>(gm), 0.0f);
            const Vec2 b = toScreen(static_cast<float>(gm), z_max_mm);
            pushHudLine(dst, a, b, 1.0f, {0.84f, 0.82f, 0.78f, 0.75f});
        }
        for (int gz = 100; gz <= 700; gz += 150) {
            const Vec2 a = toScreen(0.0f, static_cast<float>(gz));
            const Vec2 b = toScreen(r_max_mm, static_cast<float>(gz));
            pushHudLine(dst, a, b, 1.0f, {0.84f, 0.82f, 0.78f, 0.75f});
        }
        pushHudLine(dst, toScreen(0.0f, 0.0f), toScreen(0.0f, z_max_mm), 2.0f, {0.35f, 0.37f, 0.42f, 0.90f});

        // Draw Loam Core fill (left of r_in), Bronze Bell wall cross-section, and Wooden Strickle board silhouette!
        if (stations.size() >= 2u) {
            const Vec4 loamFill{0.62f, 0.48f, 0.34f, 0.35f};
            const Vec4 bronzeFill{0.86f, 0.64f, 0.24f, 0.88f};
            const Vec4 bronzeEdge{0.44f, 0.26f, 0.06f, 1.00f};
            const Vec4 strickleWood{0.46f, 0.31f, 0.18f, 0.40f};

            for (size_t i = 0; i + 1 < stations.size(); ++i) {
                const float ri0 = static_cast<float>(stations[i].r_in * 1000.0);
                const float zi0 = static_cast<float>(stations[i].z_in * 1000.0);
                const float ro0 = static_cast<float>(stations[i].r_out * 1000.0);
                const float zo0 = static_cast<float>(stations[i].z_out * 1000.0);
                const float ri1 = static_cast<float>(stations[i + 1].r_in * 1000.0);
                const float zi1 = static_cast<float>(stations[i + 1].z_in * 1000.0);
                const float ro1 = static_cast<float>(stations[i + 1].r_out * 1000.0);
                const float zo1 = static_cast<float>(stations[i + 1].z_out * 1000.0);

                // Inner loam core silhouette
                pushHudQuad2D(dst, toScreen(0.0f, zi0), toScreen(ri0, zi0), toScreen(ri1, zi1), toScreen(0.0f, zi1), loamFill);
                // Bronze bell wall thickness!
                pushHudQuad2D(dst, toScreen(ri0, zi0), toScreen(ro0, zo0), toScreen(ro1, zo1), toScreen(ri1, zi1), bronzeFill);
                // Wooden strickle board sweep backing outside r_out
                pushHudQuad2D(dst, toScreen(ro0, zo0), toScreen(r_max_mm * 0.96f, zo0),
                              toScreen(r_max_mm * 0.96f, zo1), toScreen(ro1, zo1), strickleWood);
                // Crisp outer & inner bronze outlines
                pushHudLine(dst, toScreen(ri0, zi0), toScreen(ri1, zi1), 2.0f, bronzeEdge);
                pushHudLine(dst, toScreen(ro0, zo0), toScreen(ro1, zo1), 2.2f, bronzeEdge);
            }
            // Bottom lip & top crown wall closures
            pushHudLine(dst,
                        toScreen(static_cast<float>(stations.front().r_in * 1000.0), static_cast<float>(stations.front().z_in * 1000.0)),
                        toScreen(static_cast<float>(stations.front().r_out * 1000.0), static_cast<float>(stations.front().z_out * 1000.0)),
                        2.2f, bronzeEdge);
            pushHudLine(dst,
                        toScreen(static_cast<float>(stations.back().r_in * 1000.0), static_cast<float>(stations.back().z_in * 1000.0)),
                        toScreen(static_cast<float>(stations.back().r_out * 1000.0), static_cast<float>(stations.back().z_out * 1000.0)),
                        2.2f, bronzeEdge);
        }

        // 5 Bright Draggable Circular Control Handles
        struct HandleDef {
            uint32_t id;
            const char* name;
            Vec2 pos;
            Vec4 col;
            bool vertical;
        };
        const float h_scale = params.bell_height_mm / 566.0f;
        const float bow_r_in_mm = std::max(40.0f, params.mouth_radius_mm * 0.84f - params.soundbow_thick_mm);
        const HandleDef handles[5] = {
            {9200u, "MOUTH",  toScreen(params.mouth_radius_mm, 14.0f * h_scale),        {0.96f, 0.36f, 0.14f, 1.0f}, false},
            {9201u, "BOW T",  toScreen(bow_r_in_mm, 68.0f * h_scale),                   {0.14f, 0.62f, 0.94f, 1.0f}, false},
            {9202u, "WAIST",  toScreen(params.waist_radius_mm, 276.0f * h_scale),       {0.18f, 0.72f, 0.38f, 1.0f}, false},
            {9203u, "SHLDR",  toScreen(params.shoulder_radius_mm, 444.0f * h_scale),    {0.76f, 0.32f, 0.88f, 1.0f}, false},
            {9204u, "HEIGHT", toScreen(65.0f, params.bell_height_mm),                   {0.92f, 0.68f, 0.12f, 1.0f}, true },
        };

        bool modified = false;
        for (int hi = 0; hi < 5; ++hi) {
            const auto& hd = handles[hi];
            const float dist = std::hypot(mx - hd.pos.x, my - hd.pos.y);
            const bool over = (dist <= 11.0f);
            if (over) {
                pointer_over_ui = true;
                hovered_id = hd.id;
                tooltip = std::string("DRAG ") + hd.name + " HANDLE TO RESHAPE 3D BELL MOULD";
            }
            if (over && lmb_pressed) {
                active_id = hd.id;
            }
            if (active_id == hd.id && lmb_down) {
                pointer_over_ui = true;
                tooltip = std::string("RESHAPING ") + hd.name + " (LIVE 3D MOULD + MODAL RECOMPUTE)";
                const float drag_r_mm = ((mx - x_axis) / std::max(x_span, 1.0f)) * r_max_mm;
                const float drag_z_mm = ((y_base - my) / std::max(y_span, 1.0f)) * z_max_mm;
                float prev = 0.0f, next = 0.0f;
                if (hi == 0) {
                    prev = params.mouth_radius_mm;
                    params.mouth_radius_mm = std::clamp(drag_r_mm, 260.0f, 440.0f);
                    next = params.mouth_radius_mm;
                } else if (hi == 1) {
                    prev = params.soundbow_thick_mm;
                    const float bow_outer_est = params.mouth_radius_mm * 0.84f;
                    params.soundbow_thick_mm = std::clamp(bow_outer_est - drag_r_mm, 24.0f, 78.0f);
                    next = params.soundbow_thick_mm;
                } else if (hi == 2) {
                    prev = params.waist_radius_mm;
                    params.waist_radius_mm = std::clamp(drag_r_mm, 145.0f, 285.0f);
                    next = params.waist_radius_mm;
                } else if (hi == 3) {
                    prev = params.shoulder_radius_mm;
                    params.shoulder_radius_mm = std::clamp(drag_r_mm, 130.0f, 265.0f);
                    next = params.shoulder_radius_mm;
                } else {
                    prev = params.bell_height_mm;
                    params.bell_height_mm = std::clamp(drag_z_mm, 420.0f, 720.0f);
                    next = params.bell_height_mm;
                }
                if (std::abs(next - prev) > 0.25f) {
                    preset_idx = 3; // Custom
                    modified = true;
                }
            }

            const float rad = (active_id == hd.id) ? 8.0f : (over ? 7.2f : 6.0f);
            pushHudCircle(dst, hd.pos.x, hd.pos.y, rad, hd.col);
            const float lx = (hi == 1) ? (hd.pos.x - 38.0f) : (hd.pos.x + 9.0f);
            const float ly = hd.pos.y - 4.0f;
            pushHudText(dst, std::clamp(lx, plot.x + 3.0f, plot.x + plot.w - 42.0f),
                        std::clamp(ly, plot.y + 3.0f, plot.y + plot.h - 11.0f),
                        0.95f, pal.inkDark, hd.name);
        }

        // Bottom live dimension readout
        char dim[128]{};
        std::snprintf(dim, sizeof(dim), "M:%.0f T:%.0f W:%.0f S:%.0f H:%.0fMM | PRM %.0fHZ",
                      params.mouth_radius_mm, params.soundbow_thick_mm,
                      params.waist_radius_mm, params.shoulder_radius_mm,
                      params.bell_height_mm, f_prime);
        pushHudText(dst, r.x + 8.0f, r.y + r.h - 16.0f, 0.96f, pal.inkMuted, dim);
        return modified;
    }
};
