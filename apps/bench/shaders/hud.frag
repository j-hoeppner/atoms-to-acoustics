#version 450
#include "bench_common.glsl"

layout(set = 0, binding = 1) uniform sampler2D fontAtlas;

layout(location = 0) in vec2 vUv;
layout(location = 1) in vec4 vColor;
layout(location = 2) in float vMode;

layout(location = 0) out vec4 outColor;

// Distance from point p to line segment a-b
float distSeg(vec2 p, vec2 a, vec2 b) {
    vec2 pa = p - a, ba = b - a;
    float h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-8), 0.0, 1.0);
    return length(pa - ba * h);
}

// Render live Fe-C CCT (Continuous Cooling Transformation) Mini-Diagram in local uv [0..1]^2
// X-axis: log10(t_s) in [-1.5, 2.5] (0.03s .. 316s)
// Y-axis: T_K in [290, 1250] (bottom = 290 K, top = 1250 K; note vUv.y=0 is top in screen coords)
vec4 renderCctDiagram(vec2 uv) {
    // Convert top-down screen UV to plot coordinates: x in [0,1], yUp in [0,1] (0=290K, 1=1250K)
    float x = uv.x;
    float yUp = 1.0 - uv.y;

    float logT = mix(-1.5, 2.5, x);
    float T_K  = mix(290.0, 1250.0, yUp);

    float A1_K    = U.cctMeta.y;
    float Ms_K    = U.cctMeta.z;
    float Tnose_K = U.cctMeta.w;

    // Clean warm-ivory daylight scientific chart background
    vec3 col = vec3(0.95, 0.94, 0.91);

    // Subtle decade grid lines (log10(t) = -1, 0, 1, 2) and T grid (400, 600, 800, 1000, 1200 K)
    float gx = abs(fract(logT + 0.5) - 0.5);
    float gy = abs(fract(T_K / 200.0 + 0.5) - 0.5);
    if (gx < 0.018 || gy < 0.015) {
        col = mix(col, vec3(0.78, 0.77, 0.74), 0.55);
    }

    // Pearlite C-curve nose region (from cards/fe_c: T_nose = 823 K, tau_nose = 0.85 s)
    float dT_p = (T_K - Tnose_K) / 145.0;
    float logStartP = log(0.85) / log(10.0) + 0.85 * dT_p * dT_p;
    float logEndP   = logStartP + 0.72 + 0.25 * dT_p * dT_p;
    if (T_K < A1_K && T_K > Ms_K + 40.0) {
        if (logT > logStartP && logT < logEndP) {
            col = mix(col, vec3(0.88, 0.66, 0.34), 0.32);
        }
        float cStart = 1.0 - smoothstep(0.0, 0.045, abs(logT - logStartP));
        float cEnd   = 1.0 - smoothstep(0.0, 0.045, abs(logT - logEndP));
        col = mix(col, vec3(0.68, 0.42, 0.12), max(cStart, cEnd) * 0.85);
    }

    // Bainite nose region (T_nose = 680 K, tau_nose = 4.5 s)
    float dT_b = (T_K - 680.0) / 105.0;
    float logStartB = log(4.5) / log(10.0) + 0.95 * dT_b * dT_b;
    if (T_K < 780.0 && T_K > Ms_K) {
        float cB = 1.0 - smoothstep(0.0, 0.045, abs(logT - logStartB));
        col = mix(col, vec3(0.24, 0.56, 0.42), cB * 0.75);
    }

    // Martensite band below Ms
    if (T_K <= Ms_K) {
        col = mix(col, vec3(0.32, 0.66, 0.92), 0.24);
    }

    // Horizontal A1 (eutectoid) and Ms (martensite start) reference lines
    float lineA1 = 1.0 - smoothstep(0.0, 7.5, abs(T_K - A1_K));
    float lineMs = 1.0 - smoothstep(0.0, 7.5, abs(T_K - Ms_K));
    col = mix(col, vec3(0.82, 0.26, 0.18), lineA1 * 0.85);
    col = mix(col, vec3(0.14, 0.46, 0.82), lineMs * 0.90);

    // Plot the live cursor particle's cooling trajectory polyline (log10 t, T_K)
    int nPts = clamp(int(U.cctMeta.x + 0.5), 0, 32);
    vec2 pPlot = vec2(x, yUp);
    float minD = 1e9;
    vec2 lastPt = vec2(0.0);
    for (int i = 0; i < nPts; ++i) {
        vec2 pt = vec2(
            clamp((U.cctPoints[i].x - (-1.5)) / 4.0, 0.0, 1.0),
            clamp((U.cctPoints[i].y - 290.0) / 960.0, 0.0, 1.0)
        );
        if (i > 0) {
            minD = min(minD, distSeg(pPlot, lastPt, pt));
        }
        lastPt = pt;
    }

    if (nPts >= 2) {
        float traceLine = 1.0 - smoothstep(0.008, 0.018, minD);
        col = mix(col, vec3(0.10, 0.12, 0.16), traceLine);
    }
    if (nPts >= 1) {
        float dotDist = length(pPlot - lastPt);
        float dotHalo = 1.0 - smoothstep(0.018, 0.036, dotDist);
        float dotCore = 1.0 - smoothstep(0.010, 0.018, dotDist);
        col = mix(col, vec3(0.95, 0.30, 0.12), dotHalo * 0.85);
        col = mix(col, vec3(1.0, 0.96, 0.82), dotCore);
    }

    // Crisp outer border
    float b = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
    if (b < 0.012) col = vec3(0.26, 0.24, 0.22);

    return vec4(col, vColor.a);
}

// Render live Cu-Sn Bronze Phase Diagram (top) + Perrin 5-Partial Acoustic Spectrum (bottom)
vec4 renderBellDiagram(vec2 uv) {
    vec3 col = vec3(0.95, 0.94, 0.91);
    float x = uv.x;
    float yUp = 1.0 - uv.y;

    if (yUp >= 0.44) {
        // Top panel: Cu-Sn Phase Diagram (x = 0..30 wt% Sn, y = 300..1450 K)
        float py = (yUp - 0.44) / 0.56;
        float snPct = x * 30.0;
        float T_K = mix(300.0, 1450.0, py);

        // Liquidus curve: pure Cu 1358 K down to ~1070 K at 25% Sn
        float T_liq = 1358.0 - 9.2 * snPct - 0.08 * snPct * snPct;
        // Solidus / peritectic plateau at 1071 K above 13.5% Sn
        float T_sol = (snPct < 13.5) ? (1358.0 - 21.2 * snPct) : 1071.0;

        if (T_K > T_liq) {
            col = vec3(0.96, 0.84, 0.72); // Liquid Cu-Sn
        } else if (T_K > T_sol) {
            col = vec3(0.94, 0.89, 0.78); // Mushy L + alpha
        } else if (snPct < 13.5) {
            col = vec3(0.92, 0.78, 0.64); // Ductile FCC alpha-CuSn
        } else {
            col = vec3(0.82, 0.88, 0.93); // Bell bronze alpha + delta (Cu41Sn11)
        }

        // Sweet-spot 19..21% bell bronze band
        if (snPct >= 19.0 && snPct <= 21.5 && T_K <= T_sol) {
            col = mix(col, vec3(0.96, 0.84, 0.44), 0.35);
        }

        float lLiq = 1.0 - smoothstep(0.0, 14.0, abs(T_K - T_liq));
        float lSol = 1.0 - smoothstep(0.0, 14.0, abs(T_K - T_sol));
        float lAlpha = 1.0 - smoothstep(0.0, 0.45, abs(snPct - 13.5));
        col = mix(col, vec3(0.80, 0.25, 0.10), lLiq * 0.85);
        col = mix(col, vec3(0.32, 0.26, 0.20), lSol * 0.80);
        if (T_K < T_sol) col = mix(col, vec3(0.18, 0.46, 0.76), lAlpha * 0.75);

        // Live alloy marker (tin_wt_pct, T_probe_K)
        vec2 cur = vec2(clamp(U.bellMeta.y / 30.0, 0.0, 1.0), clamp((U.cursorMicro1.z - 300.0) / 1150.0, 0.0, 1.0));
        float dDot = length(vec2(x, py) - cur);
        col = mix(col, vec3(0.90, 0.20, 0.10), (1.0 - smoothstep(0.025, 0.048, dDot)) * 0.95);
        col = mix(col, vec3(1.0, 0.97, 0.85), 1.0 - smoothstep(0.012, 0.024, dDot));
    } else {
        // Bottom panel: Live Perrin 5-Partial Acoustic Spectrum (0..1500 Hz)
        float py = yUp / 0.44;
        col = vec3(0.12, 0.14, 0.18);
        float fMax = max(U.bellPartials1.x * 1.25, 1400.0);
        float freq = x * fMax;
        float splitCt = U.bellPartials1.y; // > 1.0 when cracked!
        float freqs[5] = float[5](
            U.bellPartials0.x, U.bellPartials0.y, U.bellPartials0.z, U.bellPartials0.w, U.bellPartials1.x
        );
        float heights[5] = float[5](0.88, 0.78, 0.72, 0.60, 0.94);
        for (int i = 0; i < 5; ++i) {
            float f0 = freqs[i];
            if (f0 < 10.0) continue;
            float df = (splitCt > 1.5) ? (f0 * (pow(2.0, splitCt / 1200.0) - 1.0) * 0.5) : 0.0;
            float p1 = exp(-pow((freq - (f0 - df)) / (fMax * 0.011), 2.0));
            float p2 = (df > 0.5) ? exp(-pow((freq - (f0 + df)) / (fMax * 0.011), 2.0)) : 0.0;
            float bar1 = step(py, p1 * heights[i]);
            float bar2 = step(py, p2 * heights[i] * 0.92);
            vec3 c1 = (df > 0.5) ? vec3(0.98, 0.34, 0.22) : vec3(0.96, 0.78, 0.32);
            vec3 c2 = vec3(0.32, 0.78, 0.98);
            col = mix(col, c1, bar1 * 0.92);
            col = mix(col, c2, bar2 * 0.85);
        }
    }

    // Divider line + crisp outer border
    if (abs(yUp - 0.44) < 0.012) col = vec3(0.28, 0.26, 0.24);
    float b = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
    if (b < 0.012) col = vec3(0.26, 0.24, 0.22);
    return vec4(col, vColor.a);
}

// Render Bench 3: .tdb-free Fe-Ti (or active alloy) Phase Diagram (top) + Live 3D Voxel-to-QM6 Modal Spectrum (bottom)
vec4 renderCrucibleDiagram(vec2 uv) {
    vec3 col = vec3(0.95, 0.94, 0.91);
    float x = uv.x;
    float yUp = 1.0 - uv.y;
    int alloyId = int(U.bellMeta.y + 0.5);

    if (yUp >= 0.44) {
        float py = (yUp - 0.44) / 0.56;
        if (alloyId == 2) {
            // .tdb-free Fe-Ti Binary Intermetallic Diagram (x = 0..55 at% Ti, y = 300..2050 K)
            // Anchors from cards/fe_ti/card.json:
            //   Fe melt 1811 K -> Eutectic 15 at% Ti (1562 K) -> Congruent C14 Fe2Ti Laves 33.3 at% (1703 K)
            //   -> Peritectic B2 CsCl FeTi 50 at% (1590 K)
            float xTi = x * 55.0;
            float T_K = mix(300.0, 2050.0, py);
            float T_liq = 1811.0;
            if (xTi < 15.0) {
                float u = xTi / 15.0;
                T_liq = mix(1811.0, 1562.15, u * u);
            } else if (xTi < 33.33) {
                float u = (xTi - 15.0) / 18.33;
                T_liq = 1562.15 + (1703.15 - 1562.15) * sin(u * 1.5707963);
            } else {
                float u = (xTi - 33.33) / 21.67;
                T_liq = 1703.15 - (1703.15 - 1585.0) * (u * u);
            }
            float T_sol = (xTi < 33.33) ? 1562.15 : 1590.15;

            if (T_K > T_liq) {
                col = vec3(0.96, 0.84, 0.74); // Molten Fe-Ti
            } else if (T_K > T_sol) {
                col = vec3(0.93, 0.90, 0.80); // L + solid mushy zone
            } else if (xTi < 28.0) {
                col = vec3(0.84, 0.87, 0.92); // alpha-Fe + C14 Laves
            } else if (xTi < 38.0) {
                col = vec3(0.86, 0.80, 0.95); // Congruent C14 Fe2Ti Laves field
            } else {
                col = vec3(0.76, 0.88, 0.96); // Ordered B2 CsCl FeTi field
            }

            // Stoichiometric compound lines (33.3 at% C14 Laves & 50 at% B2 FeTi)
            if (T_K < T_liq) {
                float lLav = 1.0 - smoothstep(0.0, 0.75, abs(xTi - 33.33));
                float lB2  = 1.0 - smoothstep(0.0, 0.75, abs(xTi - 50.0));
                col = mix(col, vec3(0.46, 0.24, 0.72), lLav * 0.72);
                col = mix(col, vec3(0.12, 0.44, 0.78), lB2  * 0.75);
            }
            float lLiq = 1.0 - smoothstep(0.0, 22.0, abs(T_K - T_liq));
            float lSol = 1.0 - smoothstep(0.0, 20.0, abs(T_K - T_sol));
            col = mix(col, vec3(0.82, 0.24, 0.10), lLiq * 0.88);
            col = mix(col, vec3(0.28, 0.24, 0.22), lSol * 0.75);

            // Live probe marker (x_Ti at%, T_K)
            vec2 cur = vec2(clamp(U.bellMeta.z / 55.0, 0.0, 1.0), clamp((U.cursorMicro1.z - 300.0) / 1750.0, 0.0, 1.0));
            float dDot = length(vec2(x, py) - cur);
            col = mix(col, vec3(0.92, 0.20, 0.10), (1.0 - smoothstep(0.025, 0.050, dDot)) * 0.95);
            col = mix(col, vec3(1.0, 0.98, 0.86), 1.0 - smoothstep(0.012, 0.024, dDot));
        } else {
            // Fe-C or Cu-Sn compact phase strip
            float T_K = mix(300.0, 1900.0, py);
            float T_liq = (alloyId == 1) ? 1163.0 : 1765.0;
            float T_sol = (alloyId == 1) ? 1071.0 : 1000.15;
            col = (T_K > T_liq) ? vec3(0.96, 0.84, 0.72) :
                  (T_K > T_sol) ? vec3(0.92, 0.88, 0.76) :
                  ((alloyId == 1) ? vec3(0.86, 0.88, 0.93) : vec3(0.80, 0.88, 0.94));
            float lLiq = 1.0 - smoothstep(0.0, 22.0, abs(T_K - T_liq));
            float lSol = 1.0 - smoothstep(0.0, 22.0, abs(T_K - T_sol));
            col = mix(col, vec3(0.82, 0.24, 0.10), lLiq * 0.85);
            col = mix(col, vec3(0.18, 0.45, 0.78), lSol * 0.75);
            vec2 cur = vec2(0.55, clamp((U.cursorMicro1.z - 300.0) / 1600.0, 0.0, 1.0));
            float dDot = length(vec2(x, py) - cur);
            col = mix(col, vec3(0.92, 0.20, 0.10), (1.0 - smoothstep(0.025, 0.050, dDot)) * 0.95);
            col = mix(col, vec3(1.0, 0.98, 0.86), 1.0 - smoothstep(0.012, 0.024, dDot));
        }
    } else {
        // Bottom panel: Live Voxel-to-QM6 Extracted 3D Modal Spectrum (6 lowest real elastic eigenmodes!)
        float py = yUp / 0.44;
        col = vec3(0.10, 0.13, 0.18);
        float freqs[6] = float[6](
            U.bellPartials0.x, U.bellPartials0.y, U.bellPartials0.z,
            U.bellPartials0.w, U.bellPartials1.x, U.bellPartials1.y
        );
        float fMax = max(max(freqs[5], freqs[0] * 3.0), 4000.0) * 1.12;
        float freq = x * fMax;
        bool cracked = (U.bellPartials1.z > 0.5);
        float heights[6] = float[6](0.94, 0.82, 0.74, 0.66, 0.58, 0.50);
        for (int i = 0; i < 6; ++i) {
            float f0 = freqs[i];
            if (f0 < 10.0) continue;
            float peak = exp(-pow((freq - f0) / (fMax * 0.013), 2.0));
            float bar = step(py, peak * heights[i]);
            vec3 cBar = cracked ? vec3(0.98, 0.36, 0.24) :
                        ((alloyId == 2) ? vec3(0.46, 0.84, 0.98) : vec3(0.96, 0.78, 0.34));
            col = mix(col, cBar, bar * 0.92);
        }
    }

    if (abs(yUp - 0.44) < 0.012) col = vec3(0.28, 0.26, 0.24);
    float b = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
    if (b < 0.012) col = vec3(0.26, 0.24, 0.22);
    return vec4(col, vColor.a);
}

void main() {
    int mode = int(vMode + 0.5);
    if (mode == 6) {
        // Subtle vertical gradient + crisp 1px inner sheen for modern workshop buttons & tabs
        float shade = mix(1.06, 0.90, clamp(vUv.y, 0.0, 1.0));
        float topGloss = (1.0 - smoothstep(0.0, 0.14, vUv.y)) * 0.07;
        outColor = vec4(clamp(vColor.rgb * shade + vec3(topGloss), 0.0, 1.0), vColor.a);
    } else if (mode == 5) {
        // Crisp anti-aliased circular handle / slider knob with dark rim & bright core
        vec2 d = vUv * 2.0 - 1.0;
        float r = length(d);
        if (r > 1.0) discard;
        float aa = 1.0 - smoothstep(0.84, 1.0, r);
        float ring = smoothstep(0.62, 0.78, r);
        vec3 col = mix(vColor.rgb * 1.12, vColor.rgb * 0.32, ring);
        float hi = 1.0 - smoothstep(0.0, 0.45, length(d + vec2(0.24, 0.24)));
        col += vec3(0.22) * hi * (1.0 - ring);
        outColor = vec4(clamp(col, 0.0, 1.0), vColor.a * aa);
    } else if (mode == 4) {
        outColor = renderCrucibleDiagram(vUv);
    } else if (mode == 3) {
        outColor = renderBellDiagram(vUv);
    } else if (mode == 2) {
        outColor = renderCctDiagram(vUv);
    } else if (mode == 1) {
        float cov = texture(fontAtlas, vUv).r;
        if (cov < 0.1) discard;
        outColor = vec4(vColor.rgb, vColor.a * cov);
    } else {
        outColor = vColor;
    }
}
