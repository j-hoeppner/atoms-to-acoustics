// Shared Uniform Block & Optical/Thermal Helpers for "The Living Blade" (Vulkan 1.3 / GLSL 450).
#ifndef BENCH_COMMON_GLSL
#define BENCH_COMMON_GLSL

layout(std140, set = 0, binding = 0) uniform SceneUbo {
    mat4 viewProj;          // 0..63
    mat4 invViewProj;       // 64..127
    vec4 camPosTime;        // xyz = camera world pos [m], w = elapsed wall time [s]
    vec4 sunDirIntensity;   // xyz = normalized sun key dir, w = intensity
    vec4 glowPosPower;      // xyz = glowing blade/hearth light world pos, w = glow power
    vec4 clipPlane;         // xyz = cutaway normal, w = plane offset (dot(p,n) > w clipped)
    vec4 tankBoundsMin;     // xyz = quench tank min corner, w = clipActive (0/1)
    vec4 tankBoundsMax;     // xyz = quench tank max corner, w = mediumMode (0=Water, 1=Oil)
    vec4 viewportParams;    // x = width, y = height, z = loupeMode (0=off,1=met,2=atom,3=dual), w = maxBladeTempK
    vec4 loupeCenterRad;    // x = cx1_norm, y = cy_norm, z = radius_px, w = cx2_norm
    vec4 cursorMicro0;      // x = x_alloy, y = f_aust, z = f_mart, w = f_pearl
    vec4 cursorMicro1;      // x = ln_d_um, y = ln_rho_disl, z = T_K, w = oxide_nm
    vec4 cursorStrain0;     // xyz = H col 0, w = damage [0..1]
    vec4 cursorStrain1;     // xyz = H col 1, w = stress_MPa
    vec4 cursorStrain2;     // xyz = H col 2, w = c_over_a_bct
    vec4 hudTelemetry0;     // x = sori_mm, y = fund_hz, z = q_inv_e4, w = sim_speed_mult
    vec4 hudTelemetry1;     // x = active_tool, y = crack_count, z = avg_mart, w = slice_t
    vec4 cctMeta;           // x = numPoints, y = A1_K, z = Ms_K, w = T_nose_K
    vec4 cctPoints[32];     // xy = (log10(t_s), T_K), zw = (f_mart, f_pearl)
    vec4 fiberForge;        // xyz = forging fiber unit axis (from 4-byte fiber_tex), w = strength [0..1]
    vec4 bellMeta;          // x = benchMode (0=Fe-C Blade, 1=Cu-Sn Bell, 2=Crucible), y = tin_wt_pct or crucibleAlloyId (0=Fe-C,1=Cu-Sn,2=Fe-Ti), z = porosity or x_Ti_at_pct, w = crack_split_ct or f_laves
    vec4 bellPartials0;     // x = f_hum (or mode0 Hz), y = f_prime (mode1 Hz), z = f_tierce (mode2 Hz), w = f_quint (mode3 Hz)
    vec4 bellPartials1;     // x = f_nominal (or mode4 Hz), y = hum_split_ct (or mode5 Hz), z = f_delta_probe (or isCracked), w = T_liquidus_K
} U;

// Physically-based Planck blackbody radiation in linear sRGB (visibly glows above ~750 K)
vec3 planckBlackbody(float T_K) {
    if (T_K < 720.0) return vec3(0.0);
    // Evaluate spectral radiance B(lambda, T) at RGB primaries: 650 nm, 540 nm, 460 nm
    const vec3 lam_m = vec3(650e-9, 540e-9, 460e-9);
    const float h_c_k = 0.0143877688; // h*c / k_B [m*K]
    vec3 x = h_c_k / (lam_m * max(T_K, 720.0));
    vec3 rad = 1.0 / (pow(lam_m * 1e6, vec3(5.0)) * max(exp(min(x, vec3(60.0))) - 1.0, vec3(1e-6)));
    // Normalize so 1123 K (austenitizing orange-red) gives rich bright emissive (~2.6)
    vec3 refX = h_c_k / (lam_m * 1150.0);
    float refR = 1.0 / (pow(lam_m.r * 1e6, 5.0) * (exp(refX.r) - 1.0));
    float fade = smoothstep(720.0, 860.0, T_K);
    vec3 col = (rad / max(refR, 1e-12)) * 2.4 * fade;
    return clamp(col, vec3(0.0), vec3(14.0));
}

// Physical thin-film interference for iron oxide (Fe3O4, n ~ 2.42) on steel substrate.
// Produces authentic temper colors: bare silver (<12nm) -> pale straw (22nm) -> bronze (33nm)
// -> violet/purple (45nm) -> cornflower blue (58nm) -> light blue-grey (75nm).
vec3 thinFilmOxideTint(float oxide_nm, float ndotv) {
    float d = clamp(oxide_nm, 0.0, 120.0);
    if (d < 4.0) return vec3(1.0);
    const float n_ox = 2.42;
    float sin2t = (1.0 - clamp(ndotv * ndotv, 0.0, 1.0)) / (n_ox * n_ox);
    float cos_t = sqrt(max(1.0 - sin2t, 0.1));
    // Two-beam optical path difference + half-wave phase shift at air-oxide interface
    const vec3 lambda_nm = vec3(635.0, 532.0, 465.0);
    vec3 phase = (4.0 * 3.14159265 * n_ox * d * cos_t) / lambda_nm + 3.14159265;
    vec3 interf = 0.5 + 0.5 * cos(phase);
    // Steel reflection modulation: keeps metallic reflectance realistic while clearly showing temper hues
    float strength = smoothstep(4.0, 16.0, d) * (1.0 - 0.35 * smoothstep(75.0, 115.0, d));
    vec3 filmCol = mix(vec3(0.20, 0.21, 0.24), vec3(1.08, 1.04, 1.02), interf);
    return mix(vec3(1.0), filmCol, strength * 0.88);
}

// ACES filmic tone mapping (clean daylight contrast + bright blackbody highlights)
vec3 acesToneMap(vec3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

vec3 linearToSrgb(vec3 c) {
    vec3 lo = 12.92 * c;
    vec3 hi = 1.055 * pow(max(c, vec3(0.0)), vec3(1.0 / 2.4)) - 0.055;
    return mix(lo, hi, step(vec3(0.0031308), c));
}

float hash31(vec3 p) {
    p = fract(p * 0.1031);
    p += dot(p, p.yzx + 33.33);
    return fract((p.x + p.y) * p.z);
}

vec3 hash33(vec3 p) {
    p = fract(p * vec3(0.1031, 0.1030, 0.0973));
    p += dot(p, p.yxz + 33.33);
    return fract((p.xxy + p.yxx) * p.zyx);
}

#endif
