#version 450
#include "bench_common.glsl"

layout(location = 0) in vec3 vWorldPos;
layout(location = 1) in vec3 vNormal;
layout(location = 2) in vec3 vX0;
layout(location = 3) in vec4 vPhys0; // x=T_K, y=f_mart, z=f_pearl, w=f_aust
layout(location = 4) in vec4 vPhys1; // x=oxide_nm, y=clay_mask, z=damage, w=depthFromSurface
layout(location = 5) in vec4 vExtra; // x=rimDist, y=stress_MPa, z=ln_d_um, w=0

layout(location = 0) out vec4 outColor;

void main() {
    vec3 N = normalize(vNormal);
    if (!gl_FrontFacing) N = -N;
    vec3 V = normalize(U.camPosTime.xyz - vWorldPos);
    vec3 L = normalize(U.sunDirIntensity.xyz);

    float T_K     = vPhys0.x;
    float f_p1    = clamp(vPhys0.y, 0.0, 1.0); // Fe-C: f_mart | Cu-Sn: f_delta
    float f_p2    = clamp(vPhys0.z, 0.0, 1.0); // Fe-C: f_pearl | Cu-Sn: f_alpha
    float f_p3    = clamp(vPhys0.w, 0.0, 1.0); // Fe-C: f_aust | Cu-Sn: f_liq
    float aux0    = vPhys1.x;                  // Fe-C: oxide_nm | Cu-Sn: porosity
    float aux1    = vPhys1.y;                  // Fe-C: clay | Cu-Sn: 0=bronze wall, 1=loam cope/core, 2=vent bore
    float damage  = clamp(vPhys1.z, 0.0, 1.0);
    float stress  = vExtra.y;

    bool isBell = (U.bellMeta.x > 0.5);
    vec3 phaseCol = vec3(0.7);
    float specPow = 36.0;
    float specScale = 0.45;
    vec3 rimCol = vec3(0.95, 0.85, 0.55);

    if (!isBell) {
        // === BENCH 1: Fe-C Blade Cross-Section ===
        float f_mart  = f_p1;
        float f_pearl = f_p2;
        float f_aust  = f_p3;
        vec3 colMart  = vec3(0.42, 0.78, 0.98);
        vec3 colPearl = vec3(0.86, 0.62, 0.30);
        vec3 colAust  = vec3(0.95, 0.32, 0.24);

        float wSum = max(f_mart + f_pearl + f_aust, 1e-4);
        phaseCol = (f_mart * colMart + f_pearl * colPearl + f_aust * colAust) / wSum;

        // Fine crystalline micro-etch texture on cross-section face
        float laths = sin(vX0.y * 950.0 + vX0.z * 1100.0) * sin(vX0.y * 740.0 - vX0.z * 880.0);
        float lamellae = 0.5 + 0.5 * sin(vX0.y * 620.0 + sin(vX0.z * 480.0) * 1.6);
        phaseCol *= mix(0.88 + 0.16 * lamellae, 0.90 + 0.18 * abs(laths), f_mart);

        // Crisp iso-contour line marking the 50% martensite case-hardening boundary (hamon interior)
        float boundary = 1.0 - smoothstep(0.0, 0.06, abs(f_mart - 0.5));
        phaseCol = mix(phaseCol, vec3(1.0, 0.98, 0.92), boundary * 0.72);

        // Subtle stress contour rings every 200 MPa
        float sFrac = abs(fract(stress / 200.0 + 0.5) - 0.5);
        float sLine = 1.0 - smoothstep(0.0, 0.04, sFrac);
        phaseCol = mix(phaseCol, vec3(0.12, 0.14, 0.18), sLine * 0.18);
    } else if (aux1 > 0.5) {
        // === BENCH 2: Loam Mould Cope / Core Cross-Section Cap ===
        float strata = 0.5 + 0.5 * sin(length(vX0.xy) * 180.0 + vX0.z * 90.0);
        float grit = hash31(floor(vWorldPos * 420.0));
        vec3 clayA = vec3(0.54, 0.40, 0.26);
        vec3 clayB = vec3(0.41, 0.29, 0.19);
        phaseCol = mix(clayA, clayB, strata * 0.65) * (0.88 + 0.22 * grit);
        specPow = 8.0;
        specScale = 0.06;
        rimCol = vec3(0.75, 0.62, 0.42);
    } else {
        // === BENCH 2: Cu-Sn Bronze Bell Wall Cross-Section Cap ===
        float f_delta  = f_p1;
        float f_alpha  = f_p2;
        float f_liq    = f_p3;
        float porosity = clamp(aux0, 0.0, 1.0);

        // Vivid Cu-Sn dendritic cooling gradient: warm copper-gold alpha + bright silver-cyan delta Cu41Sn11
        vec3 colAlpha = vec3(0.88, 0.56, 0.24);
        vec3 colDelta = vec3(0.68, 0.87, 0.97);
        vec3 colLiq   = vec3(1.00, 0.66, 0.22);

        float dend = sin(vX0.z * 480.0 + sin(length(vX0.xy) * 620.0) * 2.2) * cos(length(vX0.xy) * 540.0);
        float deltaMask = smoothstep(0.55 - f_delta * 1.15, 0.68 - f_delta * 0.95, 0.5 + 0.5 * dend);
        phaseCol = mix(colAlpha, colDelta, clamp(f_delta * 0.55 + deltaMask * f_delta * 0.85, 0.0, 1.0));
        phaseCol = mix(phaseCol, colLiq, f_liq);

        // Dendritic thermal gradient highlight from outer chill wall to inner core
        float chill = 1.0 - smoothstep(0.0, 0.18, vExtra.x);
        phaseCol = mix(phaseCol, phaseCol * 1.15, chill * 0.35);

        // Visible internal gas shrinkage pores when vents are scarce
        if (porosity > 0.015) {
            vec3 cell = floor(vX0 * 240.0);
            vec3 fpos = fract(vX0 * 240.0) - 0.5;
            float rnd = hash31(cell);
            float poreR = clamp(porosity * 1.9, 0.06, 0.38);
            if (rnd < porosity * 4.2 && length(fpos) < poreR) {
                phaseCol = vec3(0.05, 0.04, 0.04);
                specScale = 0.02;
            }
        }
        rimCol = vec3(1.0, 0.88, 0.55);
    }

    // Interior crack fissure
    if (damage > 0.2) {
        phaseCol = mix(phaseCol, vec3(0.04, 0.01, 0.01), smoothstep(0.2, 0.7, damage));
    }

    // Polished cross-section specular + chamfered bright brass/steel perimeter highlight
    float ndotl = max(dot(N, L), 0.0);
    float ndoth = max(dot(N, normalize(L + V)), 0.0);
    float spec = pow(ndoth, specPow) * specScale;
    float rim = 1.0 - smoothstep(0.0, 0.12, vExtra.x);

    vec3 lit = phaseCol * (0.48 + 0.62 * ndotl) + vec3(spec) + rimCol * rim * 0.42;
    lit += planckBlackbody(T_K) * ((isBell && aux1 > 0.5) ? 0.25 : 0.95);

    outColor = vec4(linearToSrgb(acesToneMap(lit)), 1.0);
}
