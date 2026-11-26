#version 450
#include "bench_common.glsl"

// Direct PBR Shading for Live GPU Surface Nets Mesh (vkCmdDrawIndexedIndirect, 64 B SurfaceVertex)
layout(location = 0) in vec3 vWorldPos;
layout(location = 1) in vec3 vNormal;
layout(location = 2) in vec3 vX0;
layout(location = 3) in vec4 vAttr0; // (T_K, f_2 [mart/delta/bcc], f_3 [pearl/alpha/laves], oxide_nm)
layout(location = 4) in vec4 vAttr1; // (fiber_s, damage_D, f_1 [aust/liq/b2], modalAmp)

layout(location = 0) out vec4 outColor;

// GGX Microfacet PBR helpers
float dGGX(float ndoth, float rough) {
    float a = rough * rough;
    float a2 = a * a;
    float d = ndoth * ndoth * (a2 - 1.0) + 1.0;
    return a2 / max(3.14159265 * d * d, 1e-6);
}

float gSchlick(float ndotv, float rough) {
    float k = (rough + 1.0) * (rough + 1.0) * 0.125;
    return ndotv / max(ndotv * (1.0 - k) + k, 1e-6);
}

vec3 fresnelSchlick(float cosT, vec3 F0) {
    return F0 + (1.0 - F0) * pow(clamp(1.0 - cosT, 0.0, 1.0), 5.0);
}

vec3 workshopSkyIbl(vec3 dir, float rough) {
    float up = clamp(dir.y * 0.5 + 0.5, 0.0, 1.0);
    vec3 warmFloor = vec3(0.28, 0.23, 0.18);
    vec3 studioWall = vec3(0.56, 0.59, 0.64);
    vec3 skylight = vec3(0.96, 0.99, 1.08);
    vec3 env = mix(warmFloor, studioWall, smoothstep(0.18, 0.52, up));
    env = mix(env, skylight, smoothstep(0.52, 0.92, up));
    vec3 winDir = normalize(vec3(0.45, 0.72, 0.52));
    float winGlow = pow(max(dot(dir, winDir), 0.0), mix(46.0, 4.0, rough));
    env += vec3(1.45, 1.38, 1.30) * winGlow * (1.0 - 0.52 * rough);
    return env;
}

float smoothNoise3(vec3 p) {
    vec3 i = floor(p);
    vec3 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float n000 = hash31(i + vec3(0.0, 0.0, 0.0));
    float n100 = hash31(i + vec3(1.0, 0.0, 0.0));
    float n010 = hash31(i + vec3(0.0, 1.0, 0.0));
    float n110 = hash31(i + vec3(1.0, 1.0, 0.0));
    float n001 = hash31(i + vec3(0.0, 0.0, 1.0));
    float n101 = hash31(i + vec3(1.0, 0.0, 1.0));
    float n011 = hash31(i + vec3(0.0, 1.0, 1.0));
    float n111 = hash31(i + vec3(1.0, 1.0, 1.0));
    float nx00 = mix(n000, n100, f.x);
    float nx10 = mix(n010, n110, f.x);
    float nx01 = mix(n001, n101, f.x);
    float nx11 = mix(n011, n111, f.x);
    return mix(mix(nx00, nx10, f.y), mix(nx01, nx11, f.y), f.z);
}

float fbm3(vec3 p) {
    return 0.55 * smoothNoise3(p) + 0.30 * smoothNoise3(p * 2.13 + 7.3) + 0.15 * smoothNoise3(p * 4.29 + 19.1);
}

// Analytical procedural micro-facet normal perturbation for crystalline cleavage fissures
vec3 crackFacetNormalPerturb(vec3 x0, float strength) {
    const float eps = 0.0012;
    vec3 q = x0 * 240.0;
    float h0 = fbm3(q);
    float hx = fbm3(q + vec3(eps * 240.0, 0.0, 0.0));
    float hy = fbm3(q + vec3(0.0, eps * 240.0, 0.0));
    float hz = fbm3(q + vec3(0.0, 0.0, eps * 240.0));
    return vec3(hx - h0, hy - h0, hz - h0) * (strength * 3.8);
}

void main() {
    // Live 3D cutaway plane clip
    float clipDist = dot(vWorldPos, U.clipPlane.xyz) - U.clipPlane.w;
    if (U.tankBoundsMin.w > 0.5 && clipDist > 0.0) {
        discard;
    }

    vec3 N = normalize(vNormal + vec3(0.0, 1e-6, 0.0));
    bool isCutInterior = !gl_FrontFacing;
    if (isCutInterior) N = -N;
    vec3 V = normalize(U.camPosTime.xyz - vWorldPos);
    float ndotv = max(dot(N, V), 0.001);

    float T_K      = vAttr0.x;
    float f2       = clamp(vAttr0.y, 0.0, 1.0); // Fe-C: f_mart  | Cu-Sn: f_delta | Fe-Ti: f_bcc
    float f3       = clamp(vAttr0.z, 0.0, 1.0); // Fe-C: f_pearl | Cu-Sn: f_alpha | Fe-Ti: f_laves (C14)
    float oxide_nm = max(vAttr0.w, 0.0);
    float fiber_s  = clamp(vAttr1.x, 0.0, 1.0);
    float damage_D = clamp(vAttr1.y, 0.0, 1.0);
    float f1       = clamp(vAttr1.z, 0.0, 1.0); // Fe-C: f_aust  | Cu-Sn: f_liq   | Fe-Ti: f_b2 (B2 CsCl)
    float modalAmp = clamp(vAttr1.w, 0.0, 1.0);

    int alloyId = int(U.tankBoundsMax.w + 0.5); // 0 = Fe-C, 1 = Cu-Sn, 2 = Fe-Ti

    // Material-space cast dendritic / crystalline micro-texture (advected with X0!)
    float grain   = fbm3(vX0 * 145.0);
    float fineG   = smoothNoise3(vX0 * 410.0);
    float flowTex = 0.5 + 0.5 * sin(vX0.x * 160.0 + sin(vX0.y * 210.0 + grain * 3.5) * 1.6);

    vec3 baseColor = vec3(0.72, 0.75, 0.80);
    float metallic = 0.92;
    float roughness = 0.24;
    vec3 emissive = vec3(0.0);

    if (alloyId == 0) {
        // === ALLOY 0: Fe-0.8C Carbon Steel ===
        vec3 colPearl = vec3(0.55, 0.56, 0.59) * (0.92 + 0.14 * flowTex);
        vec3 colMart  = vec3(0.80, 0.84, 0.90) * (0.94 + 0.10 * fineG);
        vec3 colAust  = vec3(0.76, 0.64, 0.58) * (0.94 + 0.10 * grain);
        float wSum = max(f1 + f2 + f3, 1e-4);
        baseColor = (f1 * colAust + f2 * colMart + f3 * colPearl) / wSum;
        baseColor *= thinFilmOxideTint(oxide_nm, ndotv);
        roughness = mix(0.30, 0.17, f2) + (1.0 - flowTex) * 0.05;
        metallic = 0.94;
    } else if (alloyId == 1) {
        // === ALLOY 1: Cu-20Sn Bell Bronze ===
        vec3 colAlpha = vec3(0.86, 0.52, 0.28);
        vec3 colBell  = vec3(0.92, 0.74, 0.42);
        vec3 colDelta = vec3(0.84, 0.87, 0.90);
        float deltaMix = clamp(f2 / 0.55, 0.0, 1.0);
        baseColor = (deltaMix < 0.55)
            ? mix(colAlpha, colBell, deltaMix / 0.55)
            : mix(colBell, colDelta, (deltaMix - 0.55) / 0.45);
        baseColor *= (0.90 + 0.18 * grain) * (0.95 + 0.08 * fineG);
        if (f1 > 0.05) {
            baseColor = mix(baseColor, vec3(1.0, 0.78, 0.36), f1 * 0.55);
            roughness = mix(0.22, 0.11, f1);
        } else {
            roughness = mix(0.24, 0.16, deltaMix);
        }
        metallic = 0.93;
    } else {
        // === ALLOY 2: .tdb-free Fe-Ti Intermetallic (Ordered B2 CsCl FeTi + C14 Fe2Ti Laves) ===
        // B2 FeTi: luminous aerospace titanium-platinum silver with cool blue-slate depth
        // C14 Fe2Ti Laves: iridescent champagne-lavender crystalline facets (brittle intermetallic)
        // Disordered BCC alpha-Fe / beta-Ti: warm satin pewter-steel
        float crystalFacet = smoothstep(0.32, 0.76, fbm3(vX0 * 220.0 + vec3(2.4, 5.1, 1.7)));
        vec3 colB2    = mix(vec3(0.66, 0.74, 0.84), vec3(0.84, 0.90, 0.98), 0.55 * crystalFacet + 0.45 * fineG);
        vec3 colLaves = mix(vec3(0.76, 0.68, 0.86), vec3(0.94, 0.86, 0.98), crystalFacet);
        vec3 colBcc   = vec3(0.58, 0.60, 0.64) * (0.92 + 0.14 * grain);

        float wSum = max(f1 + f2 + f3, 1e-4);
        baseColor = (f1 * colB2 + f2 * colBcc + f3 * colLaves) / wSum;

        // Subtle cast dendritic band highlighting B2/C14 lamellar transition
        float eutecBand = smoothstep(0.15, 0.45, f3) * smoothstep(0.85, 0.45, f3);
        float lam = 0.5 + 0.5 * sin(vX0.x * 260.0 + vX0.y * 190.0 + grain * 4.0);
        baseColor = mix(baseColor, vec3(0.92, 0.88, 1.00), eutecBand * lam * 0.28);

        // High-temperature titanium-iron thin-film oxide interference sheen
        if (oxide_nm > 4.0) {
            baseColor *= thinFilmOxideTint(oxide_nm, ndotv);
        }
        roughness = mix(0.24, 0.15, f1) + f3 * 0.06 + (1.0 - crystalFacet) * 0.05;
        metallic = mix(0.93, 0.88, f3 * 0.4);
    }

    // Cast forging/solidification flow shimmer from fiber_s
    baseColor *= (0.95 + 0.09 * fiber_s * flowTex);

    // Crisp normal-mapped crack fissure darkening on Surface Nets carved crack walls!
    if (damage_D > 0.10 && !(isCutInterior && U.tankBoundsMin.w > 0.5)) {
        float crackBand = smoothstep(0.10, 0.52, damage_D);
        float deepCrack = smoothstep(0.28, 0.78, damage_D);

        // Micro-faceted brittle cleavage normal perturbation along fissure walls
        vec3 dN = crackFacetNormalPerturb(vX0, crackBand);
        N = normalize(N + dN);
        ndotv = max(dot(N, V), 0.001);

        // Dark shadowed fissure interior with crisp crystalline cleavage lip glint
        float facetGlint = smoothstep(0.55, 0.88, fbm3(vX0 * 360.0));
        vec3 crackDark = mix(vec3(0.035, 0.030, 0.035), vec3(0.14, 0.11, 0.13), facetGlint * (1.0 - deepCrack));
        baseColor = mix(baseColor, crackDark, crackBand * 0.90);
        metallic *= (1.0 - crackBand * 0.85);
        roughness = mix(roughness, 0.92, crackBand);

        // Subtle energetic amber-crimson cleavage edge highlight right at active fracture tips
        float tipBand = smoothstep(0.16, 0.42, damage_D) * (1.0 - smoothstep(0.58, 0.92, damage_D));
        emissive += vec3(0.75, 0.20, 0.08) * tipBand * (0.45 + 0.55 * facetGlint) * 0.42;
    }

    // Solid metallic section-cut interior shading on back-facing clipped fragments
    // Projects fragment onto the exact cutaway plane (pCut) with planar section normal
    // so sliced live Surface Nets meshes read as solid machined metallic cross-sections!
    if (isCutInterior && U.tankBoundsMin.w > 0.5) {
        vec3 cutN = normalize(U.clipPlane.xyz);
        if (dot(cutN, V) < 0.0) cutN = -cutN;
        N = cutN;
        ndotv = max(dot(N, V), 0.001);

        // Exact ray-plane intersection on the cutaway slice plane for distortion-free section texture
        vec3 rayDir = vWorldPos - U.camPosTime.xyz;
        float denom = dot(rayDir, U.clipPlane.xyz);
        vec3 pCut = vWorldPos;
        if (abs(denom) > 1e-5) {
            float tCut = (U.clipPlane.w - dot(U.camPosTime.xyz, U.clipPlane.xyz)) / denom;
            pCut = U.camPosTime.xyz + rayDir * clamp(tCut, 0.0, 1.0);
        }

        // Planar brushed-metal machining marks & crystalline micro-etch on the flat cut face
        vec2 secUV = pCut.zy;
        float diagEtch = 0.5 + 0.5 * sin((secUV.x * 0.78 + secUV.y * 0.62) * 1800.0);
        float crossGrain = smoothstep(0.25, 0.78, fbm3(vec3(secUV * 320.0, U.clipPlane.w * 80.0)));
        float lathBands = 0.5 + 0.5 * sin(secUV.x * 520.0 + sin(secUV.y * 440.0 + crossGrain * 3.0) * 1.4);

        // Radial core-to-rim distance on the cut face (matches ingot center y~0.056, z~0.0)
        vec2 coreDelta = vec2(pCut.z / 0.022, (pCut.y - 0.056) / 0.013);
        float coreR = clamp(length(coreDelta), 0.0, 1.25);
        float coreWeight = smoothstep(1.05, 0.12, coreR);

        vec3 rimMetal;
        vec3 coreMetal;
        if (alloyId == 2) {
            // Fe-Ti: crisp titanium-steel chill rim -> luminous champagne-lavender C14/B2 machined core
            rimMetal  = vec3(0.42, 0.56, 0.78);
            coreMetal = vec3(0.86, 0.72, 0.94);
        } else if (alloyId == 1) {
            // Cu-Sn: warm copper-gold alpha chill rim -> bright silver-bronze delta core
            rimMetal  = vec3(0.86, 0.52, 0.22);
            coreMetal = vec3(0.95, 0.80, 0.48);
        } else {
            // Fe-C: blue-silver martensite hardened case -> warm satin pearlite core
            rimMetal  = vec3(0.42, 0.72, 0.94);
            coreMetal = vec3(0.86, 0.66, 0.42);
        }

        vec3 secMetal = mix(rimMetal, coreMetal, coreWeight);
        // Distinct crystalline phase etch & machined metallic sheen
        secMetal *= (0.84 + 0.22 * mix(crossGrain, lathBands, 0.45)) * (0.94 + 0.10 * diagEtch);

        // Subtle iso-contour ring delineating the solidifying chill zone
        float chillIso = 1.0 - smoothstep(0.0, 0.06, abs(coreWeight - 0.50));
        secMetal = mix(secMetal, vec3(0.98, 0.96, 0.90), chillIso * 0.42);

        // Warm solidifying core thermal tint & subtle incandescence in the hot heart of the section
        float hotCore = clamp((T_K - 480.0) / 700.0, 0.0, 1.0) * coreWeight;
        secMetal = mix(secMetal, vec3(0.98, 0.56, 0.24), hotCore * 0.45);
        emissive += vec3(0.85, 0.34, 0.08) * hotCore * 0.22;

        // Crisp dark interior fissure line if crack intersects the section plane
        if (damage_D > 0.25) {
            secMetal = mix(secMetal, vec3(0.05, 0.04, 0.05), smoothstep(0.25, 0.78, damage_D) * 0.85);
        }

        baseColor = secMetal;
        metallic = 0.76;
        roughness = 0.24 + 0.08 * (1.0 - diagEtch);
    }

    // Crisp bright brass-gold contour line right along the 3D cutaway slice edge
    if (U.tankBoundsMin.w > 0.5) {
        float cutRim = 1.0 - smoothstep(0.0, 0.0026, abs(clipDist));
        baseColor = mix(baseColor, vec3(0.98, 0.86, 0.48), cutRim * 0.78);
        emissive += vec3(0.45, 0.32, 0.10) * cutRim * 0.45;
    }

    // Real Planck blackbody incandescence (vivid white-yellow molten pour -> orange-red cooling core)
    emissive += planckBlackbody(T_K) * 1.05;

    // Subtle modal Chladni acoustic standing-wave shimmer on strike
    if (modalAmp > 0.01) {
        vec3 mTint = (alloyId == 2) ? vec3(0.10, 0.16, 0.26) : vec3(0.12, 0.11, 0.06);
        baseColor += mTint * modalAmp;
    }

    // Key daylight sun + cool fill + dynamic glow light + sky IBL (identical calibration to blade_surface.frag)
    vec3 Lsun = normalize(U.sunDirIntensity.xyz);
    vec3 Hsun = normalize(Lsun + V);
    float ndotl = max(dot(N, Lsun), 0.0);
    float ndoth = max(dot(N, Hsun), 0.0);

    vec3 F0 = mix(vec3(0.04), baseColor, metallic);
    float D = dGGX(ndoth, roughness);
    float G = gSchlick(ndotv, roughness) * gSchlick(max(ndotl, 0.001), roughness);
    vec3 F  = fresnelSchlick(max(dot(Hsun, V), 0.0), F0);
    vec3 specSun = (D * G * F) / max(4.0 * ndotv * max(ndotl, 0.001), 1e-4);
    vec3 kdSun = (vec3(1.0) - F) * (1.0 - metallic);

    vec3 sunCol = vec3(1.18, 1.13, 1.05) * U.sunDirIntensity.w;
    vec3 Lo = (kdSun * baseColor / 3.14159265 + specSun) * sunCol * ndotl;

    vec3 Lfill = normalize(vec3(-0.65, 0.55, -0.52));
    float ndotlFill = max(dot(N, Lfill), 0.0);
    Lo += (1.0 - metallic) * baseColor * vec3(0.32, 0.37, 0.44) * ndotlFill * 0.45;

    vec3 toGlow = U.glowPosPower.xyz - vWorldPos;
    float dist2 = dot(toGlow, toGlow) + 0.012;
    vec3 Lglow = normalize(toGlow);
    float ndotlGlow = max(dot(N, Lglow), 0.0);
    float atten = U.glowPosPower.w / (1.0 + 18.0 * dist2);
    vec3 Hglow = normalize(Lglow + V);
    vec3 Fglow = fresnelSchlick(max(dot(Hglow, V), 0.0), F0);
    float Dglow = dGGX(max(dot(N, Hglow), 0.0), max(roughness, 0.18));
    vec3 glowRad = vec3(1.0, 0.44, 0.14) * atten;
    Lo += ((1.0 - metallic) * baseColor * 0.32 + Fglow * Dglow * 0.18) * glowRad * ndotlGlow;

    vec3 R = reflect(-V, N);
    vec3 F_ibl = fresnelSchlick(ndotv, F0);
    vec3 envDiff = workshopSkyIbl(N, 0.95);
    vec3 envSpec = workshopSkyIbl(R, roughness);
    vec3 ambient = (1.0 - F_ibl) * (1.0 - metallic) * baseColor * envDiff * 0.58
                 + F_ibl * envSpec * mix(0.95, 0.30, roughness);

    vec3 color = ambient + Lo + emissive;
    color = linearToSrgb(acesToneMap(color));
    outColor = vec4(color, 1.0);
}
