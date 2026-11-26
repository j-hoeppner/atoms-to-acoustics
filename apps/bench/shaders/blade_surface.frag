#version 450
#include "bench_common.glsl"

layout(location = 0) in vec3 vWorldPos;
layout(location = 1) in vec3 vNormal;
layout(location = 2) in vec3 vX0;
layout(location = 3) in vec4 vPhys0; // x=T_K, y=f_mart, z=f_pearl, w=f_aust
layout(location = 4) in vec4 vPhys1; // x=oxide_nm, y=clay_mask, z=damage, w=aux
layout(location = 5) in vec4 vExtra; // x=matId, y=stress_MPa, z=ln_d_um, w=0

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

// Daylight smithy workshop environment IBL approximation
vec3 workshopSkyIbl(vec3 dir, float rough) {
    float up = clamp(dir.y * 0.5 + 0.5, 0.0, 1.0);
    vec3 warmFloor = vec3(0.28, 0.23, 0.18);
    vec3 studioWall = vec3(0.55, 0.58, 0.62);
    vec3 skylight = vec3(0.95, 0.98, 1.06);
    vec3 env = mix(warmFloor, studioWall, smoothstep(0.18, 0.52, up));
    env = mix(env, skylight, smoothstep(0.52, 0.92, up));
    // Bright workshop clerestory window reflection lobe
    vec3 winDir = normalize(vec3(0.45, 0.72, 0.52));
    float winGlow = pow(max(dot(dir, winDir), 0.0), mix(42.0, 4.0, rough));
    env += vec3(1.4, 1.36, 1.28) * winGlow * (1.0 - 0.55 * rough);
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
    return 0.55 * smoothNoise3(p) + 0.30 * smoothNoise3(p * 2.1 + 7.3) + 0.15 * smoothNoise3(p * 4.3 + 19.1);
}

float woodGrain(vec3 p) {
    float n = fbm3(p * vec3(14.0, 4.0, 36.0));
    float ring = sin((p.x * 22.0 + n * 4.5 + sin(p.z * 9.0) * 1.2) * 3.14159);
    float fine = smoothNoise3(p * vec3(40.0, 12.0, 180.0));
    return clamp(0.50 + 0.24 * ring + 0.26 * fine, 0.0, 1.0);
}

void main() {
    int matId = int(vExtra.x + 0.5);

    // Live 3D cutaway clip plane:
    //   Bench 1 clips blade steel (matId == 0)
    //   Bench 2 clips bell bronze (7), loam cope/core (8), vent pipes (9), molten pour (10)
    //   Outer loam cope (matId == 8 with vPhys1.z > 0.5) uses a stepped cutaway (-0.06 m)
    //   so the gleaming 3D revolved bronze bell emerges cleanly from inside the continuous dome cope!
    bool clippable = (matId == 0) || (matId >= 7 && matId <= 10);
    if (clippable && U.tankBoundsMin.w > 0.5) {
        float clipOff = U.clipPlane.w;
        if (matId == 8 && vPhys1.z > 0.5) {
            clipOff -= 0.060;
        }
        if (dot(vWorldPos, U.clipPlane.xyz) > clipOff) {
            discard;
        }
    }

    vec3 N = normalize(vNormal);
    if (!gl_FrontFacing) N = -N;
    vec3 V = normalize(U.camPosTime.xyz - vWorldPos);
    float ndotv = max(dot(N, V), 0.001);

    vec3 baseColor = vec3(0.70, 0.72, 0.75);
    float metallic = 0.0;
    float roughness = 0.5;
    vec3 emissive = vec3(0.0);

    if (matId == 0) {
        // === 3D LIVING BLADE CARBON STEEL ===
        float T_K      = vPhys0.x;
        float f_mart   = clamp(vPhys0.y, 0.0, 1.0);
        float f_pearl  = clamp(vPhys0.z, 0.0, 1.0);
        float oxide_nm = vPhys1.x;
        float clay     = clamp(vPhys1.y, 0.0, 1.0);
        float damage   = clamp(vPhys1.z, 0.0, 1.0);

        // Forged flow lines & grain sparkle in material rest coordinates X0 (enhanced by real forging fiber!)
        float forgeS = clamp(U.fiberForge.w, 0.0, 1.0);
        vec3 fAxis = (length(U.fiberForge.xyz) > 0.1) ? normalize(U.fiberForge.xyz) : vec3(1.0, 0.0, 0.0);
        float fiberCoord = dot(vX0, fAxis) * 95.0 + length(cross(vX0, fAxis)) * (260.0 + 180.0 * forgeS);
        float flow = sin(vX0.x * 190.0 + sin(vX0.y * 240.0) * 1.8 + vX0.z * 310.0) * 0.5 + 0.5;
        float forgedHada = 0.5 + 0.5 * sin(fiberCoord + fbm3(vX0 * 210.0) * 3.2);
        flow = mix(flow, forgedHada, 0.25 + 0.65 * forgeS);
        float fineGrain = fbm3(vX0 * 520.0);
        // Visible crystalline hamon frosting right along the martensite/pearlite transition band
        float hamonBand = smoothstep(0.18, 0.50, f_mart) * smoothstep(0.92, 0.45, f_mart);
        float hamonWave = 0.5 + 0.5 * sin(vX0.x * 165.0 + vX0.y * 90.0);

        // Martensite edge is brighter, mirror-polished cool steel; pearlite spine is slightly warmer satin steel
        vec3 steelPearl = vec3(0.56, 0.57, 0.59) * (0.94 + 0.08 * flow);
        vec3 steelMart  = vec3(0.80, 0.83, 0.88) * (0.96 + 0.06 * fineGrain);
        vec3 steelCol   = mix(steelPearl, steelMart, f_mart);
        steelCol = mix(steelCol, vec3(0.94, 0.96, 1.00), hamonBand * (0.45 + 0.35 * hamonWave));

        // Real thin-film oxide temper interference colors (straw -> bronze -> purple -> blue)
        vec3 oxideTint = thinFilmOxideTint(oxide_nm, ndotv);
        steelCol *= oxideTint;

        float steelRough = mix(0.32, 0.16, f_mart) + hamonBand * 0.10 + (1.0 - flow) * 0.04;
        steelRough = clamp(steelRough + smoothstep(10.0, 80.0, oxide_nm) * 0.06, 0.12, 0.55);

        // Insulating loam clay coat (yakiba-tsuchi) on spine
        float clayTex = 0.80 + 0.32 * fbm3(vX0 * 240.0);
        vec3 clayCol = vec3(0.56, 0.42, 0.29) * clayTex;
        float clayMask = smoothstep(0.18, 0.62, clay);

        baseColor = mix(steelCol, clayCol, clayMask);
        metallic  = mix(0.94, 0.04, clayMask);
        roughness = mix(steelRough, 0.88, clayMask);

        // Dark 3D fracture fissure when quench tensile stress exceeds cleavage limit
        if (damage > 0.15) {
            float crackBand = smoothstep(0.15, 0.72, damage);
            float fissure = smoothstep(0.35, 0.85, damage) * (0.65 + 0.35 * sin(vX0.y * 420.0 + vX0.x * 80.0));
            baseColor = mix(baseColor, vec3(0.03, 0.025, 0.025), crackBand * 0.92);
            metallic *= (1.0 - crackBand * 0.9);
            roughness = mix(roughness, 0.95, crackBand);
            // Subtle crimson stress-warning glint right at active crack tip
            emissive += vec3(0.55, 0.08, 0.03) * fissure * (1.0 - clayMask) * 0.35;
        }

        // Real Planck blackbody incandescence (attenuated slightly under insulating clay)
        emissive += planckBlackbody(T_K) * (1.0 - 0.55 * clayMask);

        // Subtle modal Chladni standing-wave shimmer when struck (vPhys1.w carries normalized modal excitation)
        float modalGlow = clamp(abs(vPhys1.w), 0.0, 1.0);
        if (modalGlow > 0.01) {
            baseColor += vec3(0.05, 0.10, 0.16) * modalGlow;
        }
    } else if (matId == 1) {
        // Hearth refractory stone masonry (smooth fBm stone + mortar seams)
        float grain = fbm3(vWorldPos * 38.0);
        float fine = smoothNoise3(vWorldPos * 140.0);
        float mortar = smoothstep(0.03, 0.07, abs(fract(vWorldPos.y * 28.0) - 0.5))
                     * smoothstep(0.02, 0.05, abs(fract(vWorldPos.x * 14.0 + floor(vWorldPos.y * 28.0) * 0.5) - 0.5));
        baseColor = mix(vec3(0.22, 0.20, 0.19), vec3(0.38, 0.35, 0.32) * (0.78 + 0.40 * grain + 0.12 * fine), mortar);
        metallic = 0.02;
        roughness = 0.88;
    } else if (matId == 2) {
        // Glowing charcoal embers bed in hearth (smooth glowing fissures + dark charred chunks)
        float chunk = fbm3(vWorldPos * 42.0);
        float crack = smoothstep(0.38, 0.72, fbm3(vWorldPos * 75.0 + vec3(3.1, 0.0, 1.7)));
        float pulse = 0.88 + 0.12 * sin(U.camPosTime.w * 3.2 + vWorldPos.x * 38.0 + vWorldPos.z * 34.0);
        float emberT = mix(780.0, 1290.0, crack * pulse);
        baseColor = vec3(0.05, 0.045, 0.045) * (0.6 + 0.8 * chunk);
        metallic = 0.0;
        roughness = 0.92;
        emissive = planckBlackbody(emberT) * (0.25 + 1.15 * crack);
    } else if (matId == 3) {
        // Forged iron anvil / bend rig with brushed patina
        float brushed = 0.92 + 0.14 * fbm3(vWorldPos * vec3(18.0, 40.0, 65.0));
        float wear = smoothstep(0.75, 0.95, N.y);
        baseColor = mix(vec3(0.18, 0.19, 0.21), vec3(0.46, 0.48, 0.52), wear) * brushed;
        metallic = mix(0.72, 0.92, wear);
        roughness = mix(0.52, 0.24, wear);
    } else if (matId == 4) {
        // Daylight oak smithy workbench top
        float g = woodGrain(vWorldPos);
        baseColor = mix(vec3(0.29, 0.20, 0.13), vec3(0.48, 0.35, 0.22), g);
        metallic = 0.0;
        roughness = mix(0.68, 0.50, g);
    } else if (matId == 5) {
        // Bright daylight workshop floor / studio backdrop
        float tile = 0.96 + 0.04 * sin(vWorldPos.x * 16.0) * sin(vWorldPos.z * 16.0);
        baseColor = vec3(0.66, 0.65, 0.62) * tile;
        metallic = 0.0;
        roughness = 0.82;
    } else if (matId == 6) {
        // Cutaway brass/copper accent frame / indicator
        baseColor = vec3(0.84, 0.64, 0.28);
        metallic = 0.88;
        roughness = 0.24;
    } else if (matId == 7) {
        // === 3D REVOLVED BELL BRONZE (Cu-Sn, 10% alpha <-> 20% bell bronze <-> 25% brittle delta) ===
        float T_K      = vPhys0.x;
        float f_delta  = clamp(vPhys0.y, 0.0, 1.0);
        float f_alpha  = clamp(vPhys0.z, 0.0, 1.0);
        float f_liq    = clamp(vPhys0.w, 0.0, 1.0);
        float porosity = clamp(vPhys1.x, 0.0, 1.0);
        float patina   = clamp(vPhys1.y, 0.0, 1.0);
        float damage   = clamp(vPhys1.z, 0.0, 1.0);
        float modalAmp = clamp(abs(vPhys1.w), 0.0, 1.0);

        // Authentic Cu-Sn alloy color progression:
        //   10% Sn (alpha copper-bronze) -> warm reddish copper-gold
        //   20% Sn (classic bell bronze) -> luminous champagne-gold bronze
        //   25% Sn (high-delta speculum) -> pale silvery-gold brittle intermetallic
        vec3 colAlpha = vec3(0.84, 0.48, 0.28);
        vec3 colBell  = vec3(0.90, 0.72, 0.40);
        vec3 colDelta = vec3(0.85, 0.83, 0.78);
        float deltaMix = clamp(f_delta / 0.65, 0.0, 1.0);
        vec3 bronzeCol = (deltaMix < 0.55)
            ? mix(colAlpha, colBell, deltaMix / 0.55)
            : mix(colBell, colDelta, (deltaMix - 0.55) / 0.45);

        // Subtle lathe-turned loam-cast concentric sweep marks & dendritic micro-shimmer
        float sweep = 0.94 + 0.08 * sin(vX0.z * 260.0 + fbm3(vX0 * 90.0) * 2.5);
        float castGrain = 0.93 + 0.12 * fbm3(vX0 * 240.0);
        bronzeCol *= sweep * castGrain;

        // Subtle dark foundry loam patina in recessed flutes (slightly warmer matte)
        vec3 patinaCol = vec3(0.30, 0.26, 0.19);
        bronzeCol = mix(bronzeCol, patinaCol, patina * 0.35);

        // Visible gas porosity pockmarks when Luftpfeifen vents are missing/insufficient
        if (porosity > 0.015) {
            float pNoise = fbm3(vX0 * 320.0);
            float pit = smoothstep(0.76 - porosity * 1.45, 0.84 - porosity * 1.10, pNoise);
            bronzeCol = mix(bronzeCol, vec3(0.11, 0.09, 0.07), pit * clamp(porosity * 5.0, 0.0, 0.92));
            roughness = mix(0.22, 0.86, pit);
        } else {
            roughness = mix(0.24, 0.17, deltaMix) + patina * 0.18;
        }

        // Liquid bronze melt sheen while pouring/solidifying
        if (f_liq > 0.05) {
            float rip = 0.5 + 0.5 * sin(vWorldPos.x * 120.0 + U.camPosTime.w * 7.0) * cos(vWorldPos.z * 120.0 - U.camPosTime.w * 6.0);
            bronzeCol = mix(bronzeCol, vec3(1.0, 0.76, 0.34) * (0.9 + 0.15 * rip), f_liq * 0.6);
            roughness = mix(roughness, 0.12, f_liq);
        }

        baseColor = bronzeCol;
        metallic = mix(0.92, 0.55, patina * 0.4);

        // Localized 3D meridional crack fissure (Liberty Bell / Big Ben split!)
        if (damage > 0.15) {
            float crackBand = smoothstep(0.15, 0.65, damage);
            float jag = 0.6 + 0.4 * sin(vX0.z * 320.0 + vX0.x * 110.0);
            baseColor = mix(baseColor, vec3(0.03, 0.02, 0.02), crackBand * 0.95);
            metallic *= (1.0 - crackBand * 0.92);
            roughness = mix(roughness, 0.95, crackBand);
            emissive += vec3(0.68, 0.12, 0.04) * crackBand * jag * 0.42;
        }

        // Planck blackbody incandescence during pouring & cooling
        emissive += planckBlackbody(T_K) * (0.95 + 0.35 * f_liq);

        // Subtle standing-wave acoustic shimmer when struck (m=2/3/4 vibration)
        if (modalAmp > 0.01) {
            baseColor += vec3(0.14, 0.11, 0.04) * modalAmp;
        }
    } else if (matId == 8) {
        // === FOUNDRY LOAM MOULD COPE & CORE (baked clay + straw + horsehair loam) ===
        float coarse = fbm3(vWorldPos * 32.0);
        float fine   = smoothNoise3(vWorldPos * 145.0);
        float straw  = smoothstep(0.74, 0.86, fbm3(vWorldPos * vec3(110.0, 45.0, 110.0)));
        float hotFace = clamp(vPhys1.y, 0.0, 1.0); // 1 near molten bronze cavity
        vec3 rawLoam   = mix(vec3(0.49, 0.37, 0.25), vec3(0.65, 0.51, 0.35), coarse) * (0.88 + 0.22 * fine);
        vec3 bakedLoam = vec3(0.24, 0.16, 0.12) * (0.8 + 0.35 * coarse);
        baseColor = mix(rawLoam, bakedLoam, hotFace * 0.75);
        baseColor = mix(baseColor, vec3(0.76, 0.65, 0.44), straw * 0.28 * (1.0 - hotFace));
        metallic = 0.0;
        roughness = 0.91;
        if (vPhys0.x > 740.0) {
            emissive += planckBlackbody(vPhys0.x) * 0.45 * hotFace;
        }
    } else if (matId == 9) {
        // === 3D LUFTPFEIFEN AIR VENT CHANNELS (pale refractory pipe + dark soot bore) ===
        float bore = clamp(vPhys1.y, 0.0, 1.0); // 1 = inner vent bore, 0 = outer refractory collar
        float grain = fbm3(vWorldPos * 95.0);
        vec3 collar = vec3(0.82, 0.76, 0.62) * (0.88 + 0.20 * grain);
        vec3 soot   = vec3(0.12, 0.11, 0.10);
        baseColor = mix(collar, soot, bore);
        metallic = 0.04;
        roughness = mix(0.74, 0.94, bore);
        if (vPhys0.x > 760.0) {
            emissive += planckBlackbody(vPhys0.x) * 0.35 * bore;
        }
    } else {
        // === MOLTEN BRONZE POUR STREAM / SPRUE FUNNEL (matId == 10) ===
        float T_K = max(vPhys0.x, 1280.0);
        float flow = 0.5 + 0.5 * sin(vWorldPos.y * 85.0 - U.camPosTime.w * 14.0 + fbm3(vWorldPos * 60.0) * 3.0);
        baseColor = vec3(0.95, 0.65, 0.25);
        metallic = 0.70;
        roughness = 0.16;
        emissive = planckBlackbody(T_K) * (1.15 + 0.45 * flow);
    }

    // Key sun daylight + cool fill light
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

    // Soft analytical contact shadow on bench beneath blade, anvil & tank
    float contactAO = 1.0;
    if (matId == 4 || matId == 5) {
        float dBlade = length(vWorldPos.xz - vec2(0.0, 0.0));
        contactAO *= mix(0.62, 1.0, smoothstep(0.05, 0.22, dBlade));
    }

    vec3 sunCol = vec3(1.18, 1.13, 1.05) * U.sunDirIntensity.w;
    vec3 Lo = (kdSun * baseColor / 3.14159265 + specSun) * sunCol * ndotl * contactAO;

    // Secondary cool workshop window fill light
    vec3 Lfill = normalize(vec3(-0.65, 0.55, -0.52));
    float ndotlFill = max(dot(N, Lfill), 0.0);
    Lo += (1.0 - metallic) * baseColor * vec3(0.32, 0.37, 0.44) * ndotlFill * 0.45 * contactAO;

    // Dynamic warm point glow light from hot blade & hearth embers
    vec3 toGlow = U.glowPosPower.xyz - vWorldPos;
    float dist2 = dot(toGlow, toGlow) + 0.012;
    vec3 Lglow = normalize(toGlow);
    float ndotlGlow = max(dot(N, Lglow), 0.0);
    float atten = U.glowPosPower.w / (1.0 + 18.0 * dist2);
    vec3 Hglow = normalize(Lglow + V);
    vec3 Fglow = fresnelSchlick(max(dot(Hglow, V), 0.0), F0);
    float Dglow = dGGX(max(dot(N, Hglow), 0.0), max(roughness, 0.18));
    vec3 glowRad = vec3(1.0, 0.42, 0.12) * atten;
    Lo += ((1.0 - metallic) * baseColor * 0.32 + Fglow * Dglow * 0.18) * glowRad * ndotlGlow;

    // Ambient daylight skylight IBL (diffuse + glossy reflection)
    vec3 R = reflect(-V, N);
    vec3 F_ibl = fresnelSchlick(ndotv, F0);
    vec3 envDiff = workshopSkyIbl(N, 0.95);
    vec3 envSpec = workshopSkyIbl(R, roughness);
    vec3 ambient = (1.0 - F_ibl) * (1.0 - metallic) * baseColor * envDiff * 0.58
                 + F_ibl * envSpec * mix(0.92, 0.30, roughness);
    ambient *= contactAO;

    vec3 color = ambient + Lo + emissive;
    color = linearToSrgb(acesToneMap(color));
    outColor = vec4(color, 1.0);
}
