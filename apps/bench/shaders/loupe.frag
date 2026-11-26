#version 450
#include "bench_common.glsl"

layout(location = 0) in vec2 vUv;
layout(location = 0) out vec4 outColor;

// -----------------------------------------------------------------------------
// Mode 1: 100 um 3D Voronoi Metallograph (grains ln_d_um, martensite laths,
//         pearlite lamellae, slip bands ln_rho_disl, elastic strain H)
// -----------------------------------------------------------------------------
vec3 renderMetallograph(vec2 p) {
    float f_aust  = clamp(U.cursorMicro0.y, 0.0, 1.0);
    float f_mart  = clamp(U.cursorMicro0.z, 0.0, 1.0);
    float f_pearl = clamp(U.cursorMicro0.w, 0.0, 1.0);
    float ln_d_um = U.cursorMicro1.x;
    float ln_rho  = U.cursorMicro1.y;
    float T_K     = U.cursorMicro1.z;
    float damage  = clamp(U.cursorStrain0.w, 0.0, 1.0);

    // Physical grain density scaled inversely by grain diameter d = exp(ln_d_um) [um]
    float d_um = clamp(exp(ln_d_um), 5.0, 120.0);
    float scale = clamp(95.0 / d_um, 2.2, 10.0);

    // Apply real 3x3 elastic/plastic strain distortion H + forging fiber elongation to local 3D Voronoi slice
    mat3 Hclamped = mat3(
        clamp(U.cursorStrain0.xyz * 3.0, vec3(-0.35), vec3(0.35)),
        clamp(U.cursorStrain1.xyz * 3.0, vec3(-0.35), vec3(0.35)),
        clamp(U.cursorStrain2.xyz * 3.0, vec3(-0.35), vec3(0.35))
    );

    int benchMode = int(U.bellMeta.x + 0.5); // 0=Fe-C Blade, 1=Cu-Sn Bell, 2=Crucible Sandbox
    int alloyId   = (benchMode == 0) ? 0 : ((benchMode == 1) ? 1 : int(U.bellMeta.y + 0.5));
    bool isBell   = (alloyId == 1);
    bool isFeTi   = (alloyId == 2);
    vec2 pAniso = p;
    if (alloyId == 0) {
        // Forging fiber elongation from 4-byte fiber_tex: visibly stretches grains along forged flow lines!
        float fStr = clamp(U.fiberForge.w, 0.0, 1.0);
        if (fStr > 0.01) {
            vec2 fDir = normalize(vec2(U.fiberForge.x, U.fiberForge.y) + vec2(1e-4, 0.0));
            vec2 fPerp = vec2(-fDir.y, fDir.x);
            float uF = dot(p, fDir);
            float vF = dot(p, fPerp);
            float alongScale = mix(1.0, 0.42, fStr);
            float perpScale  = mix(1.0, 1.85, fStr);
            pAniso = fDir * (uF * alongScale) + fPerp * (vF * perpScale);
        }
    }
    vec3 q3 = (mat3(1.0) + Hclamped) * vec3(pAniso * scale, 0.35);

    vec3 ip = floor(q3);
    vec3 fp = fract(q3);

    float d1 = 1e9;
    float d2 = 1e9;
    vec3 bestId = vec3(0.0);
    for (int kz = -1; kz <= 1; ++kz) {
        for (int ky = -1; ky <= 1; ++ky) {
            for (int kx = -1; kx <= 1; ++kx) {
                vec3 nb = vec3(float(kx), float(ky), float(kz));
                vec3 rnd = hash33(ip + nb);
                vec3 diff = nb + 0.15 + 0.70 * rnd - fp;
                float dist = dot(diff, diff);
                if (dist < d1) {
                    d2 = d1;
                    d1 = dist;
                    bestId = ip + nb;
                } else if (dist < d2) {
                    d2 = dist;
                }
            }
        }
    }

    float edgeDist = sqrt(d2) - sqrt(d1);
    float grainBoundary = 1.0 - smoothstep(0.015, 0.065, edgeDist);
    vec3 gRnd = hash33(bestId);
    float grainAngle = gRnd.x * 6.283185;
    vec2 dir = vec2(cos(grainAngle), sin(grainAngle));
    vec2 ortho = vec2(-dir.y, dir.x);
    float uG = dot(p, dir);
    float vG = dot(p, ortho);

    vec3 col;
    if (isFeTi) {
        // === BENCH 3 (.tdb-free Fe-Ti): Ordered B2 CsCl FeTi Grains + Hexagonal C14 Fe2Ti Laves Colonies ===
        // cursorMicro0: x=x_Ti/100, y=f_b2, z=f_bcc, w=f_laves
        float f_b2    = clamp(U.cursorMicro0.y, 0.0, 1.0);
        float f_bcc   = clamp(U.cursorMicro0.z, 0.0, 1.0);
        float f_laves = clamp(U.cursorMicro0.w, 0.0, 1.0);

        // Ordered B2 CsCl FeTi faceted equiaxed grains with anti-phase domain (APD) shimmer
        float apd = 0.5 + 0.5 * sin(uG * 58.0 + sin(vG * 42.0) * 1.4 + gRnd.x * 11.0);
        float twin = step(0.58, fract(uG * 16.0 + gRnd.z * 6.0));
        vec3 colB2 = mix(vec3(0.28, 0.46, 0.68), vec3(0.76, 0.88, 0.98), 0.45 * apd + 0.30 * twin + 0.25 * gRnd.y);

        // Hexagonal C14 Fe2Ti Laves intermetallic plates / eutectic laths (60-deg trigonal needles!)
        float a60  = grainAngle + 1.04719755;
        float a120 = grainAngle - 1.04719755;
        float hex1 = abs(sin((p.x * cos(a60)  + p.y * sin(a60))  * 150.0 + gRnd.x * 15.0));
        float hex2 = abs(sin((p.x * cos(a120) + p.y * sin(a120)) * 150.0 + gRnd.y * 15.0));
        float lavesPlate = smoothstep(0.22, 0.86, min(hex1, hex2));
        vec3 colLaves = mix(vec3(0.46, 0.34, 0.66), vec3(0.95, 0.86, 1.00), lavesPlate);

        // Disordered BCC alpha-Fe / beta-Ti matrix
        vec3 colBcc = mix(vec3(0.48, 0.50, 0.54), vec3(0.72, 0.75, 0.80), 0.5 + 0.5 * sin(uG * 90.0 + gRnd.z * 7.0));

        // C14 Laves decorates grain boundaries & eutectic pockets
        float lavesRegion = smoothstep(0.02, 0.16 + f_laves * 0.45, 0.35 - edgeDist + f_laves * 0.35);
        float wSum = max(f_b2 + f_bcc + f_laves, 1e-4);
        vec3 baseMatrix = (f_b2 * colB2 + f_bcc * colBcc + f_laves * colLaves) / wSum;
        col = mix(baseMatrix, colLaves, clamp(lavesRegion * f_laves * 1.35, 0.0, 0.92));

        // Crisp etched intermetallic grain boundaries
        col = mix(col, vec3(0.06, 0.07, 0.11), grainBoundary * 0.80);

        // Brittle Rice-Thomson transgranular cleavage crack across C14 Laves & B2 grains!
        if (damage > 0.18) {
            float cleaveLine = 1.0 - smoothstep(0.008, 0.036, abs(p.x + 0.12 * sin(p.y * 11.0 + 0.6)));
            float crackMask = max(grainBoundary * 0.85, cleaveLine) * smoothstep(0.18, 0.62, damage);
            col = mix(col, vec3(0.02, 0.01, 0.02), crackMask);
            col += vec3(0.60, 0.14, 0.08) * cleaveLine * smoothstep(0.22, 0.72, damage) * 0.25;
        }
    } else if (isBell) {
        // === BENCH 2: Cu-Sn Bronze 100 um Metallograph (alpha-CuSn dendrites + bright delta Cu41Sn11 network) ===
        float f_delta  = clamp(U.cursorMicro0.z, 0.0, 1.0);
        float f_liq    = clamp(U.cursorMicro0.y, 0.0, 1.0);
        float porosity = clamp(U.bellMeta.z, 0.0, 1.0);

        // Dendritic primary & secondary arms inside each bronze grain
        float trunk = abs(sin(uG * 24.0 + gRnd.x * 12.0));
        float arm   = abs(sin(vG * 46.0 + sin(uG * 18.0) * 1.4 + gRnd.y * 9.0));
        float dendCore = smoothstep(0.12, 0.78, 0.55 * trunk + 0.45 * arm);

        // Warm copper-gold alpha-CuSn solid solution dendrites (with subtle coring tint)
        vec3 colAlphaCore = mix(vec3(0.76, 0.43, 0.22), vec3(0.92, 0.66, 0.36), dendCore * (0.75 + 0.25 * gRnd.z));

        // Bright silvery-blue interdendritic (alpha + delta) Cu41Sn11 eutectoid network
        float interDend = 1.0 - smoothstep(0.03, 0.14 + f_delta * 0.42, edgeDist * 0.75 + dendCore * 0.38);
        float eutecSpeck = 0.80 + 0.20 * sin(uG * 145.0) * cos(vG * 145.0);
        vec3 colDelta = vec3(0.80, 0.90, 0.97) * eutecSpeck;

        float deltaCov = clamp(interDend * smoothstep(0.02, 0.18, f_delta), 0.0, 1.0);
        col = mix(colAlphaCore, colDelta, deltaCov);

        // Molten bronze pockets if still above solidus
        if (f_liq > 0.05) {
            col = mix(col, vec3(1.0, 0.72, 0.28), f_liq * (0.4 + 0.6 * (1.0 - dendCore)));
        }

        // Dark etched grain boundaries + gas porosity voids
        col = mix(col, vec3(0.12, 0.09, 0.07), grainBoundary * 0.65);
        if (porosity > 0.015) {
            float poreField = sin(p.x * 38.0 + gRnd.x * 6.0) * cos(p.y * 38.0 + gRnd.y * 6.0);
            float poreMask = smoothstep(0.92 - porosity * 2.4, 0.96 - porosity * 2.0, poreField);
            col = mix(col, vec3(0.02, 0.02, 0.025), poreMask * 0.95);
        }
        // Brittle delta cleavage crack
        if (damage > 0.20) {
            float crackPath = max(grainBoundary, deltaCov * 0.75);
            col = mix(col, vec3(0.02, 0.0, 0.0), crackPath * smoothstep(0.20, 0.65, damage));
        }
    } else {
        // === BENCH 1: Fe-C Steel 100 um Metallograph ===
        // Pearlite lamellar cementite/ferrite colony striping
        float pearlStripe = 0.5 + 0.5 * sin(uG * 135.0 + gRnd.y * 12.0 + sin(vG * 22.0) * 0.6);
        vec3 colPearl = mix(vec3(0.46, 0.38, 0.28), vec3(0.84, 0.78, 0.68), pearlStripe);

        // Austenite equiaxed polygonal grains with annealing twin bands
        float twin = step(0.62, fract(uG * 18.0 + gRnd.z * 5.0));
        vec3 colAust = mix(vec3(0.76, 0.44, 0.32), vec3(0.92, 0.62, 0.44), twin * 0.6 + gRnd.y * 0.4);

        // Martensite acicular snapping lath packets (3 packet orientations inside prior austenite grain)
        float a1 = grainAngle + 0.52;
        float a2 = grainAngle - 0.52;
        float lath1 = abs(sin((p.x * cos(a1) + p.y * sin(a1)) * 185.0 + gRnd.x * 20.0));
        float lath2 = abs(sin((p.x * cos(a2) + p.y * sin(a2)) * 165.0 + gRnd.y * 20.0));
        float packetMask = step(0.0, sin(uG * 28.0 + gRnd.z * 9.0));
        float lathSignal = mix(lath1, lath2, packetMask);
        float needle = smoothstep(0.18, 0.88, lathSignal);
        vec3 colMart = mix(vec3(0.14, 0.24, 0.36), vec3(0.78, 0.90, 0.98), needle);

        float wSum = max(f_aust + f_mart + f_pearl, 1e-4);
        col = (f_aust * colAust + f_mart * colMart + f_pearl * colPearl) / wSum;

        // Dislocation slip bands proportional to ln_rho_disl (typically 25..35)
        float slipStrength = clamp((ln_rho - 26.0) / 8.0, 0.0, 1.0);
        float slip = 1.0 - smoothstep(0.02, 0.10, abs(fract(vG * 42.0 + gRnd.z) - 0.5));
        col = mix(col, col * 0.55, slip * slipStrength * 0.65);

        // Dark nital-etched grain boundaries
        col = mix(col, vec3(0.06, 0.07, 0.09), grainBoundary * 0.82);

        // Intergranular cleavage micro-crack when damaged
        if (damage > 0.25) {
            col = mix(col, vec3(0.02, 0.0, 0.0), grainBoundary * smoothstep(0.25, 0.75, damage));
        }
    }

    // Optical metallograph vignette & subtle blackbody warmth
    col += planckBlackbody(T_K) * 0.14;
    col *= 1.0 - 0.18 * dot(p, p);
    return linearToSrgb(acesToneMap(col));
}

// -----------------------------------------------------------------------------
// Mode 2: 5 nm True 3D Raymarched Bravais Crystal Lattice (FCC / BCC / BCT + C)
// -----------------------------------------------------------------------------
vec3 renderAtomicLattice(vec2 p) {
    float x_alloy = clamp(U.cursorMicro0.x, 0.0, 1.5);
    float f_aust  = clamp(U.cursorMicro0.y, 0.0, 1.0);
    float f_mart  = clamp(U.cursorMicro0.z, 0.0, 1.0);
    float T_K     = clamp(U.cursorMicro1.z, 250.0, 1600.0);
    float cOverA  = clamp(U.cursorStrain2.w, 1.0, 1.18);
    float t       = U.camPosTime.w;

    // Smooth camera orbit around the 3D crystal unit-cell cluster
    float yaw   = 0.55 + t * 0.42;
    float pitch = 0.36;
    float cy = cos(yaw), sy = sin(yaw);
    float cp = cos(pitch), sp = sin(pitch);
    vec3 ro = vec3(sy * cp, sp, cy * cp) * 5.2;
    vec3 fwd = normalize(-ro);
    vec3 right = normalize(cross(fwd, vec3(0.0, 1.0, 0.0)));
    vec3 up = cross(right, fwd);
    vec3 rd = normalize(fwd * 2.15 + right * p.x + up * p.y);

    // Real 3x3 elastic strain distortion H + BCT c/a Bain tetragonality
    mat3 Hclamped = mat3(
        clamp(U.cursorStrain0.xyz * 8.0, vec3(-0.22), vec3(0.22)),
        clamp(U.cursorStrain1.xyz * 8.0, vec3(-0.22), vec3(0.22)),
        clamp(U.cursorStrain2.xyz * 8.0, vec3(-0.22), vec3(0.22))
    );
    mat3 bctScale = mat3(
        1.0 / sqrt(cOverA), 0.0, 0.0,
        0.0, cOverA, 0.0,
        0.0, 0.0, 1.0 / sqrt(cOverA)
    );
    mat3 latticeXform = (mat3(1.0) + Hclamped) * bctScale;

    // Thermal Debye-Waller vibration amplitude proportional to sqrt(T)
    float jitterAmp = 0.042 * sqrt(T_K / 300.0);
    int benchMode = int(U.bellMeta.x + 0.5);
    int alloyId   = (benchMode == 0) ? 0 : ((benchMode == 1) ? 1 : int(U.bellMeta.y + 0.5));
    bool isBell   = (alloyId == 1);
    bool isFeTi   = (alloyId == 2);
    float snFrac  = isBell ? clamp((benchMode == 1 ? U.bellMeta.y : 20.0) / 100.0, 0.0, 0.35) : 0.0;
    float f_laves = isFeTi ? clamp(U.cursorMicro0.w, 0.0, 1.0) : 0.0;
    bool isFCC    = isBell || (!isFeTi && f_aust > 0.5);

    // Analytic ray-sphere intersection over a crisp 3D Bravais cluster:
    //   Fe-C  (0): BCC/BCT/FCC Fe corners + body/face centers + amber interstitial C
    //   Cu-Sn (1): FCC Cu corners + face centers with larger silvery-cyan substitutional Sn
    //   Fe-Ti (2): Ordered B2 CsCl superlattice (Fe corners + larger gleaming Ti body centers)
    //              + hexagonal C14 Fe2Ti Laves kagome coordination clusters when f_laves > 0.12!
    float bestT = 1e9;
    vec3 bestN = vec3(0.0, 1.0, 0.0);
    int bestType = 0; // 0=Fe/Cu corner, 1=Fe/Cu interior, 2=C interstitial, 3=Sn, 4=Ti B2 center, 5=C14 Laves Fe2Ti

    const float rFe = 0.24;
    const float rC  = 0.14;
    const float rSn = 0.285;
    const float rTi = 0.295; // Titanium atomic radius (147 pm) > Iron (126 pm) -> iconic B2 CsCl contrast!
    const float rLav = 0.195;

    // Loop over [-1, 0, 1] corner sites (27 atoms)
    for (int iz = -1; iz <= 1; ++iz) {
        for (int iy = -1; iy <= 1; ++iy) {
            for (int ix = -1; ix <= 1; ++ix) {
                vec3 site = vec3(float(ix), float(iy), float(iz));
                vec3 ph = hash33(site + 11.3) * 6.28318;
                vec3 vib = vec3(sin(t * 17.0 + ph.x), cos(t * 19.0 + ph.y), sin(t * 21.0 + ph.z)) * jitterAmp;
                bool isSnSite = isBell && (hash31(site + vec3(7.1, 13.7, 3.3)) < snFrac * 1.15);
                float radAtom = isSnSite ? rSn : (isFeTi ? 0.225 : rFe);
                vec3 center = latticeXform * (site * 1.15) + vib;

                vec3 oc = ro - center;
                float b = dot(oc, rd);
                float c = dot(oc, oc) - radAtom * radAtom;
                float disc = b * b - c;
                if (disc > 0.0) {
                    float hitT = -b - sqrt(disc);
                    if (hitT > 0.1 && hitT < bestT) {
                        bestT = hitT;
                        bestN = normalize((ro + rd * hitT) - center);
                        bestType = isSnSite ? 3 : 0;
                    }
                }
            }
        }
    }

    // Center sites: BCC/BCT/B2 CsCl body-centered (8 sites) vs FCC face-centered (6 sites)
    if (!isFCC) {
        for (int iz = 0; iz <= 1; ++iz) {
            for (int iy = 0; iy <= 1; ++iy) {
                for (int ix = 0; ix <= 1; ++ix) {
                    vec3 site = (vec3(float(ix), float(iy), float(iz)) - 0.5) * 1.15;
                    vec3 ph = hash33(site + 31.7) * 6.28318;
                    vec3 vib = vec3(cos(t * 18.0 + ph.x), sin(t * 22.0 + ph.y), cos(t * 16.0 + ph.z)) * jitterAmp;
                    vec3 center = latticeXform * site + vib;
                    float radMid = isFeTi ? rTi : rFe;

                    vec3 oc = ro - center;
                    float b = dot(oc, rd);
                    float c = dot(oc, oc) - radMid * radMid;
                    float disc = b * b - c;
                    if (disc > 0.0) {
                        float hitT = -b - sqrt(disc);
                        if (hitT > 0.1 && hitT < bestT) {
                            bestT = hitT;
                            bestN = normalize((ro + rd * hitT) - center);
                            bestType = isFeTi ? 4 : 1;
                        }
                    }
                }
            }
        }

        // Hexagonal C14 Fe2Ti Laves kagome basal ring (6 coordinated Fe sites around c-axis) when f_laves > 0.12
        if (isFeTi && f_laves > 0.12) {
            for (int k = 0; k < 6; ++k) {
                float ang = float(k) * 1.04719755 + 0.52359877;
                vec3 site = vec3(cos(ang) * 0.72, ((k & 1) == 0 ? 0.34 : -0.34), sin(ang) * 0.72);
                vec3 ph = hash33(site + 59.4) * 6.28318;
                vec3 vib = vec3(sin(t * 21.0 + ph.x), cos(t * 20.0 + ph.y), sin(t * 23.0 + ph.z)) * jitterAmp;
                vec3 center = latticeXform * site + vib;
                vec3 oc = ro - center;
                float b = dot(oc, rd);
                float c = dot(oc, oc) - rLav * rLav;
                float disc = b * b - c;
                if (disc > 0.0) {
                    float hitT = -b - sqrt(disc);
                    if (hitT > 0.1 && hitT < bestT) {
                        bestT = hitT;
                        bestN = normalize((ro + rd * hitT) - center);
                        bestType = 5;
                    }
                }
            }
        }
    } else {
        // FCC face centers of the central unit cells
        const vec3 faces[6] = vec3[6](
            vec3( 0.5, 0.5, 0.0), vec3(-0.5, 0.5, 0.0),
            vec3( 0.5, 0.0, 0.5), vec3(-0.5, 0.0, 0.5),
            vec3( 0.0, 0.5, 0.5), vec3( 0.0,-0.5, 0.5)
        );
        for (int i = 0; i < 6; ++i) {
            vec3 site = faces[i] * 1.15;
            vec3 ph = hash33(site + 47.1) * 6.28318;
            vec3 vib = vec3(sin(t * 20.0 + ph.x), cos(t * 18.0 + ph.y), sin(t * 19.0 + ph.z)) * jitterAmp;
            bool isSnSite = isBell && (hash31(faces[i] * 5.0 + vec3(2.3, 9.1, 4.7)) < snFrac * 1.35);
            float radAtom = isSnSite ? rSn : rFe;
            vec3 center = latticeXform * site + vib;
            vec3 oc = ro - center;
            float b = dot(oc, rd);
            float c = dot(oc, oc) - radAtom * radAtom;
            float disc = b * b - c;
            if (disc > 0.0) {
                float hitT = -b - sqrt(disc);
                if (hitT > 0.1 && hitT < bestT) {
                    bestT = hitT;
                    bestN = normalize((ro + rd * hitT) - center);
                    bestType = isSnSite ? 3 : 1;
                }
            }
        }
    }

    // Interstitial Carbon atoms on octahedral c-axis sites (Fe-C only!)
    if (alloyId == 0 && x_alloy > 0.05) {
        const vec3 cSites[4] = vec3[4](
            vec3(0.0, 0.575, 0.0),
            vec3(0.0, -0.575, 0.0),
            vec3(0.575, 0.0, 0.575),
            vec3(-0.575, 0.0, -0.575)
        );
        int nC = (f_mart > 0.25 || isFCC) ? 4 : 2;
        for (int i = 0; i < nC; ++i) {
            vec3 ph = hash33(cSites[i] + 73.2) * 6.28318;
            vec3 vib = vec3(sin(t * 26.0 + ph.x), cos(t * 24.0 + ph.y), sin(t * 28.0 + ph.z)) * (jitterAmp * 1.35);
            vec3 center = latticeXform * cSites[i] + vib;
            vec3 oc = ro - center;
            float b = dot(oc, rd);
            float c = dot(oc, oc) - rC * rC;
            float disc = b * b - c;
            if (disc > 0.0) {
                float hitT = -b - sqrt(disc);
                if (hitT > 0.1 && hitT < bestT) {
                    bestT = hitT;
                    bestN = normalize((ro + rd * hitT) - center);
                    bestType = 2;
                }
            }
        }
    }

    // Deep scientific obsidian-navy background with faint unit-cell reticle
    vec3 bg = mix(vec3(0.05, 0.08, 0.13), vec3(0.02, 0.03, 0.06), clamp(dot(p, p), 0.0, 1.0));
    float grid = smoothstep(0.02, 0.0, abs(fract(p.x * 5.0 + 0.5) - 0.5))
               + smoothstep(0.02, 0.0, abs(fract(p.y * 5.0 + 0.5) - 0.5));
    bg += vec3(0.04, 0.09, 0.14) * clamp(grid, 0.0, 1.0) * 0.35;

    if (bestT < 1e8) {
        vec3 L1 = normalize(vec3(0.65, 0.85, 0.55));
        vec3 L2 = normalize(vec3(-0.7, -0.2, 0.6));
        float d1 = max(dot(bestN, L1), 0.0);
        float d2 = max(dot(bestN, L2), 0.0);
        float spec = pow(max(dot(bestN, normalize(L1 - rd)), 0.0), 48.0);
        float rim  = pow(1.0 - max(dot(bestN, -rd), 0.0), 3.0);

        vec3 atomCol;
        if (bestType == 4) {
            // Ordered B2 CsCl Titanium (Ti) body-center superlattice atom: luminous titanium violet-gold
            atomCol = vec3(0.76, 0.58, 0.98);
        } else if (bestType == 5) {
            // Hexagonal C14 Fe2Ti Laves kagome atom: gleaming cyan-aquamarine intermetallic
            atomCol = vec3(0.38, 0.90, 0.96);
        } else if (isFeTi) {
            // Ordered B2 CsCl Iron (Fe) corner atom: crisp platinum-steel blue-silver
            atomCol = vec3(0.72, 0.80, 0.90);
        } else if (bestType == 3) {
            // Substitutional Tin (Sn) in Cu-Sn FCC lattice: gleaming bright silver-cyan
            atomCol = vec3(0.76, 0.88, 0.98);
        } else if (isBell) {
            // FCC Copper (Cu) lattice atoms: warm burnished metallic copper
            atomCol = (bestType == 0) ? vec3(0.88, 0.46, 0.25) : vec3(0.95, 0.58, 0.34);
        } else if (bestType == 2) {
            // Interstitial Carbon: glowing amber-gold
            atomCol = vec3(1.00, 0.68, 0.16);
        } else if (isFCC) {
            // FCC Austenite Fe: warm coral-silver
            atomCol = (bestType == 0) ? vec3(0.88, 0.52, 0.42) : vec3(0.96, 0.68, 0.54);
        } else if (f_mart > 0.35) {
            // BCT Martensite Fe: crisp icy cobalt-silver
            atomCol = (bestType == 0) ? vec3(0.56, 0.78, 0.96) : vec3(0.74, 0.90, 1.00);
        } else {
            // BCC Ferrite/Pearlite Fe: polished steel-silver
            atomCol = (bestType == 0) ? vec3(0.72, 0.74, 0.78) : vec3(0.86, 0.82, 0.74);
        }

        float depthFade = clamp(1.0 - (bestT - 3.0) * 0.14, 0.42, 1.0);
        vec3 shaded = atomCol * (0.24 + 0.76 * d1 + 0.22 * d2) + vec3(spec * 0.85) + vec3(0.45, 0.68, 0.95) * rim * 0.35;
        if (bestType == 2) shaded += vec3(0.45, 0.22, 0.02);
        if (bestType == 3) shaded += vec3(0.10, 0.16, 0.22);
        if (bestType == 4) shaded += vec3(0.14, 0.08, 0.24);
        if (bestType == 5) shaded += vec3(0.06, 0.22, 0.24);
        shaded *= depthFade;
        return linearToSrgb(acesToneMap(shaded));
    }

    return linearToSrgb(acesToneMap(bg));
}

// Draw a circular brass-rimmed loupe lens at pixel center `centerPx` with radius `radPx`
vec4 drawLoupeDisk(vec2 fragPx, vec2 centerPx, float radPx, bool isAtomic) {
    vec2 dPx = fragPx - centerPx;
    float rPx = length(dPx);
    float rimW = 7.0;
    float outerR = radPx + rimW;
    if (rPx > outerR + 6.0) return vec4(0.0);

    // Soft drop shadow outside brass bezel
    if (rPx > outerR) {
        float sh = exp(-(rPx - outerR) * 0.45) * 0.42;
        return vec4(0.02, 0.02, 0.03, sh);
    }

    // Metallic brushed brass bezel ring
    if (rPx > radPx) {
        float tRing = (rPx - radPx) / rimW;
        float bevel = sin(tRing * 3.14159265);
        vec2 n2 = dPx / max(rPx, 1e-4);
        float glint = 0.55 + 0.45 * dot(n2, normalize(vec2(-0.6, -0.8)));
        vec3 brass = mix(vec3(0.36, 0.25, 0.11), vec3(0.95, 0.78, 0.42), bevel * glint);
        return vec4(brass, 1.0);
    }

    vec2 p = dPx / radPx; // normalized [-1, 1] inside lens
    vec3 lensCol = isAtomic ? renderAtomicLattice(p) : renderMetallograph(p);

    // Subtle glass specular arc + hair-thin micrometer crosshair
    float crossHair = (1.0 - smoothstep(0.0, 0.009, abs(p.x))) * step(0.15, abs(p.y)) * step(abs(p.y), 0.35)
                    + (1.0 - smoothstep(0.0, 0.009, abs(p.y))) * step(0.15, abs(p.x)) * step(abs(p.x), 0.35);
    lensCol = mix(lensCol, vec3(0.95, 0.92, 0.78), clamp(crossHair, 0.0, 1.0) * 0.35);
    float glassArc = smoothstep(0.75, 0.96, dot(p, normalize(vec2(-0.55, -0.78)))) * (1.0 - smoothstep(0.86, 0.99, length(p)));
    lensCol += vec3(0.18, 0.20, 0.22) * glassArc;

    // Anti-aliased inner rim
    float innerEdge = smoothstep(radPx, radPx - 1.5, rPx);
    return vec4(lensCol, innerEdge);
}

void main() {
    int mode = int(U.viewportParams.z + 0.5);
    if (mode <= 0) discard;

    vec2 vp = U.viewportParams.xy;
    vec2 fragPx = vUv * vp;
    float radPx = U.loupeCenterRad.z;
    vec2 c1 = vec2(U.loupeCenterRad.x * vp.x, U.loupeCenterRad.y * vp.y);
    vec2 c2 = vec2(U.loupeCenterRad.w * vp.x, U.loupeCenterRad.y * vp.y);

    vec4 col = vec4(0.0);
    if (mode == 1) {
        col = drawLoupeDisk(fragPx, c1, radPx, false);
    } else if (mode == 2) {
        col = drawLoupeDisk(fragPx, c1, radPx, true);
    } else {
        // Dual mode: left = 100 um Metallograph, right = 5 nm 3D Bravais Lattice
        vec4 a = drawLoupeDisk(fragPx, c1, radPx, false);
        vec4 b = drawLoupeDisk(fragPx, c2, radPx, true);
        col = (b.a > a.a) ? b : a;
    }

    if (col.a < 0.005) discard;
    outColor = col;
}
