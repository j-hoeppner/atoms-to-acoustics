#version 450
#include "bench_common.glsl"

// Locked 64 B GPU Surface Nets Vertex Input (engine::SurfaceVertex)
layout(location = 0) in vec4 inPosFiber;  // xyz = SimEngine grid world pos [m], w = fiber_s [0..1]
layout(location = 1) in vec4 inNormalDmg; // xyz = smooth outward normal,        w = damage_D [0..1]
layout(location = 2) in vec4 inAttr0;     // (T_K, f_2 [mart/delta/bcc], f_3 [pearl/alpha/laves], oxide_nm)
layout(location = 3) in vec4 inAttr1;     // (X0.x, X0.y, X0.z, f_1 [aust/liq/b2])

layout(location = 0) out vec3 vWorldPos;
layout(location = 1) out vec3 vNormal;
layout(location = 2) out vec3 vX0;
layout(location = 3) out vec4 vAttr0;     // (T_K, f_2, f_3, oxide_nm)
layout(location = 4) out vec4 vAttr1;     // (fiber_s, damage_D, f_1, modalAmp)

void main() {
    // Transform SimEngine domain coords into Crucible workbench world space:
    //   U.tankBoundsMin.xyz = world offset [m]
    //   U.tankBoundsMax.x   = uniform scale (1.0 = exact SI metres)
    //   U.tankBoundsMax.y   = live 3D modal strike visual amplitude
    //   U.tankBoundsMax.z   = live 3D modal strike oscillation phase
    float scale = (U.tankBoundsMax.x > 0.01) ? U.tankBoundsMax.x : 1.0;
    vec3 worldPos = inPosFiber.xyz * scale + U.tankBoundsMin.xyz;

    // Subtle live 3D standing-wave modal shimmer when struck (Space / click)
    float vibAmp = U.tankBoundsMax.y;
    float vibPhase = U.tankBoundsMax.z;
    float modalGlow = 0.0;
    if (vibAmp > 1e-4) {
        float wave = sin(worldPos.x * 42.0) * cos(worldPos.z * 28.0);
        float disp = vibAmp * 0.0018 * wave * sin(vibPhase);
        worldPos += normalize(inNormalDmg.xyz + vec3(0.0, 1e-5, 0.0)) * disp;
        modalGlow = abs(wave) * vibAmp;
    }

    vWorldPos = worldPos;
    vNormal   = inNormalDmg.xyz;
    vX0       = inAttr1.xyz;
    vAttr0    = inAttr0;
    vAttr1    = vec4(inPosFiber.w, inNormalDmg.w, inAttr1.w, modalGlow);
    gl_Position = U.viewProj * vec4(worldPos, 1.0);
}
