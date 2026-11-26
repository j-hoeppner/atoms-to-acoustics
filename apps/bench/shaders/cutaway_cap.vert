#version 450
#include "bench_common.glsl"

layout(location = 0) in vec4 inPosMat;    // xyz = world pos on cutaway plane, w = rimDist
layout(location = 1) in vec4 inNrmStress; // xyz = plane normal, w = stress_MPa
layout(location = 2) in vec4 inX0Grain;   // xyz = X0 [m], w = ln_d_um
layout(location = 3) in vec4 inPhys0;     // x = T_K, y = f_mart, z = f_pearl, w = f_aust
layout(location = 4) in vec4 inPhys1;     // x = oxide_nm, y = clay_mask, z = damage, w = depthFromSurface

layout(location = 0) out vec3 vWorldPos;
layout(location = 1) out vec3 vNormal;
layout(location = 2) out vec3 vX0;
layout(location = 3) out vec4 vPhys0;
layout(location = 4) out vec4 vPhys1;
layout(location = 5) out vec4 vExtra;     // x = rimDist, y = stress_MPa, z = ln_d_um, w = 0

void main() {
    vWorldPos = inPosMat.xyz;
    vNormal   = inNrmStress.xyz;
    vX0       = inX0Grain.xyz;
    vPhys0    = inPhys0;
    vPhys1    = inPhys1;
    vExtra    = vec4(inPosMat.w, inNrmStress.w, inX0Grain.w, 0.0);
    gl_Position = U.viewProj * vec4(inPosMat.xyz, 1.0);
}
