#version 450
#include "bench_common.glsl"

layout(location = 0) in vec4 inPosKind;   // xyz = world pos, w = kind (0=glass, 1=liquid, 2=steam, 3=ember)
layout(location = 1) in vec4 inNrmAlpha;  // xyz = normal or local uv.xy + radius, w = alpha
layout(location = 2) in vec4 inColorTemp; // rgb = base tint, w = T_K

layout(location = 0) out vec3 vWorldPos;
layout(location = 1) out vec4 vNrmAlpha;
layout(location = 2) out vec4 vColorTemp;
layout(location = 3) out float vKind;

void main() {
    vWorldPos  = inPosKind.xyz;
    vNrmAlpha  = inNrmAlpha;
    vColorTemp = inColorTemp;
    vKind      = inPosKind.w;
    gl_Position = U.viewProj * vec4(inPosKind.xyz, 1.0);
}
