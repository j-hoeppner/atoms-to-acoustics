#version 450
#include "bench_common.glsl"

layout(location = 0) in vec4 inPosUv;   // xy = pixel pos, zw = uv (or local [0..1] for CCT card)
layout(location = 1) in vec4 inColor;   // rgba tint
layout(location = 2) in float inMode;   // 0=solid rect/line, 1=font glyph, 2=CCT mini-diagram

layout(location = 0) out vec2 vUv;
layout(location = 1) out vec4 vColor;
layout(location = 2) out float vMode;

void main() {
    vec2 vp = max(U.viewportParams.xy, vec2(1.0));
    vec2 ndc = (inPosUv.xy / vp) * 2.0 - 1.0;
    vUv    = inPosUv.zw;
    vColor = inColor;
    vMode  = inMode;
    gl_Position = vec4(ndc, 0.0, 1.0);
}
