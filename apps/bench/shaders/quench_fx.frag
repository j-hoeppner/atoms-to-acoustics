#version 450
#include "bench_common.glsl"

layout(location = 0) in vec3 vWorldPos;
layout(location = 1) in vec4 vNrmAlpha;
layout(location = 2) in vec4 vColorTemp;
layout(location = 3) in float vKind;

layout(location = 0) out vec4 outColor;

void main() {
    int kind = int(vKind + 0.5);
    vec3 V = normalize(U.camPosTime.xyz - vWorldPos);
    vec3 L = normalize(U.sunDirIntensity.xyz);
    float t = U.camPosTime.w;

    if (kind == 0) {
        // Glass walls of quench tank (clean Fresnel specular + subtle edge tint)
        vec3 N = normalize(vNrmAlpha.xyz);
        if (!gl_FrontFacing) N = -N;
        float ndotv = max(dot(N, V), 0.0);
        float fresnel = pow(1.0 - ndotv, 3.2);
        float spec = pow(max(dot(N, normalize(L + V)), 0.0), 96.0);
        vec3 glassCol = mix(vec3(0.76, 0.88, 0.92), vec3(0.98, 1.0, 1.0), fresnel) + vec3(spec * 1.4);
        float alpha = clamp(vNrmAlpha.w + fresnel * 0.42 + spec * 0.45, 0.08, 0.72);
        outColor = vec4(linearToSrgb(acesToneMap(glassCol)), alpha);
    } else if (kind == 1) {
        // Water (0) or Oil (1) quench bath volume & animated meniscus
        vec3 N = normalize(vNrmAlpha.xyz);
        if (!gl_FrontFacing) N = -N;
        float wave = sin(vWorldPos.x * 55.0 + t * 4.2) * cos(vWorldPos.z * 62.0 - t * 3.6);
        N = normalize(N + vec3(wave * 0.05, 0.0, -wave * 0.05));
        float ndotv = max(dot(N, V), 0.0);
        float fresnel = pow(1.0 - ndotv, 3.0);
        float spec = pow(max(dot(N, normalize(L + V)), 0.0), 72.0);
        bool isOil = (U.tankBoundsMax.w > 0.5);
        vec3 absorbCol = isOil ? vec3(0.46, 0.25, 0.06) : vec3(0.10, 0.48, 0.68);
        vec3 surfCol   = isOil ? vec3(0.72, 0.48, 0.16) : vec3(0.45, 0.82, 0.96);
        // Subtle warm glow scattered inside bath from glowing blade
        float glowDist = length(U.glowPosPower.xyz - vWorldPos);
        vec3 causticGlow = vec3(1.0, 0.46, 0.14) * (U.glowPosPower.w / (1.0 + 45.0 * glowDist * glowDist));
        vec3 col = mix(absorbCol, surfCol, fresnel) + vec3(spec * 0.95) + causticGlow * 0.45;
        float alpha = clamp(vNrmAlpha.w + fresnel * 0.28, 0.25, 0.86);
        outColor = vec4(linearToSrgb(acesToneMap(col)), alpha);
    } else if (kind == 2) {
        // Volumetric Leidenfrost steam bubble / vapor puff billboard
        vec2 uv = vNrmAlpha.xy; // in [-1, 1]
        float r2 = dot(uv, uv);
        if (r2 > 1.0) discard;
        float soft = pow(1.0 - r2, 1.65);
        float wisp = 0.75 + 0.25 * sin(uv.x * 5.0 + t * 5.0) * cos(uv.y * 5.0 - t * 4.0);
        vec3 steamCol = mix(vec3(0.84, 0.90, 0.95), vec3(1.0, 0.99, 0.98), soft);
        // Warm glow transmitted through vapor near hot blade
        steamCol += vec3(0.32, 0.14, 0.05) * clamp((vColorTemp.w - 600.0) / 600.0, 0.0, 1.0);
        float alpha = soft * wisp * vNrmAlpha.w;
        outColor = vec4(linearToSrgb(acesToneMap(steamCol)), alpha);
    } else {
        // Hearth ember / quench spark
        vec2 uv = vNrmAlpha.xy;
        float r2 = dot(uv, uv);
        if (r2 > 1.0) discard;
        float core = exp(-r2 * 4.2);
        vec3 glow = planckBlackbody(max(vColorTemp.w, 1050.0)) * core * 1.4;
        outColor = vec4(linearToSrgb(acesToneMap(glow)), core * vNrmAlpha.w);
    }
}
