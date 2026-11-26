#version 450
// Fullscreen triangle for circular brass-rimmed 3D Metallograph & Atomic Crystal Loupe
layout(location = 0) out vec2 vUv;

void main() {
    vec2 pos[3] = vec2[3](
        vec2(-1.0, -1.0),
        vec2( 3.0, -1.0),
        vec2(-1.0,  3.0)
    );
    vUv = pos[gl_VertexIndex] * 0.5 + 0.5;
    gl_Position = vec4(pos[gl_VertexIndex], 0.0, 1.0);
}
