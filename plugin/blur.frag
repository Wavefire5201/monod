#version 300 es
// Dual Kawase blur, one pass. down = 1: 5 taps into a half-size target; down = 0: 8 taps into a double-size one.
// Textures are allocated in size buckets, so only [0, srcMax] of the source holds the image.
precision highp float;

in vec2 v_texcoord;
layout(location = 0) out vec4 fragColor;

uniform sampler2D tex;
uniform vec2 texel;    // 1 / allocated source size
uniform vec2 srcMax;   // used part of the source, in UV
uniform float down;

vec4 s(vec2 uv) { return texture(tex, clamp(uv, texel * 0.5, srcMax - texel * 0.5)); }

void main() {
    vec2 uv = v_texcoord * srcMax;
    vec2 o = texel;
    if (down > 0.5) {
        fragColor = (s(uv) * 4.0 + s(uv - o) + s(uv + o) + s(uv + vec2(o.x, -o.y)) + s(uv - vec2(o.x, -o.y))) / 8.0;
    } else {
        fragColor = (s(uv + vec2(-o.x * 2.0, 0.0)) + s(uv + vec2(-o.x, o.y)) * 2.0 + s(uv + vec2(0.0, o.y * 2.0)) + s(uv + vec2(o.x, o.y)) * 2.0
                   + s(uv + vec2(o.x * 2.0, 0.0)) + s(uv + vec2(o.x, -o.y)) * 2.0 + s(uv + vec2(0.0, -o.y * 2.0)) + s(uv + vec2(-o.x, -o.y)) * 2.0) / 12.0;
    }
}
