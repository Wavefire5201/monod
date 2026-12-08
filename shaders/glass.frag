#version 440
// Liquid glass: a rounded rect gooey-merged with two droplets, refracting a
// snapshot of the screen behind it. Coordinates are screen pixels.

layout(location = 0) in vec2 qt_TexCoord0;
layout(location = 0) out vec4 fragColor;

layout(std140, binding = 0) uniform buf {
    mat4 qt_Matrix;
    float qt_Opacity;
    vec2 itemSize;
    vec2 origin;
    vec2 screenSize;
    vec4 rect;        // cx, cy, half w, half h
    float radius;
    float cornerN;    // 2 = circle corners, >2 = continuous (squircle) corners
    vec4 drop1;       // cx, cy, r
    vec4 drop2;
    float goo;        // smooth-union radius
    float bezel;      // lens rim width
    float refraction;
    float darken;     // 0 = clear droplet, 1 = legible dark glass
    float glow;       // voice glow amount
    float glowPhase;
    float sweep;      // light sweep position across the bubble, ~-1.6..1.6
    float flash;
    vec4 ripple;      // cx, cy, radius, amount
    float shadow;
    float hasBackdrop;
    float core;       // colored light inside the orb
};
layout(binding = 1) uniform sampler2D sharpTex;
layout(binding = 2) uniform sampler2D blurTex;

float lenN(vec2 v, float n) {
    v = max(v, vec2(0.0));
    return pow(pow(v.x, n) + pow(v.y, n), 1.0 / n);
}

float sdRect(vec2 p, vec2 b, float r, float n) {
    r = min(r, min(b.x, b.y));
    vec2 q = abs(p) - b + r;
    return lenN(q, n) + min(max(q.x, q.y), 0.0) - r;
}

float smin(float a, float b, float k) {
    if (k <= 0.0)
        return min(a, b);
    float h = max(k - abs(a - b), 0.0) / k;
    return min(a, b) - h * h * k * 0.25;
}

float scene(vec2 p) {
    float d = sdRect(p - rect.xy, rect.zw, radius, cornerN);
    if (drop1.z > 0.05)
        d = smin(d, length(p - drop1.xy) - drop1.z, goo);
    if (drop2.z > 0.05)
        d = smin(d, length(p - drop2.xy) - drop2.z, goo * 0.75);
    return d;
}

// Apple-Intelligence-like hues, cycled around the rim.
vec3 hue(float x) {
    const vec3 c0 = vec3(0.74, 0.51, 0.95);
    const vec3 c1 = vec3(0.96, 0.73, 0.92);
    const vec3 c2 = vec3(0.55, 0.62, 1.00);
    const vec3 c3 = vec3(1.00, 0.40, 0.47);
    const vec3 c4 = vec3(1.00, 0.73, 0.44);
    float f = fract(x) * 5.0;
    float i = floor(f);
    float t = smoothstep(0.0, 1.0, f - i);
    vec3 a = i < 1.0 ? c0 : i < 2.0 ? c1 : i < 3.0 ? c2 : i < 4.0 ? c3 : c4;
    vec3 b = i < 1.0 ? c1 : i < 2.0 ? c2 : i < 3.0 ? c3 : i < 4.0 ? c4 : c0;
    return mix(a, b, t);
}

vec3 backdrop(sampler2D tex, vec2 px) {
    return texture(tex, clamp(px / screenSize, vec2(0.0), vec2(1.0))).rgb;
}

vec4 over(vec4 src, vec4 dst) { return src + dst * (1.0 - src.a); }

void main() {
    vec2 p = origin + qt_TexCoord0 * itemSize;
    float d = scene(p);
    vec4 col = vec4(0.0);

    // Water-drop ripple across the desktop on wake (outside the glass).
    if (ripple.w > 0.001 && hasBackdrop > 0.5) {
        vec2 rv = p - ripple.xy;
        float rl = max(length(rv), 1e-3);
        float x = (rl - ripple.z) / 34.0;
        float env = exp(-x * x);
        float m = clamp(env * ripple.w * 1.6, 0.0, 1.0);
        if (m > 0.002) {
            vec2 off = (rv / rl) * (-x * env) * 14.0 * ripple.w;
            vec3 c = backdrop(sharpTex, p + off) + vec3(0.9, 0.95, 1.0) * 0.07 * max(-x, 0.0) * env * ripple.w;
            col = vec4(c * m, m);
        }
    }

    // Soft drop shadow + tight contact shadow.
    float ds = scene(p - vec2(0.0, 9.0));
    float sh = shadow * (0.15 * exp(-pow(max(ds, 0.0) / 24.0, 2.0)) + 0.09 * exp(-max(d, 0.0) / 2.5));
    col = over(vec4(0.0, 0.0, 0.0, sh), col);

    float ang = atan(p.y - rect.y, (p.x - rect.x) * max(rect.w, 1.0) / max(rect.z, 1.0));
    vec3 gc = hue(ang / 6.28318 + glowPhase);

    // Light bleeding onto the desktop around the glass while you talk.
    if (d > 0.0 && glow > 0.001)
        col.rgb += gc * glow * 0.32 * exp(-d / 22.0);

    float cov = clamp(0.5 - d, 0.0, 1.0);
    if (cov > 0.0) {
        float e = 0.75;
        vec2 g = vec2(scene(p + vec2(e, 0.0)) - scene(p - vec2(e, 0.0)),
                      scene(p + vec2(0.0, e)) - scene(p - vec2(0.0, e)));
        vec2 n = dot(g, g) > 1e-8 ? normalize(g) : vec2(0.0, -1.0);

        // Circular-arc bezel: t = 0 at the rim, 1 on the flat top.
        float dr = sdRect(p - rect.xy, rect.zw, radius, cornerN);
        float dd = min(drop1.z > 0.05 ? length(p - drop1.xy) - drop1.z : 1e5,
                       drop2.z > 0.05 ? length(p - drop2.xy) - drop2.z : 1e5);
        float dropR = length(p - drop1.xy) - drop1.z < length(p - drop2.xy) - drop2.z ? drop1.z : drop2.z;
        float wDrop = smoothstep(-goo * 0.5, goo * 0.5, dr - dd);
        float bz = mix(min(bezel, min(rect.z, rect.w)), min(bezel, dropR), wDrop);
        bz = max(bz, 1.0);
        float t = clamp(-d / bz, 0.0, 1.0);
        float h = sqrt(max(1.0 - (1.0 - t) * (1.0 - t), 0.0));
        float bend = 1.0 - h;
        float slope = min((1.0 - t) / max(h, 0.12), 4.0);
        vec3 N = normalize(vec3(n * slope * 0.55, 1.0));

        vec3 glass;
        if (hasBackdrop > 0.5) {
            vec2 disp = -n * bend * refraction * bz;
            float ca = bend * refraction * 3.2;
            vec2 q = p + disp;
            vec3 sharp = vec3(backdrop(sharpTex, q + n * ca).r, backdrop(sharpTex, q).g, backdrop(sharpTex, q - n * ca).b);
            vec3 soft = vec3(backdrop(blurTex, q + n * ca * 2.0).r, backdrop(blurTex, q).g, backdrop(blurTex, q - n * ca * 2.0).b);
            glass = mix(soft, sharp, (1.0 - t) * 0.55 + (1.0 - darken) * 0.45);
            float lum = dot(glass, vec3(0.2126, 0.7152, 0.0722));
            glass = clamp(mix(vec3(lum), glass, 1.35), 0.0, 1.0);
        } else {
            glass = vec3(0.16, 0.17, 0.2);
        }

        glass *= 1.0 - 0.22 * bend * bend;

        // Orb: a slow swirl of colored light inside the droplet.
        if (core > 0.001) {
            vec2 rel = (p - rect.xy) / max(rect.z, 1.0);
            float rl = length(rel);
            vec3 sw = hue(atan(rel.y, rel.x) / 6.28318 + glowPhase * 2.0 + rl * 0.4);
            float w = core * smoothstep(1.1, 0.15, rl);
            glass = mix(glass, sw * (0.75 + 0.35 * (1.0 - rl)), w * 0.7);
        }

        // Legibility: compress the body toward smoked glass, keep the rim lively.
        // Drops stay clear; the bubble body darkens more over bright content.
        float body = darken * (1.0 - wDrop) * smoothstep(0.05, 0.9, t);
        float bl = dot(glass, vec3(0.2126, 0.7152, 0.0722));
        vec3 smoke = glass * mix(0.34, 0.15, smoothstep(0.25, 0.9, bl)) + vec3(0.035, 0.037, 0.048);
        glass = mix(glass, smoke, body);

        // Faint top sheen through the slab.
        float yTop = (p.y - (rect.y - rect.w)) / max(rect.w * 2.0, 1.0);
        glass += vec3(1.0) * 0.045 * darken * (1.0 - smoothstep(0.0, 0.6, yTop)) * t;

        // Voice glow pooled inside the rim.
        float band = exp(d / 16.0);
        glass = mix(glass, gc, glow * band * 0.28);
        glass += gc * glow * band * 0.3;

        // Specular: key light top-left, weaker fill bottom-right.
        vec3 V = vec3(0.0, 0.0, 1.0);
        vec3 L1 = normalize(vec3(-0.5, -0.8, 0.6));
        vec3 L2 = normalize(vec3(0.55, 0.75, 0.8));
        float s1 = pow(max(dot(N, normalize(L1 + V)), 0.0), 70.0);
        float s2 = pow(max(dot(N, normalize(L2 + V)), 0.0), 40.0);
        float fres = pow(1.0 - N.z, 2.5);
        glass += vec3(1.0) * (s1 * 0.85 + s2 * 0.3 + fres * 0.22) * (1.0 + flash * 1.5);

        // Hairline rim, brighter where it faces the light.
        float facing = 0.5 + 0.5 * dot(n, normalize(vec2(-0.55, -0.85)));
        float hair = exp(-max(-d - 0.6, 0.0) / 0.9) * (0.10 + 0.42 * pow(facing, 3.0) + 0.16 * pow(1.0 - facing, 4.0));
        glass += vec3(1.0) * hair;

        // Light sweep when the final text lands.
        vec2 sv = (p - rect.xy) / max(rect.z, 1.0);
        float sp = dot(sv, normalize(vec2(1.0, 0.45)));
        float sw = exp(-pow((sp - sweep) * 3.2, 2.0));
        glass += vec3(1.0) * sw * (0.1 + 0.4 * bend);

        glass += vec3(1.0) * flash * 0.18 * (1.0 - 0.6 * t);

        col = over(vec4(glass * cov, cov), col);
    }

    fragColor = col * qt_Opacity;
}
