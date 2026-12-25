#version 440
// Liquid glass: up to four rounded-rect cards and two droplets, smooth-unioned. Coordinates are screen pixels.
//
// The screen capture is live, so it contains this overlay too. Only pixels outside every shape are clean:
// the rim refracts those (a lens edge pulls in what's just beyond it), and the body is a translucent smoke
// over the compositor's own live blur (Hyprland layer rule: blur = true, ignore_alpha = 0.26).

layout(location = 0) in vec2 qt_TexCoord0;
layout(location = 0) out vec4 fragColor;

layout(std140, binding = 0) uniform buf {
    mat4 qt_Matrix;
    float qt_Opacity;
    vec2 itemSize;
    vec2 origin;
    vec2 screenSize;
    vec4 card0;       // cx, cy, half w, half h
    vec4 card1;
    vec4 card2;
    vec4 card3;
    vec4 prop0;       // corner radius, glow, morph (0 orb .. 1 card), sweep position
    vec4 prop1;
    vec4 prop2;
    vec4 prop3;
    vec4 drop1;       // cx, cy, r, core light (listening for a follow-up)
    vec4 drop2;
    float goo;        // smooth-union radius
    float refraction;
    float glowPhase;
    float flash;
    vec4 ripple;      // cx, cy, radius, amount
    float shadow;
    float hasBackdrop;
    float live;       // the capture now includes this overlay (else it's the clean frame from before it drew)
    float motion;     // px the shapes moved per frame: the capture lags, so stay this much further away
};
layout(binding = 1) uniform sampler2D sharpTex;

const float MIN_ALPHA = 0.3;  // above the layer rule's ignore_alpha, so every glass pixel gets blurred

vec4 cardAt(int i) { return i == 0 ? card0 : i == 1 ? card1 : i == 2 ? card2 : card3; }
vec4 propAt(int i) { return i == 0 ? prop0 : i == 1 ? prop1 : i == 2 ? prop2 : prop3; }

float lenN(vec2 v, float n) {
    v = max(v, vec2(0.0));
    return pow(pow(v.x, n) + pow(v.y, n), 1.0 / n);
}

// Rounded rect with continuous (superellipse) corners: n = 2 is a plain circle arc.
float sdRect(vec2 p, vec2 b, float r, float n) {
    r = min(r, min(b.x, b.y));
    vec2 q = abs(p) - b + r;
    return lenN(q, n) + min(max(q.x, q.y), 0.0) - r;
}

float smin(float a, float b, float k) {
    float h = max(k - abs(a - b), 0.0) / k;
    return min(a, b) - h * h * k * 0.25;
}

float sdCard(vec2 p, int i) {
    vec4 c = cardAt(i);
    if (c.z < 0.05 || c.w < 0.05)
        return 1e5;
    vec4 q = propAt(i);
    return sdRect(p - c.xy, c.zw, q.x, 2.0 + 0.7 * clamp(q.z, 0.0, 1.0));
}

float sdDrops(vec2 p) {
    float a = drop1.z > 0.05 ? length(p - drop1.xy) - drop1.z : 1e5;
    float b = drop2.z > 0.05 ? length(p - drop2.xy) - drop2.z : 1e5;
    return smin(a, b, goo * 0.75);
}

float scene(vec2 p) {
    float d = 1e5;
    for (int i = 0; i < 4; i++)
        d = smin(d, sdCard(p, i), goo * 0.8);
    return smin(d, sdDrops(p), goo);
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

    // Water-drop ripple across the desktop on wake (outside the glass). It samples around itself, so only
    // while the capture is the clean one from before the overlay drew.
    if (ripple.w > 0.001 && hasBackdrop > 0.5 && live < 0.5) {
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

    // Which card is this pixel on (or nearest to)?
    int k = 0;
    float dk = 1e5;
    for (int i = 0; i < 4; i++) {
        float di = sdCard(p, i);
        if (di < dk) {
            dk = di;
            k = i;
        }
    }
    vec4 C = cardAt(k);
    vec4 P = propAt(k);
    float dd = sdDrops(p);
    float wDrop = smoothstep(-goo * 0.5, goo * 0.5, dk - dd);
    bool onDrop1 = length(p - drop1.xy) - drop1.z < length(p - drop2.xy) - drop2.z;

    float glow = P.y * (1.0 - wDrop) + (onDrop1 ? drop1.w * 0.55 : 0.0) * wDrop;
    vec2 gcenter = mix(C.xy, drop1.xy, wDrop);
    float ang = atan(p.y - gcenter.y, (p.x - gcenter.x) * max(C.w, 1.0) / max(C.z, 1.0));
    vec3 gc = hue(ang / 6.28318 + glowPhase);

    // Light bleeding onto the desktop around a card that is listening or thinking.
    if (d > 0.0 && glow > 0.001)
        col.rgb += gc * glow * 0.32 * exp(-d / 22.0);

    float cov = clamp(0.5 - d, 0.0, 1.0);
    if (cov > 0.0) {
        float e = 0.75;
        vec2 g = vec2(scene(p + vec2(e, 0.0)) - scene(p - vec2(e, 0.0)),
                      scene(p + vec2(0.0, e)) - scene(p - vec2(0.0, e)));
        vec2 n = dot(g, g) > 1e-8 ? normalize(g) : vec2(0.0, -1.0);

        // Circular-arc bezel, never deeper than the shape is thick, so small drops are full domes.
        float morph = clamp(P.z, 0.0, 1.0);
        float bzCard = min(mix(30.0, 15.0, morph), min(C.z, C.w));
        float dropR = onDrop1 ? drop1.z : drop2.z;
        float bz = max(mix(bzCard, dropR, wDrop), 1.0);
        float t = clamp(-d / bz, 0.0, 1.0);
        float h = sqrt(max(1.0 - (1.0 - t) * (1.0 - t), 0.0));
        float bend = 1.0 - h;
        float slope = min((1.0 - t) / max(h, 0.12), 4.0);
        vec3 N = normalize(vec3(n * slope * 0.55, 1.0));
        float darken = morph * (1.0 - wDrop);

        // Premultiplied layers, bottom up: smoke over the compositor blur, then the refracted rim.
        float margin = 6.0 + 2.5 * motion;
        float body = darken * smoothstep(0.05, 0.9, t);

        // How bright is it around this card? Sampled left and right of it, where the stack never is.
        float lum = 0.3;
        if (hasBackdrop > 0.5) {
            float wsum = 0.0, lsum = 0.0;
            for (int j = 0; j < 4; j++) {
                float sx = j < 2 ? -1.0 : 1.0;
                vec2 a = C.xy + vec2(sx * (C.z + 34.0 + 30.0 * float(j % 2)), (float(j % 2) - 0.5) * C.w);
                float w = smoothstep(margin, margin + 8.0, scene(a));
                lsum += w * dot(backdrop(sharpTex, a), vec3(0.2126, 0.7152, 0.0722));
                wsum += w;
            }
            if (wsum > 0.01)
                lum = lsum / wsum;
        }
        float smokeA = mix(0.66, 0.86, smoothstep(0.25, 0.9, lum));
        vec4 glass = vec4(vec3(0.035, 0.037, 0.048), 1.0) * max(body * smokeA, MIN_ALPHA * (1.0 - body));

        if (hasBackdrop > 0.5) {
            // A lens edge shows what's just past it: sample outward, beyond the edge.
            float pull = 2.0 + bend * refraction * bz;
            vec2 q = p + n * (-d + pull);
            float clean = smoothstep(margin, margin + 6.0, scene(q));
            if (live < 0.5)
                clean = 1.0;  // the first frame was taken before anything drew: all of it is clean
            float ca = bend * refraction * 3.2;
            vec3 rim = vec3(backdrop(sharpTex, q + n * ca).r, backdrop(sharpTex, q).g, backdrop(sharpTex, q - n * ca).b);
            float rl = dot(rim, vec3(0.2126, 0.7152, 0.0722));
            rim = clamp(mix(vec3(rl), rim, 1.35), 0.0, 1.0) * (1.0 - 0.22 * bend * bend);
            float a = clean * pow(1.0 - t, 1.4) * mix(1.0, 0.85, darken);
            glass = over(vec4(rim * a, a), glass);
        } else {
            glass = vec4(0.16, 0.17, 0.2, 1.0);
        }

        // A slow swirl of colored light inside the orb, and inside the drop while it listens.
        float core = max(0.0, 1.0 - morph * 1.6) * (1.0 - wDrop) + (onDrop1 ? drop1.w : 0.0) * wDrop;
        if (core > 0.001) {
            vec2 cc = mix(C.xy, drop1.xy, wDrop);
            float cr = mix(max(C.z, 1.0), max(drop1.z, 1.0), wDrop);
            vec2 rel = (p - cc) / cr;
            float rl = length(rel);
            vec3 sw = hue(atan(rel.y, rel.x) / 6.28318 + glowPhase * 2.0 + rl * 0.4);
            glass = mix(glass, vec4(sw * (0.75 + 0.35 * (1.0 - rl)), 1.0), core * smoothstep(1.1, 0.15, rl) * 0.7);
        }

        // Faint top sheen through the slab.
        float yTop = (p.y - (C.y - C.w)) / max(C.w * 2.0, 1.0);
        glass.rgb += vec3(1.0) * 0.045 * darken * (1.0 - smoothstep(0.0, 0.6, yTop)) * t;

        // Glow pooled inside the rim.
        float band = exp(d / 16.0);
        glass = mix(glass, vec4(gc, 1.0), glow * band * 0.28);
        glass.rgb += gc * glow * band * 0.3;

        // Specular: key light top-left, weaker fill bottom-right.
        vec3 V = vec3(0.0, 0.0, 1.0);
        vec3 L1 = normalize(vec3(-0.5, -0.8, 0.6));
        vec3 L2 = normalize(vec3(0.55, 0.75, 0.8));
        float s1 = pow(max(dot(N, normalize(L1 + V)), 0.0), 70.0);
        float s2 = pow(max(dot(N, normalize(L2 + V)), 0.0), 40.0);
        float fres = pow(1.0 - N.z, 2.5);
        glass.rgb += vec3(1.0) * (s1 * 0.85 + s2 * 0.3 + fres * 0.22) * (1.0 + flash * 1.5);

        // Hairline rim, brighter where it faces the light.
        float facing = 0.5 + 0.5 * dot(n, normalize(vec2(-0.55, -0.85)));
        float hair = exp(-max(-d - 0.6, 0.0) / 0.9) * (0.10 + 0.42 * pow(facing, 3.0) + 0.16 * pow(1.0 - facing, 4.0));
        glass.rgb += vec3(1.0) * hair;

        // Light sweep when a message lands.
        vec2 sv = (p - C.xy) / max(C.z, 1.0);
        float sp = dot(sv, normalize(vec2(1.0, 0.45)));
        float sw = exp(-pow((sp - P.w) * 3.2, 2.0)) * (1.0 - wDrop);
        glass.rgb += vec3(1.0) * sw * (0.1 + 0.4 * bend);

        glass.rgb += vec3(1.0) * flash * 0.18 * (1.0 - 0.6 * t);

        col = over(glass * cov, col);
    }

    fragColor = col * qt_Opacity;
}
