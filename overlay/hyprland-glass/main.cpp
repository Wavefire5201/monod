// hermes-glass: draws hermes-wake's liquid glass inside Hyprland, where the clean screen under the overlay
// is available every frame. The overlay (namespace "hermes-wake-glass") sends the shape parameters over a
// unix socket; just before Hyprland draws that layer, this copies the screen region under the cards,
// blurs it, and draws the glass shader there. The overlay's own text then lands on top.
//
// Protocol, one line per frame: "G <54 floats>\n" (see PARAM below) or "OFF\n".
// Socket: $XDG_RUNTIME_DIR/hypr/$HYPRLAND_INSTANCE_SIGNATURE/hermes-glass.sock
#define WLR_USE_UNSTABLE

#include <hyprland/src/plugins/PluginAPI.hpp>
#include <hyprland/src/Compositor.hpp>
#include <hyprland/src/desktop/view/LayerSurface.hpp>
#include <hyprland/src/output/Monitor.hpp>
#include <hyprland/src/render/Renderer.hpp>
#include <hyprland/src/render/OpenGL.hpp>
#include <hyprland/src/render/Shader.hpp>
#include <hyprland/src/render/Context.hpp>
#include <hyprland/src/render/pass/PassElement.hpp>
#include <hyprland/src/ipc/s1/S1.hpp>

#include <array>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

using namespace Render;
using namespace Render::GL;

#include "shaders.inc"

static HANDLE         PHANDLE = nullptr;
static CFunctionHook* g_hook  = nullptr;
static const char*    NAMESPACE = "hermes-wake-glass";

// Parameter layout, all layer-local logical pixels unless noted.
enum PARAM : int {
    P_BOX    = 0,  // x, y, w, h: where the overlay's glass item sits
    P_CARD   = 4,  // 4 × (cx, cy, half w, half h)
    P_PROP   = 20, // 4 × (radius, glow, morph, sweep)
    P_DROP1  = 36, // cx, cy, r, core
    P_DROP2  = 40,
    P_GOO    = 44,
    P_REFR   = 45,
    P_PHASE  = 46,
    P_FLASH  = 47,
    P_RIPPLE = 48, // cx, cy, radius, amount
    P_SHADOW = 52,
    P_ALPHA  = 53,
    P_COUNT  = 54,
};

static struct {
    std::array<float, P_COUNT> p{};
    bool                       on = false;
    PHLMONITORREF              monitor;
    Vector2D                   layerGlobal;

    std::string                path;
    int                        listenFd  = -1;
    wl_event_source*           listenSrc = nullptr;
    int                        clientFd  = -1;
    wl_event_source*           clientSrc = nullptr;
    std::string                buf;
    wl_event_source*           timer = nullptr;
} S;

// ── GL resources: sized to the glass area, freed a few seconds after the overlay goes away ──────────
struct STarget {
    GLuint fbo = 0, tex = 0;
    int    aw = 0, ah = 0; // allocated
};

static struct {
    SP<CShader>            glass, blur;
    bool                   tried = false, ok = false;
    std::array<STarget, 4> t; // 0 copy, 1-3 blur levels (1/2, 1/4, 1/8); the up passes reuse 2 and 1
    struct {
        GLint itemSize, origin, screenSize, card[4], prop[4], drop1, drop2, goo, refraction, glowPhase, flash, ripple, shadow, hasBackdrop, sharpTex,
            blurTex, capRect, sharpMax, blurMax, opacity;
    } g;
    struct {
        GLint tex, texel, srcMax, down;
    } b;
} G;


static void freeTargets() {
    if (G.t[0].fbo)
        LOG(Log::INFO, "[hermes-glass] freeing textures");
    for (auto& t : G.t) {
        if (t.fbo) {
            glDeleteFramebuffers(1, &t.fbo);
            g_pHyprOpenGL->onFramebufferDeleted(t.fbo);
        }
        if (t.tex)
            glDeleteTextures(1, &t.tex);
        t = {};
    }
}

static bool ensureTarget(STarget& t, int w, int h) {
    w = std::max(w, 1);
    h = std::max(h, 1);
    if (t.fbo && t.aw >= w && t.ah >= h)
        return true;
    if (t.fbo) {
        glDeleteFramebuffers(1, &t.fbo);
        g_pHyprOpenGL->onFramebufferDeleted(t.fbo);
        glDeleteTextures(1, &t.tex);
    }
    // grow in 64 px steps so an animating card doesn't reallocate every frame
    t.aw = std::max(t.aw, (w + 63) / 64 * 64);
    t.ah = std::max(t.ah, (h + 63) / 64 * 64);
    LOG(Log::INFO, "[hermes-glass] texture {}x{}", t.aw, t.ah);
    glGenTextures(1, &t.tex);
    glBindTexture(GL_TEXTURE_2D, t.tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, t.aw, t.ah, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glBindTexture(GL_TEXTURE_2D, 0);

    GLint prevDraw = 0;
    glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &prevDraw);
    glGenFramebuffers(1, &t.fbo);
    g_pHyprOpenGL->bindFramebuffer(GL_DRAW_FRAMEBUFFER, t.fbo);
    glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, t.tex, 0);
    const bool complete = glCheckFramebufferStatus(GL_DRAW_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE;
    g_pHyprOpenGL->bindFramebuffer(GL_DRAW_FRAMEBUFFER, prevDraw);
    return complete;
}

static bool initGL() {
    if (G.tried)
        return G.ok;
    G.tried = true;

    G.glass = makeShared<CShader>();
    G.blur  = makeShared<CShader>();
    if (!G.glass->createProgram(QUAD_VERT, GLASS_FRAG, true) || !G.blur->createProgram(QUAD_VERT, BLUR_FRAG, true)) {
        HyprlandAPI::addNotification(PHANDLE, "[hermes-glass] shader compile failed, see the Hyprland log", CHyprColor{1.0, 0.3, 0.3, 1.0}, 8000);
        return false;
    }

    auto gl = [](const SP<CShader>& s, const char* n) { return glGetUniformLocation(s->program(), n); };
    G.g.itemSize    = gl(G.glass, "itemSize");
    G.g.origin      = gl(G.glass, "origin");
    G.g.screenSize  = gl(G.glass, "screenSize");
    for (int i = 0; i < 4; i++) {
        G.g.card[i] = gl(G.glass, ("card" + std::to_string(i)).c_str());
        G.g.prop[i] = gl(G.glass, ("prop" + std::to_string(i)).c_str());
    }
    G.g.drop1       = gl(G.glass, "drop1");
    G.g.drop2       = gl(G.glass, "drop2");
    G.g.goo         = gl(G.glass, "goo");
    G.g.refraction  = gl(G.glass, "refraction");
    G.g.glowPhase   = gl(G.glass, "glowPhase");
    G.g.flash       = gl(G.glass, "flash");
    G.g.ripple      = gl(G.glass, "ripple");
    G.g.shadow      = gl(G.glass, "shadow");
    G.g.hasBackdrop = gl(G.glass, "hasBackdrop");
    G.g.sharpTex    = gl(G.glass, "sharpTex");
    G.g.blurTex     = gl(G.glass, "blurTex");
    G.g.capRect     = gl(G.glass, "capRect");
    G.g.sharpMax    = gl(G.glass, "sharpMax");
    G.g.blurMax     = gl(G.glass, "blurMax");
        G.g.opacity     = gl(G.glass, "qt_Opacity");
    G.b.tex         = gl(G.blur, "tex");
    G.b.texel       = gl(G.blur, "texel");
    G.b.srcMax      = gl(G.blur, "srcMax");
    G.b.down        = gl(G.blur, "down");
    G.ok            = true;
    return true;
}

// 0..1 quad → clip space, for passes into our own targets (row-major, like Hyprland passes it)
static const std::array<GLfloat, 9> UNIT_PROJ = {2, 0, -1, 0, 2, -1, 0, 0, 1};

static void blurPass(const STarget& src, int sw, int sh, const STarget& dst, int dw, int dh, bool down) {
    g_pHyprOpenGL->bindFramebuffer(GL_DRAW_FRAMEBUFFER, dst.fbo);
    g_pHyprOpenGL->setViewport(0, 0, dw, dh);
    glBindTexture(GL_TEXTURE_2D, src.tex);
    glUniform2f(G.b.texel, 1.F / src.aw, 1.F / src.ah);
    glUniform2f(G.b.srcMax, sc<float>(sw) / src.aw, sc<float>(sh) / src.ah);
    glUniform1f(G.b.down, down ? 1.F : 0.F);
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
}

// Monitor-local logical boxes: the glass item, and the copied area. The item already pads the shapes by
// 84 px and refraction samples inward, so the copy only needs room for the wake ripple (14 px).
static CBox glassBox(const std::array<float, P_COUNT>& p, const Vector2D& layerOrigin) {
    return {layerOrigin.x + p[P_BOX], layerOrigin.y + p[P_BOX + 1], p[P_BOX + 2], p[P_BOX + 3]};
}

static CBox captureBox(const std::array<float, P_COUNT>& p, const Vector2D& layerOrigin, const Vector2D& monSize) {
    return glassBox(p, layerOrigin).expand(16.F).intersection(CBox{{}, monSize});
}

static void renderGlass(CRenderContext& ctx, PHLMONITOR mon, const Vector2D& layerOrigin) {
    // rotated outputs would need the copy and quad transformed too; not supported, so no glass there
    if (!mon || mon->m_transform != WL_OUTPUT_TRANSFORM_NORMAL || !initGL())
        return;
    const auto& p     = S.p;
    const float scale = mon->m_scale;

    const CBox  boxL = glassBox(p, layerOrigin);
    if (boxL.w < 1 || boxL.h < 1 || p[P_ALPHA] <= 0.001F)
        return;

    CBox capL  = captureBox(p, layerOrigin, mon->m_size);
    CBox capPx = capL.copy().scale(scale).round();
    const int   W = sc<int>(capPx.w), H = sc<int>(capPx.h);
    if (W < 2 || H < 2)
        return;

    const std::array<std::pair<int, int>, 4> sizes = {{{W, H}, {W / 2, H / 2}, {W / 4, H / 4}, {W / 8, H / 8}}};
    for (size_t i = 0; i < sizes.size(); i++)
        if (!ensureTarget(G.t[i], sizes[i].first, sizes[i].second))
            return;

    GLint prevDraw = 0, prevRead = 0, vp[4] = {};
    glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &prevDraw);
    glGetIntegerv(GL_READ_FRAMEBUFFER_BINDING, &prevRead);
    glGetIntegerv(GL_VIEWPORT, vp);
    const bool blendWas = g_pHyprOpenGL->blendEnabled();
    g_pHyprOpenGL->disableScissor();
    g_pHyprOpenGL->blend(false);

    // 1. copy the clean screen under the overlay (nothing of the overlay layer is drawn yet this frame).
    // Hyprland draws its framebuffers top-down (glScissor takes logical y as is), so no flip.
    const int srcY = sc<int>(capPx.y);
    g_pHyprOpenGL->bindFramebuffer(GL_READ_FRAMEBUFFER, prevDraw);
    g_pHyprOpenGL->bindFramebuffer(GL_DRAW_FRAMEBUFFER, G.t[0].fbo);
    glBlitFramebuffer(sc<int>(capPx.x), srcY, sc<int>(capPx.x) + W, srcY + H, 0, 0, W, H, GL_COLOR_BUFFER_BIT, GL_NEAREST);

    // 2. dual Kawase: three steps down, two back up, leaving a half-size frosted copy in t[1]
    g_pHyprOpenGL->useShader(G.blur);
    G.blur->setUniformMatrix3fv(SHADER_PROJ, 1, GL_TRUE, UNIT_PROJ);
    glUniform1i(G.b.tex, 0);
    g_pHyprOpenGL->setActiveTexture(GL_TEXTURE0);
    glBindVertexArray(G.blur->getUniformLocation(SHADER_SHADER_VAO));
    blurPass(G.t[0], W, H, G.t[1], W / 2, H / 2, true);
    blurPass(G.t[1], W / 2, H / 2, G.t[2], W / 4, H / 4, true);
    blurPass(G.t[2], W / 4, H / 4, G.t[3], W / 8, H / 8, true);
    blurPass(G.t[3], W / 8, H / 8, G.t[2], W / 4, H / 4, false);
    blurPass(G.t[2], W / 4, H / 4, G.t[1], W / 2, H / 2, false);

    g_pHyprOpenGL->bindFramebuffer(GL_READ_FRAMEBUFFER, prevRead);
    g_pHyprOpenGL->bindFramebuffer(GL_DRAW_FRAMEBUFFER, prevDraw);
    g_pHyprOpenGL->setViewport(vp[0], vp[1], vp[2], vp[3]);

    // 3. the glass, over the glass item's box, into the monitor framebuffer
    CBox boxPx = boxL.copy().scale(scale);
    ctx.m_data.renderModif.applyToBox(boxPx);
    const auto mat = g_pHyprRenderer->projectBoxToTarget(ctx, boxPx);

    g_pHyprOpenGL->useShader(G.glass);
    G.glass->setUniformMatrix3fv(SHADER_PROJ, 1, GL_TRUE, mat.getMatrix());
    glUniform2f(G.g.itemSize, p[P_BOX + 2], p[P_BOX + 3]);
    glUniform2f(G.g.origin, p[P_BOX], p[P_BOX + 1]);
    glUniform2f(G.g.screenSize, mon->m_size.x, mon->m_size.y);
    for (int i = 0; i < 4; i++) {
        glUniform4fv(G.g.card[i], 1, &p[P_CARD + 4 * i]);
        glUniform4fv(G.g.prop[i], 1, &p[P_PROP + 4 * i]);
    }
    glUniform4fv(G.g.drop1, 1, &p[P_DROP1]);
    glUniform4fv(G.g.drop2, 1, &p[P_DROP2]);
    glUniform1f(G.g.goo, p[P_GOO]);
    glUniform1f(G.g.refraction, p[P_REFR]);
    glUniform1f(G.g.glowPhase, p[P_PHASE]);
    glUniform1f(G.g.flash, p[P_FLASH]);
    glUniform4fv(G.g.ripple, 1, &p[P_RIPPLE]);
    glUniform1f(G.g.shadow, p[P_SHADOW]);
    glUniform1f(G.g.hasBackdrop, 1.F);
    glUniform1f(G.g.opacity, p[P_ALPHA]);
    glUniform4f(G.g.capRect, capL.x - layerOrigin.x, capL.y - layerOrigin.y, capL.w, capL.h);
    glUniform2f(G.g.sharpMax, sc<float>(W) / G.t[0].aw, sc<float>(H) / G.t[0].ah);
    glUniform2f(G.g.blurMax, sc<float>(W / 2) / G.t[1].aw, sc<float>(H / 2) / G.t[1].ah);

    g_pHyprOpenGL->setActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D, G.t[1].tex);
    glUniform1i(G.g.blurTex, 1);
    g_pHyprOpenGL->setActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, G.t[0].tex);
    glUniform1i(G.g.sharpTex, 0);

    g_pHyprOpenGL->blend(true);
    g_pHyprOpenGL->blendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
    glBindVertexArray(G.glass->getUniformLocation(SHADER_SHADER_VAO));
    ctx.m_data.damage.forEachRect([&ctx](const auto& RECT) {
        g_pHyprOpenGL->scissor(ctx, &RECT, ctx.m_data.transformDamage);
        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    });
    g_pHyprOpenGL->disableScissor();
    glBindVertexArray(0);

    g_pHyprOpenGL->setActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D, 0);
    g_pHyprOpenGL->setActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, 0);
    g_pHyprOpenGL->blend(blendWas);
}

class CGlassElement : public IPassElement {
  public:
    CGlassElement(PHLMONITOR mon, Vector2D layerOrigin) : m_monitor(mon), m_origin(layerOrigin) {}
    virtual ~CGlassElement() = default;

    std::vector<UP<IPassElement>> draw(CRenderContext& ctx) override {
        renderGlass(ctx, m_monitor.lock(), m_origin);
        return {};
    }
    bool needsLiveBlur(CRenderContext&) override {
        return false;
    }
    bool needsPrecomputeBlur(CRenderContext&) override {
        return false;
    }
    // The glass samples the area around itself, so that whole area must be freshly drawn under it. Socket
    // updates damage all of it; if some other damage covers only part of it, redraw the monitor rather than
    // let the glass refract last frame's glass.
    bool requiresFullDamage(CRenderContext& ctx) override {
        auto mon = m_monitor.lock();
        if (!mon)
            return false;
        const CRegion cap = CRegion{captureBox(S.p, m_origin, mon->m_size).scale(mon->m_scale).round()};
        if (cap.copy().intersect(ctx.m_data.damage).empty())
            return false;
        return !cap.copy().subtract(ctx.m_data.damage).empty();
    }
    std::optional<CBox> boundingBox(CRenderContext&) override {
        return CBox{m_origin.x + S.p[P_BOX], m_origin.y + S.p[P_BOX + 1], S.p[P_BOX + 2], S.p[P_BOX + 3]};
    }
    const char* passName() override {
        return "CHermesGlassElement";
    }
    ePassElementType type() override {
        return EK_CUSTOM;
    }

  private:
    PHLMONITORREF m_monitor;
    Vector2D      m_origin;
};

// ── the hook: add the glass just before the overlay's own surface ────────────────────────────────────
using FRenderLayer = void (*)(IHyprRenderer*, CRenderContext&, PHLLS, PHLMONITOR, const Time::steady_tp&, bool, bool, bool);

static void hkRenderLayer(IHyprRenderer* self, CRenderContext& ctx, PHLLS ls, PHLMONITOR mon, const Time::steady_tp& time, bool popups, bool lockscreen,
                          bool workspaceScene) {
    // same visibility checks as the original, so the glass never shows without its layer
    if (S.on && !popups && !workspaceScene && ls && mon && ls->m_namespace == NAMESPACE && ls->mapped() && ls->acceptsInput() && ls->alphaNonZero() &&
        ctx.shouldRenderContent(ls->m_ruleApplicator->noScreenShare().valueOrDefault())) {
        S.monitor     = mon;
        S.layerGlobal = ls->position(Desktop::View::IGeometric::GEOMETRIC_CURRENT);
        IHyprRenderer::addPassElement(ctx, makeUnique<CGlassElement>(mon, S.layerGlobal - mon->m_position));
    }

    ((FRenderLayer)g_hook->m_original)(self, ctx, ls, mon, time, popups, lockscreen, workspaceScene);
}

// ── socket ───────────────────────────────────────────────────────────────────────────────────────────
// damage the copied area for these parameters, in global logical coordinates
static void damage(const std::array<float, P_COUNT>& p) {
    auto m = S.monitor.lock();
    if (!m)
        return;
    const auto origin = S.layerGlobal - m->m_position;
    g_pHyprRenderer->damageBox(captureBox(p, origin, m->m_size).translate(m->m_position));
}
static void damage() {
    damage(S.p);
}

// One timer: 1.5 s without an update turns the glass off (a frozen overlay), and 3 s after that the
// textures are freed, so nothing but the two small shader programs is held while the overlay is away.
static void turnOff() {
    if (S.on) {
        S.on = false;
        damage();
    }
    if (S.timer)
        wl_event_source_timer_update(S.timer, 3000);
}

static int onTimer(void*) {
    if (S.on)
        turnOff();
    else if (G.t[0].fbo) {
        g_pHyprOpenGL->makeEGLCurrent();
        freeTargets();
    }
    return 0;
}

static void closeClient() {
    if (S.clientSrc)
        wl_event_source_remove(S.clientSrc);
    if (S.clientFd >= 0)
        close(S.clientFd);
    S.clientSrc = nullptr;
    S.clientFd  = -1;
    S.buf.clear();
    turnOff();
}

static void handleLine(const std::string& line) {
    if (line.starts_with("OFF")) {
        turnOff();
        return;
    }
    if (!line.starts_with("G "))
        return;
    std::array<float, P_COUNT> p{};
    const char*                c = line.c_str() + 2;
    for (int i = 0; i < P_COUNT; i++) {
        char* end = nullptr;
        p[i]      = std::strtof(c, &end);
        if (end == c)
            return; // malformed: keep the last good frame
        c = end;
    }
    damage(); // where the glass was
    S.p    = p;
    S.on   = true;
    damage(); // where it is now
    wl_event_source_timer_update(S.timer, 1500);
}

static int onClientReadable(int fd, uint32_t mask, void*) {
    char tmp[8192];
    while (true) {
        const auto n = read(fd, tmp, sizeof(tmp));
        if (n > 0) {
            S.buf.append(tmp, n);
            continue;
        }
        if (n == 0 || (errno != EAGAIN && errno != EWOULDBLOCK)) {
            closeClient();
            return 0;
        }
        break;
    }
    // only the newest complete line matters
    const auto lastNl = S.buf.rfind('\n');
    if (lastNl == std::string::npos) {
        if (S.buf.size() > 65536)
            S.buf.clear();
        return 0;
    }
    const auto prevNl = S.buf.rfind('\n', lastNl == 0 ? std::string::npos : lastNl - 1);
    const auto start  = prevNl == std::string::npos || prevNl >= lastNl ? 0 : prevNl + 1;
    handleLine(S.buf.substr(start, lastNl - start));
    S.buf.erase(0, lastNl + 1);
    return 0;
}

static int onListenReadable(int fd, uint32_t, void*) {
    const int c = accept4(fd, nullptr, nullptr, SOCK_NONBLOCK | SOCK_CLOEXEC);
    if (c < 0)
        return 0;
    closeClient(); // one overlay at a time: the newest wins
    S.clientFd  = c;
    S.clientSrc = wl_event_loop_add_fd(g_pCompositor->m_wlEventLoop, c, WL_EVENT_READABLE, onClientReadable, nullptr);
    return 0;
}

static bool openSocket() {
    const char* rt  = getenv("XDG_RUNTIME_DIR");
    const char* sig = getenv("HYPRLAND_INSTANCE_SIGNATURE");
    if (!rt || !sig)
        return false;
    S.path = std::string(rt) + "/hypr/" + sig + "/hermes-glass.sock";

    sockaddr_un addr = {.sun_family = AF_UNIX};
    if (S.path.size() >= sizeof(addr.sun_path))
        return false;
    std::strncpy(addr.sun_path, S.path.c_str(), sizeof(addr.sun_path) - 1);
    unlink(S.path.c_str());

    S.listenFd = socket(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    if (S.listenFd < 0 || bind(S.listenFd, (sockaddr*)&addr, sizeof(addr)) < 0 || listen(S.listenFd, 2) < 0)
        return false;
    S.listenSrc = wl_event_loop_add_fd(g_pCompositor->m_wlEventLoop, S.listenFd, WL_EVENT_READABLE, onListenReadable, nullptr);
    S.timer     = wl_event_loop_add_timer(g_pCompositor->m_wlEventLoop, onTimer, nullptr);
    return S.listenSrc && S.timer;
}

// ── plugin entry points ──────────────────────────────────────────────────────────────────────────────
APICALL EXPORT std::string PLUGIN_API_VERSION() {
    return HYPRLAND_API_VERSION;
}

APICALL EXPORT PLUGIN_DESCRIPTION_INFO PLUGIN_INIT(HANDLE handle) {
    PHANDLE = handle;

    // The hash covers Hyprland's commit and its libraries' minor versions. A mismatch usually means either
    // Hyprland was updated after this session started (log out and in) or the build is stale (make -C plugin).
    if (std::string(__hyprland_api_get_hash()) != __hyprland_api_get_client_hash())
        throw std::runtime_error(std::format("[hermes-glass] version mismatch: running {}, built for {}. If Hyprland was updated since login, log out and back "
                                             "in; otherwise rebuild with make -C plugin",
                                             __hyprland_api_get_hash(), __hyprland_api_get_client_hash()));

    for (const auto& fn : HyprlandAPI::findFunctionsByName(PHANDLE, "renderLayer")) {
        if (fn.demangled.find("IHyprRenderer::renderLayer") == std::string::npos)
            continue;
        g_hook = HyprlandAPI::createFunctionHook(PHANDLE, fn.address, (void*)&hkRenderLayer);
        break;
    }
    if (!g_hook || !g_hook->hook())
        throw std::runtime_error("[hermes-glass] could not hook IHyprRenderer::renderLayer");

    if (!openSocket())
        throw std::runtime_error("[hermes-glass] could not open its socket");

    // `hyprctl hermes-glass`: is it drawing, and what it holds
    HyprlandAPI::registerHyprCtlCommand(PHANDLE, IPC::Socket1::SCommand{.name = "hermes-glass", .handler = [](const IPC::Socket1::SRequest&) {
        size_t bytes = 0;
        for (const auto& t : G.t)
            bytes += sc<size_t>(t.aw) * t.ah * 4;
        return IPC::Socket1::SResponse{std::format("on: {}\nclient: {}\ntextures: {:.1f} MiB\n", S.on, S.clientFd >= 0, bytes / 1048576.0)};
    }});

    return {"hermes-glass", "Live liquid glass for the hermes-wake overlay", "hermes-wake", "0.1"};
}

APICALL EXPORT void PLUGIN_EXIT() {
    closeClient();
    if (S.timer)
        wl_event_source_remove(S.timer);
    if (S.listenSrc)
        wl_event_source_remove(S.listenSrc);
    if (S.listenFd >= 0)
        close(S.listenFd);
    if (!S.path.empty())
        unlink(S.path.c_str());
    g_pHyprOpenGL->makeEGLCurrent();
    freeTargets();
    G.glass.reset();
    G.blur.reset();
}
