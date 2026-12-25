import QtQuick
import QtQuick.Effects
import QtQuick.Shapes

// Liquid-glass voice conversation. A glass orb lands where the wake word was heard; your words
// rise out of it in a card. When the transcript is final, Hermes's reply buds out of the bottom
// of your card (gooey neck, then they part), glows while it thinks and streams in word by word.
// The tail droplet then listens for a follow-up (it lights up, a ring counts down); speaking
// lifts a new card out of it and pushes the older ones up. The end melts everything back into
// the droplet, which evaporates.
//
// All motion is springs and clock-driven curves advanced by tick(), so the headless harness can
// step it frame by frame. `backdrop` is the screen behind the overlay (a ScreencopyView live,
// the fake desktop in tests); the glass shader refracts it.
Item {
    id: root

    property Item backdrop: null
    property bool backdropReady: backdrop !== null
    property bool liveBackdrop: false   // the capture updates live, so it shows this overlay too
    property real motion: 0             // most any spring moved last frame, px
    readonly property bool rippling: rippleT >= 0
    property bool hideBackdrop: false
    property bool manual: false
    property bool compositorGlass: false // the hermes-glass Hyprland plugin draws the glass from glassLine()
    signal frame()                       // after each tick
    property real level: 0           // raw mic RMS from the engine
    property real holdDone: 5.0      // transcript-only mode: how long the final text stays
    property real holdCancel: 1.9
    property string model: ""        // shown faintly on Hermes's cards
    readonly property real dropCoreValue: dropCore.value
    readonly property string agentName: model === "mono" ? "Mono" : "Hermes"

    // hidden | talk | closing
    property string phase: "hidden"
    readonly property bool shown: phase !== "hidden"
    property string keyword: ""
    property bool followup: false
    property real followWindow: 1
    property real followLeft: 0

    signal closed()

    // ── layout ────────────────────────────────────────────────
    readonly property real anchorX: width / 2
    readonly property real anchorY: height * 0.8
    readonly property real bottomY: anchorY - 31     // newest card's bottom edge rests here
    readonly property real maxW: Math.min(720, width * 0.5)
    readonly property real minW: 340
    readonly property real padX: 24
    readonly property real padTop: 17
    readonly property real padBottom: 21
    readonly property real headerH: 18
    readonly property real gap: 9
    readonly property real lineH: 30
    readonly property int maxLines: 7
    readonly property real stackGap: 16
    readonly property real cornerR: 28
    readonly property string display: "SF Pro Display"
    readonly property string textFace: "SF Pro Text"
    readonly property color ink: Qt.rgba(1, 1, 1, 0.96)

    // ── clock-driven state ────────────────────────────────────
    property real clock: 0
    property real closeTime: 0
    property int closeStage: 0
    property real closeAt: -1
    property real lvl: 0
    property real glowPhase: 0
    property real flash: 0
    property real rippleT: -1
    property int seq: 0
    property bool placePending: false
    property var live: null          // card being spoken right now
    property var bot: null           // Hermes card being written

    // Damped spring, SwiftUI-style: response = period (s), damping = fraction of critical.
    component Spring: QtObject {
        property real value: 0
        property real target: 0
        property real velocity: 0
        property real response: 0.5
        property real damping: 0.82
        property real epsilon: 0.01

        readonly property bool settled: Math.abs(target - value) < epsilon && Math.abs(velocity) < epsilon * 10

        function step(dt) {
            if (settled) {
                value = target;
                velocity = 0;
                return;
            }
            const k = Math.pow(2 * Math.PI / response, 2);
            const c = 4 * Math.PI * damping / response;
            const n = Math.max(1, Math.ceil(dt / (1 / 480)));
            const h = dt / n;
            let x = value, v = velocity;
            for (let i = 0; i < n; i++) {
                v += (k * (target - x) - c * v) * h;
                x += v * h;
            }
            velocity = v;
            value = x;
        }
        function snap(v) {
            value = v;
            target = v;
            velocity = 0;
        }
        function to(t, r, d) {
            target = t;
            if (r !== undefined) response = r;
            if (d !== undefined) damping = d;
        }
    }

    // One glass card: your words (live, then "you") or Hermes's reply.
    component Card: QtObject {
        property string role: ""          // "" free | live | you | hermes
        property int seq: 0
        property string label: ""
        property real labelAt: 0
        property string text: ""
        property string placeholder: ""
        property string tag: ""           // faint right side of the header
        property bool orb: false          // still the wake orb
        property bool thinking: false
        property bool streaming: false
        property bool muted: false
        property bool retiring: false
        property real riseAt: 0
        property real roleAt: 0
        property real glow: 0
        property real glowTarget: 0
        property real sweep: -9
        property var pending: []          // words waiting to appear
        property real nextAt: 0
        property bool paced: false
        property real tw: 340
        property real th: 96
        property ListModel words: ListModel {}
        property Spring cx: Spring {}
        property Spring by: Spring {}     // bottom edge
        property Spring hw: Spring {}
        property Spring hh: Spring {}
        property Spring rr: Spring {}
        property Spring morph: Spring { epsilon: 0.001 }
        property Spring content: Spring { epsilon: 0.001 }
        property Spring shake: Spring { epsilon: 0.05 }
        readonly property var springs: [cx, by, hw, hh, rr, morph, content, shake]
        readonly property bool active: role !== ""
    }

    Spring { id: d1r }
    Spring { id: d2r }
    Spring { id: dropCore; epsilon: 0.001 }
    Card { id: c0 }
    Card { id: c1 }
    Card { id: c2 }
    Card { id: c3 }
    readonly property var cards: [c0, c1, c2, c3]

    FrameAnimation {
        running: root.shown && !root.manual
        onTriggered: root.tick(frameTime)
    }

    // ── public API (one call per engine event) ────────────────
    function wake(kw) {
        resetAll();
        placePending = true;      // snapped in tick() once the window has a size
        keyword = (kw || "hey_mono").replace(/_/g, " ");
        phase = "talk";
        closeStage = 0;
        closeAt = -1;
        const c = spawn("live");
        c.orb = true;
        c.label = "Listening";
        c.tag = keyword === "manual" || keyword === "typed" ? "" : keyword;
        c.placeholder = "Go ahead, I'm listening";
        c.hw.to(30, 0.36, 0.52);
        c.hh.to(30, 0.36, 0.52);
        c.rr.to(30, 0.36, 0.52);
        live = c;
        rippleT = 0;
        flash = 1;
    }
    // A follow-up turn: speech was heard while the droplet was listening.
    function listen() {
        if (!shown || phase === "closing") {
            wake("mono");
            return;
        }
        followup = false;
        dropCore.to(0, 0.3, 1);
        closeAt = -1;
        const c = spawn("live");
        c.label = "Listening";
        c.placeholder = "Listening…";
        const r = Math.max(d1r.value, 8);
        c.cx.snap(anchorX);
        c.by.snap(anchorY + r);
        c.hw.snap(r);
        c.hh.snap(r);
        c.rr.snap(r);
        c.morph.to(1, 0.55, 1);
        live = c;
    }
    function partial(t) {
        if (!live)
            return;
        if (live.orb)
            rise(live);
        live.text = t;
        setWords(live, t, false);
    }
    function finishing() {
        if (!live)
            return;
        if (live.orb)
            rise(live);
        setLabel(live, "Transcribing");
    }
    function finalText(t, cancelled) {
        if (!live || phase === "closing")
            return;
        const c = live;
        if (c.orb)
            rise(c);
        if (cancelled) {
            live = null;
            if (hasHistory()) {
                retire(c);               // a follow-up that was only noise
                return;
            }
            setLabel(c, "No speech");
            c.muted = true;
            c.placeholder = "Didn't catch that.";
            c.text = "";
            setWords(c, "", false);
            c.shake.velocity = 720;
            closeAt = clock + holdCancel;
            return;
        }
        live = null;
        c.role = "you";
        c.glowTarget = 0;                // the listening glow belonged to the live card
        c.roleAt = clock;
        c.tag = "";
        setLabel(c, "You");
        c.text = t;
        setWords(c, t, false);
        c.sweep = -1.7;
        flash = Math.max(flash, 0.25);
        closeAt = clock + holdDone;      // replaced by thinking() when chat is on
    }
    function thinking() {
        closeAt = -1;
        const you = stack().find(c => c.role === "you");
        const c = spawn("hermes");
        setLabel(c, agentName);
        c.tag = model;
        c.thinking = true;
        c.streaming = true;
        c.placeholder = "Thinking";
        c.glowTarget = 0.7;
        // Bud out of the bottom edge of your card.
        c.cx.snap(anchorX);
        c.by.snap(you ? you.by.value : bottomY);
        c.hw.snap(34);
        c.hh.snap(8);
        c.rr.snap(8);
        c.morph.snap(1);
        bot = c;
    }
    function reply(t) {
        if (!bot)
            thinking();
        if (bot.thinking)
            bot.nextAt = clock + 0.2;     // let the card open to width before words land
        bot.thinking = false;
        bot.glowTarget = 0.32;
        bot.text = t;
        setWords(bot, t, true);
    }
    // Hermes started a tool: the card shimmers what it's doing until words arrive.
    function tool(label) {
        if (!bot)
            thinking();
        bot.thinking = true;
        bot.glowTarget = 0.7;
        bot.placeholder = label + "…";
        bot.text = "";
        setWords(bot, "", true);
    }
    // Hermes wants permission: its question lands like a reply; the droplet then listens for the answer.
    function approval(question) {
        replyEnd(question);
    }
    function replyEnd(t) {
        if (!t.trim()) {
            replyError("No reply.");
            return;
        }
        if (!bot)
            thinking();
        const c = bot;
        c.thinking = false;
        c.streaming = false;
        c.glowTarget = 0;
        c.text = t;
        setWords(c, t, false);
        c.sweep = -1.7;
        bot = null;
    }
    // Something said unprompted (a timer): a reply card with no conversation, gone after a hold.
    function announce(t) {
        if (live) {                      // the orb a fresh wake opened
            retire(live);
            live = null;
        }
        thinking();
        replyEnd(t);
        closeAt = clock + Math.max(holdDone, 2 + 0.3 * t.split(" ").length);
    }
    function replyError(message) {
        if (!bot)
            thinking();
        const c = bot;
        c.thinking = false;
        c.streaming = false;
        c.muted = true;
        c.glowTarget = 0;
        c.text = message;
        setWords(c, message, false);
        c.shake.velocity = 520;
        bot = null;
    }
    // The reply is complete but still being spoken: the ring shows full and holds until followupStart.
    function followupHold() {
        if (!shown || phase === "closing" || followup)
            return;
        followWindow = followLeft = 1;
        dropCore.to(1, 0.5, 0.8);
    }
    function followupStart(window) {
        if (!shown || phase === "closing")
            return;
        followup = true;
        followWindow = Math.max(0.5, window);
        followLeft = followWindow;
        dropCore.to(1, 0.5, 0.8);
    }
    function end() {
        dismiss();
    }
    function dismiss() {
        if (shown && phase !== "closing") {
            phase = "closing";
            closeTime = clock;
            closeStage = 0;
            followup = false;
            for (const c of cards)
                c.content.to(0, 0.24, 1);
        }
    }

    // ── internals ─────────────────────────────────────────────
    function setLabel(c, l) {
        if (c.label !== l)
            c.labelAt = clock;
        c.label = l;
    }
    function clearCard(c) {
        c.role = "";
        c.retiring = c.orb = c.thinking = c.streaming = c.muted = false;
        c.text = c.placeholder = c.tag = c.label = "";
        c.glow = c.glowTarget = 0;
        c.sweep = -9;
        c.words.clear();
        c.pending = [];
        for (const s of c.springs)
            s.snap(0);
    }
    function resetAll() {
        for (const c of cards)
            clearCard(c);
        for (const s of [d1r, d2r, dropCore])
            s.snap(0);
        live = bot = null;
        followup = false;
    }
    function spawn(role) {
        let c = cards.find(x => !x.active);
        if (!c)
            c = cards.reduce((a, b) => a.seq < b.seq ? a : b);
        clearCard(c);
        c.role = role;
        c.seq = ++seq;
        c.riseAt = c.roleAt = c.labelAt = c.nextAt = clock;
        return c;
    }
    function stack() {
        return cards.filter(c => c.active && !c.retiring).sort((a, b) => b.seq - a.seq);
    }
    function hasHistory() {
        return stack().some(c => c.role === "you" || c.role === "hermes");
    }
    // Orb → card. The orb's body becomes the tail droplet; the card lifts off it.
    function rise(c) {
        c.orb = false;
        c.riseAt = clock;
        d1r.snap(Math.max(c.hw.value, 1));
        d1r.to(12.5, 0.62, 0.6);
        c.morph.to(1, 0.55, 1);
    }
    function retire(c) {
        c.retiring = true;
        c.content.to(0, 0.2, 1);
        c.by.to(c.by.value - c.hh.value - 16, 0.5, 1);
        for (const s of [c.hw, c.hh, c.rr])
            s.to(0, 0.45, 1);
    }

    function tick(dt) {
        if (width <= 0 || height <= 0)
            return;
        if (placePending) {
            placePending = false;
            for (const c of cards)
                if (c.orb) {
                    c.cx.snap(anchorX);
                    c.by.snap(anchorY);
                }
        }
        dt = Math.min(dt, 1 / 30);
        clock += dt;

        const listening = live && !live.orb && live.label === "Listening" || live && live.orb || followup;
        const db = 20 * Math.log10(Math.max(level, 1e-5));
        const lt = listening ? Math.max(0, Math.min(1, (db + 58) / 34)) : 0;
        lvl += (lt - lvl) * (1 - Math.exp(-dt * (lt > lvl ? 20 : 7)));

        const busy = cards.some(c => c.active && c.thinking);
        glowPhase += dt * (busy ? 0.45 : 0.05 + 0.12 * lvl);
        flash *= Math.exp(-dt * 4.5);
        if (rippleT >= 0) {
            rippleT += dt;
            if (rippleT > 1.4)
                rippleT = -1;
        }
        if (followup) {
            followLeft = Math.max(0, followLeft - dt);
        }

        for (const c of cards) {
            if (!c.active)
                continue;
            if (c.role === "live")
                c.glowTarget = c.label === "Listening" ? (c.orb ? 0.45 : 0.2 + 0.8 * lvl)
                             : c.label === "Transcribing" ? 0.5 : 0;
            c.glow += (c.glowTarget - c.glow) * (1 - Math.exp(-dt * (c.glowTarget > c.glow ? 8 : 2.6)));
            if (c.sweep > -5) {
                c.sweep += dt * 2.4;
                if (c.sweep > 2.2)
                    c.sweep = -9;
            }
            drainWords(c);
            if (c.retiring && c.hw.value < 0.5 && c.hw.target === 0)
                clearCard(c);
        }

        if (phase === "talk") {
            if (closeAt >= 0 && clock > closeAt)
                dismiss();
            layout();
        } else if (phase === "closing") {
            closing();
        }

        let m = 0;
        for (const c of cards)
            if (c.active)
                for (const s of c.springs) {
                    s.step(dt);
                    m = Math.max(m, Math.abs(s.velocity) * dt);
                }
        for (const s of [d1r, d2r, dropCore])
            s.step(dt);
        motion = m;
        updateBox();
        frame();
    }

    // The glass parameters for the plugin, one line in the order plugin/main.cpp's PARAM expects.
    function glassLine() {
        const g = glass;
        const v = q => [q.x, q.y, q.z, q.w];
        const n = [g.x, g.y, g.width, g.height,
                   ...v(g.card0), ...v(g.card1), ...v(g.card2), ...v(g.card3),
                   ...v(g.prop0), ...v(g.prop1), ...v(g.prop2), ...v(g.prop3),
                   ...v(g.drop1), ...v(g.drop2),
                   g.goo, g.refraction, g.glowPhase, g.flash, ...v(g.ripple), g.shadow, g.opacity];
        return "G " + n.map(x => Number.isFinite(x) ? x.toFixed(3) : "0").join(" ") + "\n";
    }

    function layout() {
        let bottom = bottomY;
        let shown = 0;
        for (const c of stack()) {
            if (c.orb) {
                c.cx.to(anchorX, 0.4, 0.8);
                c.by.to(anchorY + 30, 0.36, 0.52);
                if (clock - c.riseAt > 0.3)
                    rise(c);
                continue;
            }
            if (shown >= 3 || shown > 0 && bottom - c.th < height * 0.08) {
                retire(c);
                continue;
            }
            shown++;
            const fresh = clock - c.riseAt < 0.6;
            const r = fresh ? 0.58 : 0.42, z = fresh ? 0.74 : 0.86;
            c.cx.to(anchorX, r, z);
            c.by.to(bottom, fresh ? 0.6 : r, fresh ? 0.76 : z);
            c.hw.to(c.tw / 2, r, z);
            c.hh.to(c.th / 2, fresh ? 0.52 : r, fresh ? 0.8 : z);
            c.rr.to(Math.min(cornerR, c.th / 2), r, z);
            if (clock - c.riseAt > 0.16 && c.content.target < 1)
                c.content.to(1, 0.42, 1);
            bottom -= c.th + stackGap;
        }
        if (shown > 0 && d2r.target < 6 && stack().some(c => !c.orb && clock - c.riseAt > 0.2))
            d2r.to(6.5, 0.7, 0.55);
    }

    function closing() {
        const t = clock - closeTime;
        const st = stack();
        if (closeStage === 0 && t > 0.09) {
            closeStage = 1;
            // Every card sinks into the droplet, newest first, and they merge on the way.
            st.forEach((c, i) => {
                c.cx.to(anchorX, 0.44, 0.84);
                c.by.to(anchorY + 16, 0.44 + i * 0.08, 0.84);
                for (const s of [c.hw, c.hh, c.rr])
                    s.to(16, 0.44 + i * 0.08, 0.84);
                c.morph.to(0, 0.4, 1);
            });
            d1r.to(16, 0.4, 0.8);
            d2r.to(0, 0.3, 1);
            dropCore.to(0, 0.3, 1);
        } else if (closeStage === 1 && t > 0.42 + 0.08 * st.length) {
            closeStage = 2;
            for (const c of cards)
                for (const s of [c.hw, c.hh, c.rr])
                    s.to(0, 0.3, 1);
            d1r.to(0, 0.3, 1);
        } else if (closeStage === 2 && cards.every(c => c.hw.value < 0.4) && d1r.value < 0.4) {
            closeStage = 3;
            resetAll();
            phase = "hidden";
            closed();
        }
    }

    // Words diff. A word that changed in place re-blurs at once; new words queue and are drained by
    // drainWords() at a reading cadence, so layout, card size and the caret only ever include words
    // that are actually showing. While streaming, the trailing half-typed word is held back.
    function setWords(c, t, streaming) {
        let ws = t.split(/\s+/).filter(w => w.length);
        if (streaming && ws.length && !/\s$/.test(t))
            ws = ws.slice(0, -1);
        const m = c.words;
        for (let i = 0; i < Math.min(ws.length, m.count); i++)
            if (m.get(i).w !== ws[i])
                m.set(i, { w: ws[i], born: clock });
        if (m.count > ws.length)
            m.remove(ws.length, m.count - ws.length);
        c.pending = ws.slice(m.count);
        c.paced = streaming;
    }
    // ~20 words/s while streaming, quicker when behind: a backlog of q words drains at q/0.25 s, so
    // the visible text trails even a very fast stream by about a quarter second.
    function drainWords(c) {
        if (!c.pending.length)
            return;
        const q = c.pending.slice();
        c.nextAt = Math.max(c.nextAt, clock - 1 / 30);
        while (q.length && c.nextAt <= clock) {
            c.words.append({ w: q.shift(), born: clock });
            c.nextAt += Math.min(c.paced ? 0.05 : 0.03, 0.25 / Math.max(1, q.length));
        }
        c.pending = q;
    }

    function lerp(a, b, t) { return a + (b - a) * t; }
    function ease(p) { return 1 - Math.pow(1 - Math.max(0, Math.min(1, p)), 3); }
    function breath(c) { return c.role === "live" && c.label === "Listening" ? 3 * lvl : 0; }
    function cardVec(c) {
        if (!c.active)
            return Qt.vector4d(0, 0, 0, 0);
        const b = breath(c);
        return Qt.vector4d(c.cx.value + c.shake.value, c.by.value - c.hh.value,
                           Math.max(0, c.hw.value + b), Math.max(0, c.hh.value + b * 0.6));
    }
    function propVec(c) {
        return Qt.vector4d(Math.max(0, c.rr.value + breath(c) * 0.6), c.glow, Math.max(0, Math.min(1, c.morph.value)), c.sweep);
    }

    readonly property real rippleR: 24 + 460 * (1 - Math.pow(1 - Math.min(1, Math.max(0, rippleT) / 1.4), 3))
    readonly property real rippleAmt: rippleT < 0 ? 0 : Math.pow(1 - rippleT / 1.4, 2) * Math.min(1, rippleT * 8)

    // Bounding box of everything the shader draws, plus room for shadow and glow.
    property rect box: Qt.rect(0, 0, 1, 1)
    function updateBox() {
        let x0 = anchorX - 40, x1 = anchorX + 40, y0 = anchorY - 40, y1 = anchorY + 40;
        for (const c of cards) {
            if (!c.active || c.hw.value < 0.05)
                continue;
            x0 = Math.min(x0, c.cx.value + c.shake.value - c.hw.value - 4);
            x1 = Math.max(x1, c.cx.value + c.shake.value + c.hw.value + 4);
            y0 = Math.min(y0, c.by.value - 2 * c.hh.value - 4);
            y1 = Math.max(y1, c.by.value + 4);
        }
        if (rippleAmt > 0) {
            x0 = Math.min(x0, anchorX - rippleR - 60);
            x1 = Math.max(x1, anchorX + rippleR + 60);
            y0 = Math.min(y0, anchorY - rippleR - 60);
            y1 = Math.max(y1, anchorY + rippleR + 60);
        }
        const m = 84;
        x0 = Math.max(0, x0 - m);
        y0 = Math.max(0, y0 - m);
        x1 = Math.min(width, x1 + m);
        y1 = Math.min(height, y1 + m);
        box = Qt.rect(x0, y0, Math.max(1, x1 - x0), Math.max(1, y1 - y0));
    }

    Text { id: probe; visible: false; font.family: root.display; font.pixelSize: 24; font.weight: Font.Medium }
    TextMetrics { id: spaceMetrics; font: probe.font; text: "a a" }
    TextMetrics { id: aMetrics; font: probe.font; text: "aa" }
    readonly property real wordGap: spaceMetrics.advanceWidth - aMetrics.advanceWidth

    // ── backdrop textures ─────────────────────────────────────
    ShaderEffectSource {
        id: sharpSrc
        anchors.fill: parent
        sourceItem: root.backdrop
        hideSource: root.hideBackdrop
        visible: false
    }

    // ── the glass ─────────────────────────────────────────────
    ShaderEffect {
        id: glass
        x: root.box.x
        y: root.box.y
        width: root.box.width
        height: root.box.height
        visible: root.shown && !root.compositorGlass
        opacity: root.phase === "closing" && root.closeStage >= 2
            ? Math.min(1, Math.max(d1r.value, ...root.cards.map(c => c.hw.value)) / 10) : 1

        property point itemSize: Qt.point(width, height)
        property point origin: Qt.point(x, y)
        property point screenSize: Qt.point(root.width, root.height)
        property vector4d card0: root.cardVec(c0)
        property vector4d card1: root.cardVec(c1)
        property vector4d card2: root.cardVec(c2)
        property vector4d card3: root.cardVec(c3)
        property vector4d prop0: root.propVec(c0)
        property vector4d prop1: root.propVec(c1)
        property vector4d prop2: root.propVec(c2)
        property vector4d prop3: root.propVec(c3)
        property vector4d drop1: Qt.vector4d(root.anchorX, root.anchorY,
            Math.max(0, d1r.value * (1 + 0.18 * root.lvl * dropCore.value)), Math.max(0, Math.min(1, dropCore.value)))
        property vector4d drop2: Qt.vector4d(root.anchorX - 19, root.anchorY + 27, Math.max(0, d2r.value), 0)
        property real goo: 30
        property real refraction: 0.75
        property real glowPhase: root.glowPhase
        property real flash: root.flash
        property vector4d ripple: Qt.vector4d(root.anchorX, root.anchorY, root.rippleR, root.rippleAmt)
        property real shadow: Math.min(1, Math.max(d1r.value, ...root.cards.map(c => c.hw.value)) / 24)
        property real hasBackdrop: root.backdropReady ? 1 : 0
        property real live: root.liveBackdrop ? 1 : 0
        property real motion: root.motion
        property var sharpTex: sharpSrc

        fragmentShader: Qt.resolvedUrl("shaders/glass.frag.qsb")
    }

    // Follow-up countdown: a hairline ring around the listening droplet.
    Shape {
        anchors.fill: parent
        visible: dropCore.value > 0.01
        opacity: dropCore.value * 0.8
        preferredRendererType: Shape.CurveRenderer
        ShapePath {
            strokeColor: Qt.rgba(1, 1, 1, 0.55)
            strokeWidth: 1.5
            fillColor: "transparent"
            capStyle: ShapePath.RoundCap
            PathAngleArc {
                centerX: root.anchorX
                centerY: root.anchorY
                radiusX: d1r.value + 7
                radiusY: d1r.value + 7
                startAngle: -90
                sweepAngle: 360 * root.followLeft / root.followWindow
            }
        }
    }

    // Shimmering text (transcribing, thinking).
    component ShimmerText: Item {
        id: st
        property string text
        property font font
        property color base
        property bool on
        implicitWidth: baseText.implicitWidth
        implicitHeight: baseText.implicitHeight
        Text { id: baseText; text: st.text; font: st.font; color: st.base }
        Text { id: hiText; anchors.fill: baseText; text: st.text; font: st.font; color: "white"; visible: false }
        Item {
            id: mask
            anchors.fill: baseText
            visible: false
            layer.enabled: true
            Rectangle {
                width: Math.max(46, mask.height * 2.4)
                height: parent.height
                x: -width + ((root.clock * 110) % (mask.width + width * 2))
                gradient: Gradient {
                    orientation: Gradient.Horizontal
                    GradientStop { position: 0; color: "transparent" }
                    GradientStop { position: 0.5; color: "white" }
                    GradientStop { position: 1; color: "transparent" }
                }
            }
        }
        MultiEffect {
            anchors.fill: baseText
            source: hiText
            maskEnabled: true
            maskSource: mask
            visible: st.on
        }
    }

    // ── card contents, each clipped to its glass ──────────────
    Repeater {
        model: root.cards
        Item {
            id: view
            required property var modelData
            readonly property var card: modelData
            readonly property bool hermes: card.role === "hermes"
            readonly property string body: card.text || card.placeholder
            readonly property real flowW: Math.max(0, card.tw - root.padX * 2)
            readonly property real pitch: root.lineH + root.wordGap
            // your words keep their last few lines (a long ramble or music caught by the mic)
            readonly property real maxBodyH: (hermes ? root.maxLines : 4) * pitch - root.wordGap
            readonly property real bodyH: Math.min(maxBodyH, Math.max(root.lineH, flow.implicitHeight))
            // A streaming reply opens to full width at once so words never reflow mid-sentence.
            readonly property real wantW: view.hermes && card.streaming && !card.thinking ? root.maxW
                : Math.max(view.hermes && card.thinking ? 260 : root.minW,
                           Math.min(root.maxW, metrics.advanceWidth + root.padX * 2 + 6))
            readonly property real wantH: root.padTop + root.headerH + root.gap + bodyH + root.padBottom

            TextMetrics { id: metrics; font: probe.font; text: view.body }
            Binding { target: view.card; property: "tw"; value: view.wantW }
            Binding { target: view.card; property: "th"; value: view.wantH }

            Item {
                id: clipBox
                x: view.card.cx.value + view.card.shake.value - view.card.hw.value
                y: view.card.by.value - 2 * view.card.hh.value
                width: Math.max(0, 2 * view.card.hw.value)
                height: Math.max(0, 2 * view.card.hh.value)
                clip: true
                visible: view.card.active && view.card.content.value > 0.002

                Item {
                    id: inner
                    x: view.card.hw.value - view.card.tw / 2
                    y: 2 * view.card.hh.value - view.card.th
                    width: view.card.tw
                    height: view.card.th
                    opacity: Math.min(1, view.card.content.value * 1.25)
                    scale: 0.965 + 0.035 * view.card.content.value
                    transformOrigin: Item.Bottom
                    layer.enabled: view.card.content.value < 0.995
                    layer.effect: MultiEffect { blurEnabled: true; blurMax: 24; blur: Math.max(0, 1 - view.card.content.value) }

                    // header glyph: live waveform, or Hermes's marble
                    Row {
                        id: wave
                        x: root.padX
                        y: root.padTop
                        height: root.headerH
                        spacing: 2.5
                        visible: view.card.role === "live"
                        Repeater {
                            model: 5
                            Rectangle {
                                required property int index
                                readonly property real env: [0.5, 0.82, 1, 0.78, 0.46][index]
                                readonly property real amp: view.card.label === "Listening"
                                    ? root.lvl * env * (0.62 + 0.38 * Math.sin(root.clock * 8.5 + index * 1.4))
                                    : view.card.label === "Transcribing"
                                        ? 0.32 * (0.5 + 0.5 * Math.sin(root.clock * 7 - index * 0.95))
                                        : 0
                                width: 3
                                height: 3 + 14 * Math.max(0, amp)
                                radius: 1.5
                                anchors.verticalCenter: parent.verticalCenter
                                color: Qt.rgba(1, 1, 1, 0.9)
                            }
                        }
                    }
                    Rectangle {
                        id: marble
                        x: root.padX
                        y: root.padTop + (root.headerH - height) / 2
                        width: 12
                        height: 12
                        radius: 6
                        visible: view.hermes
                        rotation: root.clock * (view.card.thinking ? 220 : 40)
                        gradient: Gradient {
                            orientation: Gradient.Horizontal
                            GradientStop { position: 0; color: "#bc82f3" }
                            GradientStop { position: 0.45; color: "#f5b9ea" }
                            GradientStop { position: 0.7; color: "#8d9fff" }
                            GradientStop { position: 1; color: "#ffba71" }
                        }
                        Rectangle {
                            anchors.fill: parent
                            radius: 6
                            color: "transparent"
                            border.width: 1
                            border.color: Qt.rgba(1, 1, 1, 0.45)
                        }
                    }

                    Item {
                        id: labelBox
                        x: view.card.role === "live" ? wave.x + wave.width + 9
                         : view.hermes ? marble.x + marble.width + 8 : root.padX
                        y: root.padTop
                        height: root.headerH
                        width: label.implicitWidth
                        readonly property real p: root.ease((root.clock - view.card.labelAt) / 0.35)
                        opacity: p
                        transform: Translate { y: 4 * (1 - labelBox.p) }
                        ShimmerText {
                            id: label
                            anchors.verticalCenter: parent.verticalCenter
                            text: view.card.label
                            font.family: root.textFace
                            font.pixelSize: 13
                            font.weight: Font.DemiBold
                            font.letterSpacing: -0.08
                            base: Qt.rgba(1, 1, 1, view.hermes ? 0.62 : 0.5)
                            on: view.card.label === "Transcribing"
                        }
                    }

                    Text {
                        anchors.right: parent.right
                        anchors.rightMargin: root.padX
                        y: root.padTop
                        height: root.headerH
                        verticalAlignment: Text.AlignVCenter
                        text: view.card.tag
                        font.family: root.textFace
                        font.pixelSize: 13
                        font.weight: Font.Medium
                        color: Qt.rgba(1, 1, 1, 0.3)
                    }

                    Item {
                        id: bodyBox
                        x: root.padX
                        y: root.padTop + root.headerH + root.gap
                        width: view.flowW
                        height: view.bodyH
                        clip: flow.implicitHeight > view.maxBodyH
                        // you: your words settle back once Hermes takes over
                        opacity: view.card.role === "you" ? 1 - 0.3 * root.ease((root.clock - view.card.roleAt) / 0.5) : 1

                        Flow {
                            id: flow
                            width: view.flowW
                            y: Math.min(0, view.bodyH - implicitHeight)   // long replies keep the newest line in view
                            spacing: root.wordGap

                            Repeater {
                                model: view.card.words
                                Text {
                                    id: word
                                    required property string w
                                    required property real born
                                    readonly property real p: Math.max(0, Math.min(1, (root.clock - born) / 0.5))
                                    readonly property real e: root.ease(p)
                                    text: w
                                    width: Math.min(implicitWidth, view.flowW)
                                    elide: Text.ElideRight
                                    height: root.lineH
                                    verticalAlignment: Text.AlignVCenter
                                    font: probe.font
                                    color: view.card.muted ? Qt.rgba(1, 1, 1, 0.55) : root.ink
                                    opacity: Math.min(1, p * 2.4)
                                    transform: Translate { y: 7 * (1 - word.e) }
                                    layer.enabled: word.p < 1
                                    layer.effect: MultiEffect { blurEnabled: true; blurMax: 14; blur: 1 - word.e }
                                }
                            }

                            ShimmerText {
                                visible: view.card.words.count === 0
                                height: root.lineH
                                text: view.card.placeholder
                                font: probe.font
                                base: Qt.rgba(1, 1, 1, view.card.muted ? 0.55
                                    : view.card.thinking ? 0.34 : 0.34 + 0.08 * Math.sin(root.clock * 2.6))
                                on: view.card.thinking
                            }

                            Item {
                                width: 2
                                height: root.lineH
                                visible: view.card.words.count > 0
                                    && (view.card.role === "live" && view.card.label === "Listening" || view.card.streaming)
                                Rectangle {
                                    width: 2
                                    height: 24
                                    radius: 1
                                    anchors.centerIn: parent
                                    color: "white"
                                    opacity: 0.25 + 0.75 * Math.pow(0.5 + 0.5 * Math.cos(root.clock * Math.PI * 2 / 1.05), 2)
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
