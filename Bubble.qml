import QtQuick
import QtQuick.Effects

// Liquid-glass voice bubble. A glass droplet lands where the wake word was heard, the bubble
// rises out of it (gooey neck, then the droplet stays behind as a tail), words blur in as they
// are transcribed, and on close the bubble sinks back into the droplet and evaporates.
//
// All motion is springs and clock-driven curves advanced by tick(), so the headless harness can
// step it frame by frame. `backdrop` is the screen behind the overlay (a ScreencopyView live,
// the fake desktop in tests); the glass shader refracts it.
Item {
    id: root

    property Item backdrop: null
    property bool backdropReady: backdrop !== null
    property bool hideBackdrop: false
    property bool manual: false
    property real level: 0           // raw mic RMS from the engine
    property real holdDone: 5.0
    property real holdCancel: 1.9

    // hidden | wake | listening | finishing | done | cancel | closing
    property string phase: "hidden"
    property string keyword: ""
    property string transcript: ""
    readonly property bool shown: phase !== "hidden"

    signal closed()

    // ── layout ────────────────────────────────────────────────
    readonly property real anchorX: width / 2
    readonly property real anchorY: height * 0.8
    readonly property real bottomY: anchorY - 31     // bubble's bottom edge rests here
    readonly property real maxW: Math.min(720, width * 0.5)
    readonly property real minW: 360
    readonly property real padX: 24
    readonly property real padTop: 17
    readonly property real padBottom: 21
    readonly property real headerH: 18
    readonly property real gap: 9
    readonly property real lineH: 30
    readonly property real cornerR: 28
    readonly property string display: "SF Pro Display"
    readonly property string textFace: "SF Pro Text"
    readonly property color ink: Qt.rgba(1, 1, 1, 0.96)

    readonly property real targetW: Math.max(minW, Math.min(maxW, metrics.advanceWidth + padX * 2 + 6))
    readonly property real targetH: padTop + headerH + gap + Math.max(lineH, flow.implicitHeight) + padBottom

    // ── clock-driven state ────────────────────────────────────
    property real clock: 0
    property real phaseTime: 0
    property int closeStage: 0
    property real lvl: 0
    property real glowAmt: 0
    property real glowPhase: 0
    property real flash: 0
    property real sweepPos: -9
    property real rippleT: -1
    property real labelAt: 0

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

    Spring { id: cx }
    Spring { id: by }               // bottom edge of the bubble
    Spring { id: hw }
    Spring { id: hh }
    Spring { id: rr }
    Spring { id: d1r }
    Spring { id: d2r }
    Spring { id: morph; epsilon: 0.001 }
    Spring { id: content; epsilon: 0.001 }
    Spring { id: shake; epsilon: 0.05 }
    readonly property var springs: [cx, by, hw, hh, rr, d1r, d2r, morph, content, shake]

    readonly property real cy: by.value - hh.value
    readonly property real sx: cx.value + shake.value

    FrameAnimation {
        running: root.shown && !root.manual
        onTriggered: root.tick(frameTime)
    }

    // ── public API ────────────────────────────────────────────
    function wake(kw) {
        keyword = (kw || "hey_hermes").replace(/_/g, " ");
        transcript = "";
        setWords("");
        const fresh = phase === "hidden" || phase === "closing" && closeStage > 1;
        if (fresh) {
            for (const s of springs)
                s.snap(0);
            placePending = true;     // snapped in tick() once the window has a size
            rippleT = 0;
        }
        setPhase("wake");
        closeStage = 0;
        cx.to(anchorX, 0.4, 0.8);
        wakeBottom = 30;
        hw.to(30, 0.36, 0.52);
        hh.to(30, 0.36, 0.52);
        rr.to(30, 0.36, 0.52);
        by.to(anchorY + wakeBottom, 0.36, 0.52);
        d1r.to(0, 0.3, 1);
        d2r.to(0, 0.3, 1);
        morph.to(0, 0.4, 1);
        content.to(0, 0.2, 1);
        flash = 1;
    }
    function partial(t) {
        if (phase === "wake")
            rise();
        if (phase === "listening") {
            transcript = t;
            setWords(t);
        }
    }
    function finishing() {
        if (phase === "wake")
            rise();
        if (phase === "listening")
            setPhase("finishing");
    }
    function finalText(t, cancelled) {
        if (!shown || phase === "closing")
            return;
        if (phase === "wake")
            rise();
        if (cancelled) {
            setPhase("cancel");
            if (!transcript)
                setWords("");
            shake.velocity = 720;
        } else {
            transcript = t;
            setWords(t);
            setPhase("done");
            sweepPos = -1.7;
            flash = Math.max(flash, 0.3);
        }
    }
    function dismiss() {
        if (shown && phase !== "closing") {
            setPhase("closing");
            closeStage = 0;
            content.to(0, 0.24, 1);
        }
    }

    // ── internals ─────────────────────────────────────────────
    function setPhase(p) {
        if (p !== phase)
            labelAt = clock;
        phase = p;
        phaseTime = 0;
    }

    // Orb → bubble. The orb's body becomes the tail droplet; the bubble lifts off it.
    function rise() {
        setPhase("listening");
        d1r.snap(Math.max(hw.value, 1));
        d1r.to(12.5, 0.62, 0.6);
        by.to(bottomY, 0.6, 0.76);
        hw.to(targetW / 2, 0.58, 0.72);
        hh.to(targetH / 2, 0.52, 0.8);
        rr.to(Math.min(cornerR, targetH / 2), 0.5, 0.85);
        morph.to(1, 0.55, 1);
    }

    // A freshly mapped layer surface can be 0×0 when the wake lands, so place the orb on the
    // first tick with a real size, and keep following the anchor (monitor/resolution changes).
    property bool placePending: false
    property real wakeBottom: 30

    function tick(dt) {
        if (width <= 0 || height <= 0)
            return;
        if (placePending) {
            placePending = false;
            cx.snap(anchorX);
            by.snap(anchorY);
        }
        cx.target = anchorX;
        if (phase === "wake")
            by.target = anchorY + wakeBottom;
        else if (phase !== "closing")
            by.target = bottomY;
        dt = Math.min(dt, 1 / 30);
        clock += dt;
        phaseTime += dt;

        const db = 20 * Math.log10(Math.max(level, 1e-5));
        const lt = phase === "listening" ? Math.max(0, Math.min(1, (db + 58) / 34)) : 0;
        lvl += (lt - lvl) * (1 - Math.exp(-dt * (lt > lvl ? 20 : 7)));

        const gt = phase === "listening" ? 0.2 + 0.8 * lvl
                 : phase === "finishing" ? 0.5
                 : phase === "wake" ? 0.45 : 0;
        glowAmt += (gt - glowAmt) * (1 - Math.exp(-dt * (gt > glowAmt ? 8 : 2.6)));
        glowPhase += dt * (phase === "finishing" ? 0.5 : 0.05 + 0.12 * lvl);
        flash *= Math.exp(-dt * 4.5);
        if (sweepPos > -5) {
            sweepPos += dt * 2.4;
            if (sweepPos > 2.2)
                sweepPos = -9;
        }
        if (rippleT >= 0) {
            rippleT += dt;
            if (rippleT > 1.4)
                rippleT = -1;
        }

        switch (phase) {
        case "wake":
            if (phaseTime > 0.3)
                rise();
            break;
        case "listening":
        case "finishing":
        case "done":
        case "cancel":
            if (phaseTime > 0.16 && content.target < 1)
                content.to(1, 0.42, 1);
            if (d2r.target < 6 && (phase !== "listening" || phaseTime > 0.2))
                d2r.to(6.5, 0.7, 0.55);
            if (phase !== "listening" || phaseTime > 0.6) {
                // settled: follow text size with a calmer spring
                hw.to(targetW / 2, 0.42, 0.86);
                hh.to(targetH / 2, 0.42, 0.86);
                rr.to(Math.min(cornerR, targetH / 2), 0.42, 0.86);
            }
            if (phase === "done" && phaseTime > holdDone || phase === "cancel" && phaseTime > holdCancel)
                dismiss();
            break;
        case "closing":
            if (closeStage === 0 && phaseTime > 0.09) {
                closeStage = 1;
                by.to(anchorY + 20, 0.44, 0.84);
                hw.to(20, 0.44, 0.84);
                hh.to(20, 0.44, 0.84);
                rr.to(20, 0.44, 0.84);
                d1r.to(16, 0.4, 0.8);
                d2r.to(0, 0.3, 1);
                morph.to(0, 0.4, 1);
            } else if (closeStage === 1 && phaseTime > 0.42) {
                closeStage = 2;
                for (const s of [hw, hh, rr, d1r])
                    s.to(0, 0.3, 1);
            } else if (closeStage === 2 && hw.value < 0.4 && d1r.value < 0.4) {
                closeStage = 3;
                phase = "hidden";
                closed();
            }
            break;
        }

        for (const s of springs)
            s.step(dt);
    }

    // ── words (diffed; changed or new words blur in, staggered) ──
    ListModel { id: words }
    function setWords(t) {
        const ws = t.split(/\s+/).filter(w => w.length);
        let k = 0;
        for (let i = 0; i < Math.min(ws.length, words.count); i++)
            if (words.get(i).w !== ws[i])
                words.set(i, { w: ws[i], born: clock + 0.03 * k++ });
        for (let i = words.count; i < ws.length; i++)
            words.append({ w: ws[i], born: clock + 0.035 * k++ });
        if (words.count > ws.length)
            words.remove(ws.length, words.count - ws.length);
    }

    Text { id: probe; visible: false; font.family: root.display; font.pixelSize: 24; font.weight: Font.Medium }
    TextMetrics { id: metrics; font: probe.font; text: root.transcript || placeholder.text }
    TextMetrics { id: spaceMetrics; font: probe.font; text: "a a" }
    TextMetrics { id: aMetrics; font: probe.font; text: "aa" }

    // ── backdrop textures ─────────────────────────────────────
    ShaderEffectSource {
        id: sharpSrc
        anchors.fill: parent
        sourceItem: root.backdrop
        hideSource: root.hideBackdrop
        visible: false
    }
    ShaderEffectSource {
        id: smallSrc
        anchors.fill: parent
        sourceItem: root.backdrop
        hideSource: root.hideBackdrop
        textureSize: Qt.size(Math.max(1, root.width / 2), Math.max(1, root.height / 2))
        visible: false
    }
    MultiEffect {
        id: blurFx
        anchors.fill: parent
        source: smallSrc
        blurEnabled: true
        blur: 1
        blurMax: 32
        autoPaddingEnabled: false
    }
    ShaderEffectSource {
        id: blurSrc
        anchors.fill: parent
        sourceItem: blurFx
        hideSource: true
        visible: false
    }

    // ── the glass ─────────────────────────────────────────────
    readonly property real rippleR: 24 + 460 * (1 - Math.pow(1 - Math.min(1, Math.max(0, rippleT) / 1.4), 3))
    readonly property real rippleAmt: rippleT < 0 ? 0 : Math.pow(1 - rippleT / 1.4, 2) * Math.min(1, rippleT * 8)
    readonly property real breath: 3 * lvl

    ShaderEffect {
        id: glass
        readonly property real m: 84
        readonly property real x0: Math.max(0, Math.min(root.sx - hw.value - 4, root.anchorX - 40, root.rippleAmt > 0 ? root.anchorX - root.rippleR - 60 : 1e9) - m)
        readonly property real y0: Math.max(0, Math.min(root.cy - hh.value - 4, root.rippleAmt > 0 ? root.anchorY - root.rippleR - 60 : 1e9) - m)
        readonly property real x1: Math.min(root.width, Math.max(root.sx + hw.value + 4, root.anchorX + 40, root.rippleAmt > 0 ? root.anchorX + root.rippleR + 60 : -1e9) + m)
        readonly property real y1: Math.min(root.height, Math.max(root.anchorY + 40, root.rippleAmt > 0 ? root.anchorY + root.rippleR + 60 : -1e9) + m)
        x: x0
        y: y0
        width: Math.max(1, x1 - x0)
        height: Math.max(1, y1 - y0)
        visible: root.shown && (hw.value > 0.05 || d1r.value > 0.05 || root.rippleAmt > 0)
        // evaporate: fade the last few pixels instead of leaving a speck
        opacity: root.phase === "closing" && root.closeStage >= 2 ? Math.min(1, Math.max(hw.value, d1r.value) / 10) : 1

        property point itemSize: Qt.point(width, height)
        property point origin: Qt.point(x, y)
        property point screenSize: Qt.point(root.width, root.height)
        property vector4d rect: Qt.vector4d(root.sx, root.cy, Math.max(0, hw.value + root.breath), Math.max(0, hh.value + root.breath * 0.6))
        property real radius: Math.max(0, rr.value + root.breath * 0.6)
        property real cornerN: 2 + 0.7 * Math.max(0, Math.min(1, morph.value))
        property vector4d drop1: Qt.vector4d(root.anchorX, root.anchorY, Math.max(0, d1r.value), 0)
        property vector4d drop2: Qt.vector4d(root.anchorX - 19, root.anchorY + 27, Math.max(0, d2r.value), 0)
        property real goo: 30
        property real bezel: root.lerp(30, 15, Math.max(0, Math.min(1, morph.value)))
        property real refraction: 0.75
        property real darken: Math.max(0, Math.min(1, morph.value))
        property real glow: root.glowAmt
        property real glowPhase: root.glowPhase
        property real sweep: root.sweepPos
        property real flash: root.flash
        property vector4d ripple: Qt.vector4d(root.anchorX, root.anchorY, root.rippleR, root.rippleAmt)
        property real shadow: Math.min(1, Math.max(hw.value, d1r.value) / 24) * (0.55 + 0.45 * Math.max(0, Math.min(1, morph.value)))
        property real hasBackdrop: root.backdropReady ? 1 : 0
        property real core: Math.max(0, 1 - Math.max(0, Math.min(1, morph.value)) * 1.6)
        property var sharpTex: sharpSrc
        property var blurTex: blurSrc

        fragmentShader: Qt.resolvedUrl("shaders/glass.frag.qsb")
    }

    function lerp(a, b, t) { return a + (b - a) * t; }
    function ease(p) { return 1 - Math.pow(1 - Math.max(0, Math.min(1, p)), 3); }

    // ── content, clipped to the glass ─────────────────────────
    Item {
        id: clipBox
        x: root.sx - hw.value
        y: by.value - 2 * hh.value
        width: Math.max(0, 2 * hw.value)
        height: Math.max(0, 2 * hh.value)
        clip: true
        visible: content.value > 0.002

        Item {
            id: inner
            x: hw.value - root.targetW / 2
            y: 2 * hh.value - root.targetH
            width: root.targetW
            height: root.targetH
            opacity: Math.min(1, content.value * 1.25)
            scale: 0.965 + 0.035 * content.value
            transformOrigin: Item.Bottom
            layer.enabled: content.value < 0.995
            layer.effect: MultiEffect { blurEnabled: true; blurMax: 24; blur: Math.max(0, 1 - content.value) }

            // header: live waveform glyph, state label, wake phrase
            Row {
                id: wave
                x: root.padX
                y: root.padTop
                height: root.headerH
                spacing: 2.5
                Repeater {
                    model: 5
                    Rectangle {
                        required property int index
                        readonly property real env: [0.5, 0.82, 1, 0.78, 0.46][index]
                        readonly property real amp: root.phase === "listening"
                            ? root.lvl * env * (0.62 + 0.38 * Math.sin(root.clock * 8.5 + index * 1.4))
                            : root.phase === "finishing"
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

            Item {
                id: labelBox
                x: wave.x + wave.width + 9
                y: root.padTop
                height: root.headerH
                width: label.implicitWidth
                readonly property real p: root.ease((root.clock - root.labelAt) / 0.35)
                opacity: p
                transform: Translate { y: 4 * (1 - labelBox.p) }

                Text {
                    id: label
                    anchors.verticalCenter: parent.verticalCenter
                    text: ({ wake: "Listening", listening: "Listening", finishing: "Transcribing",
                             done: "Got it", cancel: "No speech", closing: "", hidden: "" })[root.phase] ?? ""
                    font.family: root.textFace
                    font.pixelSize: 13
                    font.weight: Font.DemiBold
                    font.letterSpacing: -0.08
                    color: Qt.rgba(1, 1, 1, 0.5)
                }
                // shimmer while transcribing
                Text {
                    id: labelHi
                    anchors.fill: label
                    text: label.text
                    font: label.font
                    color: "white"
                    visible: false
                }
                Item {
                    id: shimmerMask
                    anchors.fill: label
                    visible: false
                    layer.enabled: true
                    Rectangle {
                        width: 46
                        height: parent.height
                        x: -width + ((root.clock * 95) % (shimmerMask.width + width * 2))
                        gradient: Gradient {
                            orientation: Gradient.Horizontal
                            GradientStop { position: 0; color: "transparent" }
                            GradientStop { position: 0.5; color: "white" }
                            GradientStop { position: 1; color: "transparent" }
                        }
                    }
                }
                MultiEffect {
                    anchors.fill: label
                    source: labelHi
                    maskEnabled: true
                    maskSource: shimmerMask
                    visible: root.phase === "finishing"
                }
            }

            Text {
                anchors.right: parent.right
                anchors.rightMargin: root.padX
                y: root.padTop
                height: root.headerH
                verticalAlignment: Text.AlignVCenter
                text: root.keyword
                font.family: root.textFace
                font.pixelSize: 13
                font.weight: Font.Medium
                color: Qt.rgba(1, 1, 1, 0.3)
            }

            Flow {
                id: flow
                x: root.padX
                y: root.padTop + root.headerH + root.gap
                width: root.targetW - root.padX * 2
                spacing: spaceMetrics.advanceWidth - aMetrics.advanceWidth

                Repeater {
                    model: words
                    Text {
                        id: word
                        required property string w
                        required property real born
                        readonly property real p: Math.max(0, Math.min(1, (root.clock - born) / 0.5))
                        readonly property real e: root.ease(p)
                        text: w
                        height: root.lineH
                        verticalAlignment: Text.AlignVCenter
                        font: probe.font
                        color: root.phase === "cancel" ? Qt.rgba(1, 1, 1, 0.5) : root.ink
                        opacity: Math.min(1, p * 2.4)
                        transform: Translate { y: 7 * (1 - word.e) }
                        layer.enabled: word.p < 1
                        layer.effect: MultiEffect { blurEnabled: true; blurMax: 14; blur: 1 - word.e }
                    }
                }

                Text {
                    id: placeholder
                    visible: words.count === 0
                    height: root.lineH
                    verticalAlignment: Text.AlignVCenter
                    text: root.phase === "cancel" ? "Didn't catch that." : "Go ahead, I'm listening"
                    font: probe.font
                    color: Qt.rgba(1, 1, 1, root.phase === "cancel" ? 0.55 : 0.34 + 0.08 * Math.sin(root.clock * 2.6))
                }

                Item {
                    width: 2
                    height: root.lineH
                    visible: root.phase === "listening" && words.count > 0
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
