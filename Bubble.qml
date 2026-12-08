import QtQuick
import QtQuick.Shapes
import QtQuick.Effects

// Wake → orb with ripples → morphs into a speech bubble with live words → collapses.
// Pure QtQuick so the headless test harness can render it in a plain window.
Item {
    id: root

    // hidden | wake | listening | finishing | done | cancel | closing
    property string phase: "hidden"
    property string keyword: ""
    property string transcript: ""
    property real level: 0
    property real holdDone: 5000
    property real holdCancel: 1700

    readonly property bool shown: phase !== "hidden"
    readonly property real orbSize: 64
    readonly property real ringW: 2
    readonly property real pad: 26
    readonly property real anchorX: width / 2
    readonly property real anchorY: height * 0.78
    readonly property real maxW: Math.min(880, width * 0.62)

    readonly property color gold: "#f6c872"
    readonly property color cyan: "#78e3ff"
    readonly property color violet: "#b48bff"
    readonly property color glass: Qt.rgba(0.045, 0.05, 0.075, 0.9)
    readonly property color ink: "#f3f5fa"
    readonly property color muted: "#8d96a8"
    readonly property string sans: "Adwaita Sans"
    readonly property string mono: "GeistMono NF"

    signal closed()

    // ── public API ────────────────────────────────────────────
    function wake(kw) {
        closeAnim.stop();
        morphIn.stop();
        holdTimer.stop();
        keyword = (kw || "hey_hermes").replace(/_/g, " ");
        transcript = "";
        setWords("");
        morph = 0;
        orbScale = 0;
        phase = "wake";
        wakeAnim.restart();
        for (let i = 0; i < ripples.count; i++)
            ripples.itemAt(i).fire();
    }
    function partial(t) {
        if (phase === "wake" || phase === "listening") {
            transcript = t;
            setWords(t);
        }
    }
    function finishing() {
        if (phase === "listening" || phase === "wake")
            phase = "finishing";
    }
    function finalText(t, cancelled) {
        if (!shown || phase === "closing")
            return;
        if (cancelled) {
            phase = "cancel";
            if (!transcript)
                setWords("");
        } else {
            transcript = t;
            setWords(t);
            phase = "done";
            sweep.run();
        }
        if (morph < 1)
            morphIn.restart();
        holdTimer.interval = cancelled ? holdCancel : holdDone;
        holdTimer.restart();
    }
    function dismiss() {
        if (shown && phase !== "closing") {
            holdTimer.stop();
            phase = "closing";
            wakeAnim.stop();
            morphIn.stop();
            closeAnim.restart();
        }
    }

    // ── animated state ────────────────────────────────────────
    property real morph: 0       // 0 = orb, 1 = bubble
    property real orbScale: 0
    property real spin: 0
    property real spinSpeed: phase === "finishing" ? 260 : 70
    Behavior on spinSpeed { NumberAnimation { duration: 500 } }
    property real lvl: 0
    property real clock: 0

    FrameAnimation {
        running: root.shown
        onTriggered: {
            root.spin = (root.spin + frameTime * root.spinSpeed) % 360;
            root.clock += frameTime;
            const db = 20 * Math.log10(Math.max(root.level, 1e-5));
            const target = root.phase === "listening" ? Math.max(0, Math.min(1, (db + 58) / 36)) : 0.08;
            root.lvl += (target - root.lvl) * Math.min(1, frameTime * 14);
        }
    }

    SequentialAnimation {
        id: wakeAnim
        NumberAnimation { target: root; property: "orbScale"; from: 0; to: 1; duration: 420; easing.type: Easing.OutBack; easing.overshoot: 2.2 }
        PauseAnimation { duration: 140 }
        ScriptAction {
            script: {
                if (root.phase === "wake")
                    root.phase = "listening";
                morphIn.restart();
            }
        }
    }
    NumberAnimation { id: morphIn; target: root; property: "morph"; to: 1; duration: 620; easing.type: Easing.OutBack; easing.overshoot: 0.9 }

    SequentialAnimation {
        id: closeAnim
        NumberAnimation { target: root; property: "morph"; to: 0; duration: 360; easing.type: Easing.InCubic }
        NumberAnimation { target: root; property: "orbScale"; to: 0; duration: 260; easing.type: Easing.InBack }
        ScriptAction { script: { root.phase = "hidden"; root.closed(); } }
    }

    Timer { id: holdTimer; onTriggered: root.dismiss() }

    // ── words (diffed so only new words animate in) ───────────
    ListModel { id: words }
    function setWords(t) {
        const ws = t.split(/\s+/).filter(w => w.length);
        for (let i = 0; i < Math.min(ws.length, words.count); i++)
            if (words.get(i).w !== ws[i])
                words.setProperty(i, "w", ws[i]);
        for (let i = words.count; i < ws.length; i++)
            words.append({ w: ws[i] });
        if (words.count > ws.length)
            words.remove(ws.length, words.count - ws.length);
    }

    // ── sizing ────────────────────────────────────────────────
    TextMetrics { id: metrics; font: probe.font; text: root.transcript || "Go ahead, I'm listening…" }
    Text { id: probe; visible: false; font.family: root.sans; font.pixelSize: 26; font.weight: Font.Medium }

    readonly property real targetW: Math.max(440, Math.min(maxW, metrics.advanceWidth + pad * 2 + 8))
    readonly property real targetH: pad * 2 + 22 + 14 + Math.max(34, flow.implicitHeight)
    property real animW: targetW
    property real animH: targetH
    Behavior on animW { SpringAnimation { spring: 3.2; damping: 0.32; epsilon: 0.3 } }
    Behavior on animH { SpringAnimation { spring: 3.2; damping: 0.32; epsilon: 0.3 } }

    function lerp(a, b, t) { return a + (b - a) * t; }

    // ── backdrop ──────────────────────────────────────────────
    Rectangle {
        anchors.fill: parent
        opacity: root.shown && root.phase !== "closing" ? 1 : 0
        Behavior on opacity { NumberAnimation { duration: 450; easing.type: Easing.OutCubic } }
        gradient: Gradient {
            GradientStop { position: 0.0; color: "transparent" }
            GradientStop { position: 0.5; color: "transparent" }
            GradientStop { position: 1.0; color: Qt.rgba(0.01, 0.01, 0.03, 0.62) }
        }
    }

    // Aura under the bubble
    Rectangle {
        id: aura
        width: card.width + 120
        height: card.height + 90
        x: root.anchorX - width / 2
        y: card.y + card.height / 2 - height / 2
        radius: height / 2
        opacity: root.orbScale * (0.30 + 0.25 * root.lvl)
        layer.enabled: true
        layer.effect: MultiEffect { blurEnabled: true; blur: 1.0; blurMax: 64 }
        gradient: Gradient {
            orientation: Gradient.Horizontal
            GradientStop { position: 0.0; color: root.violet }
            GradientStop { position: 0.5; color: root.cyan }
            GradientStop { position: 1.0; color: root.gold }
        }
    }

    // Ripples on wake
    Repeater {
        id: ripples
        model: 3
        Rectangle {
            id: ring
            required property int index
            function fire() { rip.restart(); }
            width: root.orbSize
            height: width
            radius: width / 2
            x: root.anchorX - width / 2
            y: root.anchorY - height / 2
            color: "transparent"
            border.width: 2
            border.color: [root.gold, root.cyan, root.violet][index]
            opacity: 0
            SequentialAnimation {
                id: rip
                PauseAnimation { duration: 90 + index * 150 }
                ParallelAnimation {
                    NumberAnimation { target: ring; property: "scale"; from: 0.6; to: 6.5; duration: 1100; easing.type: Easing.OutCubic }
                    NumberAnimation { target: ring; property: "opacity"; from: 0.75; to: 0; duration: 1100; easing.type: Easing.OutQuad }
                }
            }
        }
    }

    // Thought-trail dots below the bubble
    Repeater {
        model: 2
        Rectangle {
            required property int index
            readonly property real s: index === 0 ? 16 : 9
            width: s
            height: s
            radius: s / 2
            x: card.x + 38 - index * 16 - s / 2
            y: card.y + card.height + 8 + index * 16
            color: root.glass
            border.width: 1.5
            border.color: Qt.alpha(root.cyan, 0.8)
            opacity: Math.max(0, Math.min(1, (root.morph - 0.75 - index * 0.1) * 6))
            scale: 0.6 + 0.4 * opacity
        }
    }

    // ── the bubble ────────────────────────────────────────────
    Item {
        id: card
        width: root.lerp(root.orbSize, root.animW, root.morph)
        height: root.lerp(root.orbSize, root.animH, root.morph)
        x: root.anchorX - width / 2
        y: root.anchorY - root.orbSize / 2 - (height - root.orbSize)
        scale: root.orbScale
        transformOrigin: Item.Bottom
        readonly property real r: Math.min(height / 2, root.lerp(root.orbSize / 2, 30, root.morph))

        // Gradient ring: outer minus inner rounded rect, conic fill that spins.
        Shape {
            anchors.fill: parent
            preferredRendererType: Shape.CurveRenderer
            layer.enabled: true
            layer.samples: 4
            layer.effect: MultiEffect {
                shadowEnabled: true
                shadowColor: root.cyan
                shadowBlur: 0.7
                shadowOpacity: 0.55 + 0.4 * root.lvl
                shadowHorizontalOffset: 0
                shadowVerticalOffset: 0
                blurMax: 32
            }
            ShapePath {
                strokeWidth: -1
                fillRule: ShapePath.OddEvenFill
                fillGradient: ConicalGradient {
                    centerX: card.width / 2
                    centerY: card.height / 2
                    angle: root.spin
                    GradientStop { position: 0.0; color: root.gold }
                    GradientStop { position: 0.33; color: root.cyan }
                    GradientStop { position: 0.66; color: root.violet }
                    GradientStop { position: 1.0; color: root.gold }
                }
                PathRectangle { x: 0; y: 0; width: card.width; height: card.height; radius: card.r }
                PathRectangle {
                    x: root.ringW; y: root.ringW
                    width: card.width - root.ringW * 2; height: card.height - root.ringW * 2
                    radius: Math.max(0, card.r - root.ringW)
                }
            }
        }

        Rectangle {
            id: glassFill
            anchors.fill: parent
            anchors.margins: root.ringW
            radius: Math.max(0, card.r - root.ringW)
            color: root.glass
            clip: true
            gradient: Gradient {
                GradientStop { position: 0.0; color: Qt.rgba(0.09, 0.10, 0.14, 0.92) }
                GradientStop { position: 1.0; color: root.glass }
            }

            // Light sweep when the final text lands
            Rectangle {
                id: sweep
                function run() { sweepAnim.restart(); }
                width: 160
                height: parent.height * 3
                rotation: 22
                y: -parent.height
                x: -width * 2
                opacity: 0.0
                gradient: Gradient {
                    orientation: Gradient.Horizontal
                    GradientStop { position: 0.0; color: "transparent" }
                    GradientStop { position: 0.5; color: Qt.rgba(1, 1, 1, 0.16) }
                    GradientStop { position: 1.0; color: "transparent" }
                }
                ParallelAnimation {
                    id: sweepAnim
                    NumberAnimation { target: sweep; property: "x"; from: -sweep.width * 2; to: glassFill.width + sweep.width; duration: 900; easing.type: Easing.InOutCubic }
                    SequentialAnimation {
                        NumberAnimation { target: sweep; property: "opacity"; from: 0; to: 1; duration: 350 }
                        NumberAnimation { target: sweep; property: "opacity"; to: 0; duration: 550 }
                    }
                }
            }
        }

        // Orb core (visible while it's still a circle)
        Rectangle {
            id: core
            width: 16 + 10 * root.lvl
            height: width
            radius: width / 2
            anchors.centerIn: parent
            opacity: Math.max(0, 1 - root.morph * 2.5)
            scale: 1 + 0.12 * Math.sin(root.clock * 5)
            gradient: Gradient {
                GradientStop { position: 0.0; color: "#ffffff" }
                GradientStop { position: 1.0; color: root.cyan }
            }
            layer.enabled: true
            layer.effect: MultiEffect { shadowEnabled: true; shadowColor: root.cyan; shadowBlur: 1.0; shadowOpacity: 1; blurMax: 24 }
        }

        // Content
        Item {
            anchors.fill: parent
            anchors.margins: root.pad
            opacity: Math.max(0, Math.min(1, (root.morph - 0.72) / 0.28))
            clip: true

            Row {
                id: header
                spacing: 10
                height: 22

                // Level bars
                Row {
                    anchors.verticalCenter: parent.verticalCenter
                    spacing: 3
                    Repeater {
                        model: 5
                        Rectangle {
                            required property int index
                            width: 3
                            radius: 1.5
                            anchors.verticalCenter: parent.verticalCenter
                            height: root.phase === "finishing"
                                ? 4 + 10 * Math.max(0, Math.sin(root.clock * 9 - index * 0.9))
                                : root.phase === "done" || root.phase === "cancel"
                                    ? 4
                                    : 4 + 16 * root.lvl * (0.55 + 0.45 * Math.abs(Math.sin(root.clock * 7 + index * 1.7)))
                            color: [root.gold, root.gold, root.cyan, root.violet, root.violet][index]
                        }
                    }
                }

                Text {
                    anchors.verticalCenter: parent.verticalCenter
                    text: ({ wake: "LISTENING", listening: "LISTENING", finishing: "TRANSCRIBING",
                             done: "HEARD", cancel: "NO SPEECH", closing: "", hidden: "" })[root.phase]
                    font.family: root.mono
                    font.pixelSize: 11
                    font.letterSpacing: 3
                    color: root.muted
                }
            }

            Text {
                anchors.right: parent.right
                anchors.verticalCenter: header.verticalCenter
                text: root.keyword.toUpperCase()
                font.family: root.mono
                font.pixelSize: 11
                font.letterSpacing: 3
                color: Qt.alpha(root.gold, 0.85)
            }

            Flow {
                id: flow
                y: header.height + 14
                width: root.targetW - root.pad * 2
                spacing: 7

                Repeater {
                    model: words
                    Text {
                        id: word
                        required property string w
                        text: w
                        font: probe.font
                        color: root.phase === "cancel" ? root.muted : root.ink
                        opacity: 0
                        transform: Translate { id: tr; y: 10 }
                        Component.onCompleted: appear.start()
                        ParallelAnimation {
                            id: appear
                            NumberAnimation { target: word; property: "opacity"; to: 1; duration: 260; easing.type: Easing.OutCubic }
                            NumberAnimation { target: tr; property: "y"; to: 0; duration: 380; easing.type: Easing.OutBack }
                        }
                    }
                }

                Text {
                    visible: words.count === 0
                    text: root.phase === "cancel" ? "Didn't catch anything." : "Go ahead, I'm listening…"
                    font: probe.font
                    color: root.muted
                    opacity: root.phase === "cancel" ? 1 : 0.55 + 0.3 * Math.sin(root.clock * 3)
                }

                Rectangle {
                    visible: root.phase === "listening" && words.count > 0
                    width: 3
                    height: 28
                    radius: 1.5
                    color: root.cyan
                    opacity: Math.sin(root.clock * 8) > 0 ? 1 : 0.15
                }
            }
        }
    }
}
