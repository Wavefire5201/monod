//@ pragma UseQApplication
import QtQuick
import Quickshell
import Quickshell.Io
import Quickshell.Wayland
import Quickshell.Hyprland

// Run: qs -p ~/development/hermes-wake
// IPC: qs -p ~/development/hermes-wake ipc call hermes trigger|cancel|dismiss|demo
ShellRoot {
    id: shell

    property var targetScreen: Quickshell.screens[0]
    property bool arming: false
    property string pendingKw: ""

    // The glass refracts a snapshot of the screen, so capture it before drawing anything.
    // Re-wakes while the bubble is up keep the old snapshot (a new one would contain the bubble).
    function wake(kw) {
        if (bubble.shown) {
            bubble.wake(kw);
            return;
        }
        pickScreen();
        pendingKw = kw;
        arming = true;
        capture.active = false;
        capture.active = true;
        armTimeout.restart();
    }
    function armed() {
        if (!arming)
            return;
        arming = false;
        armTimeout.stop();
        bubble.wake(pendingKw);
    }
    Timer {
        id: armTimeout
        interval: 250
        onTriggered: {
            console.warn("hermes-wake: screen capture timed out, showing without refraction");
            shell.armed();
        }
    }

    function pickScreen() {
        const name = Hyprland.focusedMonitor?.name;
        targetScreen = Quickshell.screens.find(s => s.name === name) ?? Quickshell.screens[0];
    }

    function handle(ev) {
        switch (ev.type) {
        case "wake":
            shell.wake(ev.keyword);
            break;
        case "partial":
            bubble.partial(ev.text);
            break;
        case "level":
            bubble.level = ev.rms;
            break;
        case "state":
            if (ev.state === "finishing")
                bubble.finishing();
            break;
        case "final":
            bubble.finalText(ev.text, ev.cancelled);
            if (!ev.cancelled)
                console.info("hermes-wake heard:", ev.text);
            break;
        case "ready":
            console.info("hermes-wake listening for:", ev.phrases.join(", "));
            break;
        case "error":
            console.warn("hermes-wake:", ev.message);
            break;
        }
    }

    Process {
        id: engine
        running: true
        stdinEnabled: true
        command: [Quickshell.shellDir + "/.venv/bin/python", "-u", Quickshell.shellDir + "/engine.py"]
        stdout: SplitParser {
            onRead: line => {
                try {
                    shell.handle(JSON.parse(line));
                } catch (e) {
                    console.warn("hermes-wake: bad line", line);
                }
            }
        }
        stderr: SplitParser {
            onRead: line => console.warn("engine:", line)
        }
        onExited: (code, status) => {
            console.warn("hermes-wake: engine exited", code, "- restarting in 3 s");
            restart.start();
        }
    }
    Timer { id: restart; interval: 3000; onTriggered: engine.running = true }

    // Fake a full interaction without speaking (for checking the visuals).
    Timer {
        id: demo
        property int step: 0
        readonly property var script: [
            [0, () => shell.wake("hey_hermes")],
            [1300, () => bubble.partial("Remind me")],
            [1750, () => bubble.partial("Remind me to call mom")],
            [2250, () => bubble.partial("Remind me to call mom tomorrow at 5")],
            [2800, () => bubble.partial("Remind me to call mom tomorrow at 5 and then play some")],
            [3300, () => bubble.partial("Remind me to call mom tomorrow at 5 and then play some lo-fi music.")],
            [4300, () => bubble.finishing()],
            [4700, () => bubble.finalText("Remind me to call mom tomorrow at 5 and then play some lo-fi music.", false)]
        ]
        property real t0: 0
        interval: 16
        repeat: true
        onTriggered: {
            const t = Date.now() - t0;
            while (step < script.length && script[step][0] <= t)
                script[step++][1]();
            bubble.level = step > 1 && step < 7 ? 0.04 + 0.05 * Math.abs(Math.sin(t / 130)) : 0;
            if (step >= script.length)
                stop();
        }
        function begin() { step = 0; t0 = Date.now(); restart(); }
    }

    IpcHandler {
        target: "hermes"
        function trigger(): void { engine.write("trigger\n"); }
        function cancel(): void { engine.write("cancel\n"); }
        function dismiss(): void { bubble.dismiss(); }
        function demo(): void { demo.begin(); }
    }

    PanelWindow {
        id: win
        screen: shell.targetScreen
        visible: bubble.shown || shell.arming
        color: "transparent"
        anchors { top: true; bottom: true; left: true; right: true }
        WlrLayershell.namespace: "hermes-wake"
        WlrLayershell.layer: WlrLayer.Overlay
        WlrLayershell.keyboardFocus: WlrKeyboardFocus.None
        WlrLayershell.exclusionMode: ExclusionMode.Ignore
        mask: Region {} // click-through

        Loader {
            id: capture
            anchors.fill: parent
            active: false
            sourceComponent: ScreencopyView {
                captureSource: win.screen
                live: false
                onHasContentChanged: if (hasContent) shell.armed()
            }
        }

        Bubble {
            id: bubble
            anchors.fill: parent
            backdrop: capture.item
            backdropReady: capture.item?.hasContent ?? false
            hideBackdrop: true
            onClosed: capture.active = false
        }
    }
}
