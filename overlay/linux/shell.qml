//@ pragma UseQApplication
pragma ComponentBehavior: Bound
import QtQuick
import Quickshell
import Quickshell.Io
import Quickshell.Wayland
import Quickshell.Hyprland

// Run: qs -p overlay/linux
// IPC: qs -p overlay/linux ipc call mono trigger|cancel|dismiss|demo
//      qs -p overlay/linux ipc call mono ask "what's a good name for a cat"
// Replies come from monod (mono.service); MONO_SOCKET overrides its socket.
// Env: MONO_MIRROR (POST events to this URL, e.g. for a TV; off by default),
//      MONO_MIRROR_WHEN (screen-off: only while the desk monitors are asleep, the default; or always),
//      MONO_WAKE (mono: "Hey Mono", default; hermes: "Hey Hermes"),
//      MONO_SPEAKER (me: only the voice enrolled with tests/enroll.py wakes it, default; any: everyone),
//      MONO_VOICE (Phonon voice that speaks replies, default Hadley; off for text only)
ShellRoot {
    id: shell

    property var targetScreen: Quickshell.screens[0]
    readonly property string voiceDir: Quickshell.shellDir + "/../../voice"
    property bool arming: false
    property string pendingKw: ""

    // With the mono-glass Hyprland plugin (overlay/hyprland-glass), the compositor draws the glass over the live screen and
    // this overlay only sends it the shapes. Without it, the glass refracts a screen capture, so capture it
    // before drawing anything. Chosen per wake: the layer's namespace can't change while it's mapped.
    property bool pluginGlass: false

    Socket {
        id: glassLink
        path: `${Quickshell.env("XDG_RUNTIME_DIR")}/hypr/${Quickshell.env("HYPRLAND_INSTANCE_SIGNATURE")}/mono-glass.sock`
        connected: true
    }
    Timer {
        interval: 5000
        running: !glassLink.connected && !bubble.shown
        repeat: true
        onTriggered: glassLink.connected = true
    }
    function sendGlass(line) {
        if (!glassLink.connected)
            return;
        glassLink.write(line);
        glassLink.flush();
    }

    function wake(kw) {
        if (bubble.shown) {
            bubble.wake(kw);
            return;
        }
        pickScreen();
        pluginGlass = glassLink.connected;
        if (pluginGlass) {
            bubble.wake(kw);
            return;
        }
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
        flushAnnounce();
    }
    // An unprompted announcement (mono): shown like a reply card that fades.
    property string pendingAnnounce: ""
    function announce(text) {
        pendingAnnounce = text;
        if (bubble.shown && bubble.phase !== "closing")
            flushAnnounce();
        else {
            wake("announce");
            if (!arming)
                flushAnnounce();
        }
    }
    function flushAnnounce() {
        if (pendingAnnounce)
            bubble.announce(pendingAnnounce);
        pendingAnnounce = "";
    }
    Timer {
        id: armTimeout
        interval: 250
        onTriggered: {
            console.warn("mono-overlay: screen capture timed out, showing without refraction");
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
        case "listen":
            bubble.listen();
            break;
        case "state":
            if (ev.state === "finishing")
                bubble.finishing();
            else if (ev.state === "thinking")
                bubble.thinking();
            else if (ev.state === "followup_pending")
                bubble.followupHold();
            else if (ev.state === "followup")
                bubble.followupStart(ev.window);
            break;
        case "final":
            bubble.finalText(ev.text, ev.cancelled);
            if (!ev.cancelled)
                console.info("mono-overlay heard:", ev.text);
            break;
        case "reply":
            bubble.reply(ev.text);
            break;
        case "reply_end":
            bubble.replyEnd(ev.text);
            break;
        case "tool":
            bubble.tool(ev.label);
            break;
        case "announce":
            shell.announce(ev.text);
            break;
        case "approval":
            bubble.approval(ev.text);
            break;
        case "reply_error":
            bubble.replyError(ev.message);
            console.warn("mono-overlay chat:", ev.message);
            break;
        case "end":
            bubble.end();
            break;
        case "ready":
            bubble.model = ev.model ?? "";
            console.info("mono-overlay listening for:", ev.phrases.join(", "), ev.model ? "· chat: " + ev.model : "");
            break;
        case "error":
            console.warn("mono-overlay:", ev.message);
            break;
        }
    }

    Process {
        id: engine
        running: Quickshell.env("MONO_NO_ENGINE") !== "1"   // 1: overlay only (demo, visual tests)
        stdinEnabled: true
        command: {
            const c = [shell.voiceDir + "/.venv/bin/python", "-u", shell.voiceDir + "/engine.py"];
            const mirror = Quickshell.env("MONO_MIRROR");
            const wake = Quickshell.env("MONO_WAKE");       // mono (default) | hermes
            if (wake)
                c.push("--wake", wake);
            const speaker = Quickshell.env("MONO_SPEAKER");  // me (default: only your enrolled voice) | any
            if (speaker)
                c.push("--speaker", speaker);
            const voice = Quickshell.env("MONO_VOICE");     // a Phonon voice, or off
            if (voice)
                c.push("--voice", voice);
            if (mirror)
                c.push("--mirror", mirror, "--mirror-when", Quickshell.env("MONO_MIRROR_WHEN") || "screen-off");
            return c;
        }
        stdout: SplitParser {
            onRead: line => {
                try {
                    shell.handle(JSON.parse(line));
                } catch (e) {
                    console.warn("mono-overlay: bad line", line);
                }
            }
        }
        stderr: SplitParser {
            onRead: line => console.warn("engine:", line)
        }
        onExited: (code, status) => {
            if (Quickshell.env("MONO_NO_ENGINE") === "1")
                return;
            console.warn("mono-overlay: engine exited", code, "- restarting in 3 s");
            restart.start();
        }
    }
    Timer { id: restart; interval: 3000; onTriggered: engine.running = true }

    // Fake a full interaction without speaking (for checking the visuals).
    Timer {
        id: script
        property int step: 0
        readonly property string a1: "Ash is lovely: short, soft, and it suits gray fur. Smokey or Pebble work too if you want something a little more playful."
        readonly property var steps: [
            [0, () => shell.wake("hey_mono")],
            [1300, () => bubble.partial("What's")],
            [1750, () => bubble.partial("What's a good name")],
            [2250, () => bubble.partial("What's a good name for a gray cat?")],
            [3000, () => bubble.finishing()],
            [3400, () => bubble.finalText("What's a good name for a gray cat?", false)],
            [3450, () => bubble.thinking()],
            [4400, () => bubble.reply(script.a1.slice(0, 30))],
            [4700, () => bubble.reply(script.a1.slice(0, 70))],
            [5000, () => bubble.reply(script.a1.slice(0, 110))],
            [5300, () => bubble.replyEnd(script.a1)],
            [5400, () => bubble.followupStart(6)],
            [11400, () => bubble.end()]
        ]
        property real t0: 0
        interval: 16
        repeat: true
        onTriggered: {
            const t = Date.now() - t0;
            while (step < steps.length && steps[step][0] <= t)
                steps[step++][1]();
            bubble.level = step > 1 && step < 5 || step > 11 ? 0.04 + 0.05 * Math.abs(Math.sin(t / 130)) : 0;
            if (step >= steps.length)
                stop();
        }
        function begin() { step = 0; t0 = Date.now(); script.restart(); }
    }

    IpcHandler {
        target: "mono"
        function trigger(): void { engine.write("trigger\n"); }
        function cancel(): void { engine.write("cancel\n"); }
        function dismiss(): void { bubble.dismiss(); }
        function demo(): void { script.begin(); }
        function ask(text: string): void { engine.write("ask " + text.replace(/\n/g, " ") + "\n"); }
    }

    PanelWindow {
        id: win
        screen: shell.targetScreen
        visible: bubble.shown || shell.arming
        color: "transparent"
        anchors { top: true; bottom: true; left: true; right: true }
        WlrLayershell.namespace: shell.pluginGlass ? "mono-overlay-glass" : "mono-overlay"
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
                // One clean frame first (the wake ripple needs it), then live: the glass only samples
                // pixels outside itself, and the compositor blurs what's under the cards.
                live: bubble.shown && !bubble.rippling
                onHasContentChanged: if (hasContent) shell.armed()
            }
        }

        Bubble {
            id: bubble
            readonly property ScreencopyView view: capture.item as ScreencopyView
            anchors.fill: parent
            backdrop: view
            backdropReady: view?.hasContent ?? false
            liveBackdrop: view?.live ?? false
            hideBackdrop: true
            compositorGlass: shell.pluginGlass
            onFrame: if (shell.pluginGlass) shell.sendGlass(glassLine())
            onClosed: {
                capture.active = false;
                if (shell.pluginGlass)
                    shell.sendGlass("OFF\n");
            }
        }
    }
}
