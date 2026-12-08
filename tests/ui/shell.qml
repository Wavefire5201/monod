import QtQuick
import Quickshell

// Headless render check: QT_QPA_PLATFORM=offscreen qs -p tests/ui
// Plays a scripted interaction and saves PNG keyframes to $HW_FRAMES.
ShellRoot {
    FloatingWindow {
        id: win
        implicitWidth: 1280
        implicitHeight: 720
        color: "#20242e"

        Item {
        id: stage
        anchors.fill: parent

        // Stand-in desktop so transparency and the vignette are visible.
        Rectangle {
            anchors.fill: parent
            gradient: Gradient {
                orientation: Gradient.Horizontal
                GradientStop { position: 0.0; color: "#2b3a55" }
                GradientStop { position: 1.0; color: "#4b2f4f" }
            }
            Text {
                x: 40; y: 40
                text: "~/development/hermes-wake  (fake desktop)"
                color: "#c8d0e0"; font.family: "GeistMono NF"; font.pixelSize: 16
            }
        }

        Loader {
            id: loader
            anchors.fill: parent
            source: Quickshell.shellDir + "/../../Bubble.qml"
        }
        }

        property var b: loader.item
        property string out: Quickshell.env("HW_FRAMES") || "/tmp"
        property int frame: 0

        function shot(tag) {
            console.log("SHOT", tag, b.phase, "morph", b.morph.toFixed(2), "orb", b.orbScale.toFixed(2), "W", b.animW.toFixed(0), "H", b.animH.toFixed(0), "tH", b.targetH.toFixed(0), "size", b.width, b.height);
            const name = out + "/" + String(frame++).padStart(2, "0") + "-" + tag + ".png";
            stage.grabToImage(r => r.saveToFile(name));
        }

        readonly property var script: [
            [100, () => b.wake("hey_hermes")],
            [180, () => shot("orb-pop")],
            [420, () => shot("ripples")],
            [760, () => shot("morphing")],
            [1350, () => shot("listening-empty")],
            [1500, () => b.partial("Remind me")],
            [1900, () => b.partial("Remind me to call mom")],
            [2000, () => shot("first-words")],
            [2500, () => b.partial("Remind me to call mom tomorrow at 5 and then play some")],
            [3000, () => b.partial("Remind me to call mom tomorrow at 5 and then play some lo-fi music, and also check whether the package from Amazon shipped yet.")],
            [3700, () => shot("long-partial")],
            [3800, () => b.finishing()],
            [4000, () => shot("finishing")],
            [4200, () => b.finalText("Remind me to call mom tomorrow at 5 and then play some lo-fi music, and also check whether the package from Amazon shipped yet.", false)],
            [4500, () => shot("final-sweep")],
            [5400, () => shot("final")],
            [5500, () => b.dismiss()],
            [5800, () => shot("closing")],
            [6400, () => b.wake("ok_hermes")],
            [7600, () => b.finalText("", true)],
            [7900, () => shot("cancel")],
            [9800, () => shot("after-cancel-hidden")],
            [10200, () => Qt.quit()]
        ]
        property int step: 0
        property real t0: Date.now()

        Timer {
            interval: 10
            repeat: true
            running: win.b !== null
            onTriggered: {
                const t = Date.now() - win.t0;
                while (win.step < win.script.length && win.script[win.step][0] <= t)
                    win.script[win.step++][1]();
                if (win.b) win.b.level = (t > 1300 && t < 3800) ? 0.04 + 0.05 * Math.abs(Math.sin(t / 130)) : 0;
            }
        }
    }
}
