import QtQuick
import QtQuick.Effects
import Quickshell

// Headless render: tests/render.sh <out-dir>
// Steps the bubble at a fixed 60 fps through a scripted interaction over a fake desktop and
// saves every frame ($HW_EVERY-th) as JPEG to $HW_FRAMES.
ShellRoot {
    FloatingWindow {
        id: win
        implicitWidth: 1600
        implicitHeight: 900
        color: "black"

        Item {
            id: stage
            anchors.fill: parent

            Item {
                id: desk
                anchors.fill: parent

                // wallpaper
                Rectangle {
                    anchors.fill: parent
                    gradient: Gradient {
                        GradientStop { position: 0; color: "#0d1b3d" }
                        GradientStop { position: 1; color: "#2c1648" }
                    }
                }
                Item {
                    anchors.fill: parent
                    layer.enabled: true
                    layer.effect: MultiEffect { blurEnabled: true; blur: 1; blurMax: 64; autoPaddingEnabled: false }
                    Repeater {
                        model: [[1180, 640, 420, "#ff7a45"], [260, 180, 320, "#24b8ff"], [760, 930, 380, "#d6409f"], [1480, 120, 260, "#7b5cff"]]
                        Rectangle {
                            required property var modelData
                            x: modelData[0] - modelData[2]; y: modelData[1] - modelData[2]
                            width: modelData[2] * 2; height: width; radius: width / 2
                            color: modelData[3]; opacity: 0.85
                        }
                    }
                }

                // top bar
                Rectangle {
                    width: parent.width; height: 30
                    color: Qt.rgba(0.05, 0.05, 0.08, 0.7)
                    Text { x: 16; anchors.verticalCenter: parent.verticalCenter; text: "1   2   3   4"; color: "#cfd6e6"; font.family: "SF Pro Text"; font.pixelSize: 13 }
                    Text { anchors.centerIn: parent; text: "Sun Dec 7   10:24 PM"; color: "#e8ecf5"; font.family: "SF Pro Text"; font.pixelSize: 13; font.weight: Font.DemiBold }
                }

                // light document window
                Rectangle {
                    x: 130; y: 250; width: 780; height: 560; radius: 12
                    color: "#fbfbfc"
                    Rectangle { width: parent.width; height: 40; radius: 12; color: "#ececef"
                        Rectangle { y: 28; width: parent.width; height: 12; color: "#ececef" }
                        Text { anchors.centerIn: parent; text: "notes — liquid-glass.md"; font.family: "SF Pro Text"; font.pixelSize: 13; color: "#55585f" }
                    }
                    Column {
                        x: 40; y: 72; spacing: 14; width: parent.width - 80
                        Text { text: "Refraction, not blur"; font.family: "SF Pro Display"; font.pixelSize: 34; font.weight: Font.Bold; color: "#16181d" }
                        Text {
                            width: parent.width; wrapMode: Text.Wrap; lineHeight: 1.35
                            font.family: "SF Pro Text"; font.pixelSize: 17; color: "#3b3f47"
                            text: "The material bends what sits behind it. Edges act as a lens, pulling the background inward and mirroring it at the rim, while the body stays calm enough for text. Highlights move with the light; the shape behaves like a liquid that can split and merge."
                        }
                        Rectangle {
                            width: parent.width; height: 150; radius: 10
                            gradient: Gradient {
                                orientation: Gradient.Horizontal
                                GradientStop { position: 0; color: "#ff5f6d" }
                                GradientStop { position: 0.5; color: "#ffc371" }
                                GradientStop { position: 1; color: "#47cf73" }
                            }
                            Text { anchors.centerIn: parent; text: "figure 1"; color: "white"; font.family: "SF Pro Display"; font.pixelSize: 22; font.weight: Font.DemiBold }
                        }
                        Text {
                            width: parent.width; wrapMode: Text.Wrap; lineHeight: 1.35
                            font.family: "SF Pro Text"; font.pixelSize: 17; color: "#3b3f47"
                            text: "Specular highlights trace the rim. A hairline catches the key light at the top left, and a softer fill picks out the opposite corner. Shadows stay soft and close."
                        }
                    }
                }

                // terminal
                Rectangle {
                    x: 830; y: 360; width: 660; height: 420; radius: 12
                    color: Qt.rgba(0.06, 0.07, 0.09, 0.97)
                    border.color: Qt.rgba(1, 1, 1, 0.08)
                    Column {
                        x: 22; y: 20; spacing: 6
                        Repeater {
                            model: [
                                ["#7ee787", "❯ uv run engine.py --phrase 'hey hermes'"],
                                ["#c9d1d9", "{\"type\": \"ready\", \"phrases\": [\"hey hermes\", \"ok hermes\"]}"],
                                ["#c9d1d9", "{\"type\": \"wake\", \"keyword\": \"hey_hermes\"}"],
                                ["#79c0ff", "{\"type\": \"partial\", \"text\": \"remind me to call\"}"],
                                ["#79c0ff", "{\"type\": \"partial\", \"text\": \"remind me to call mom\"}"],
                                ["#d2a8ff", "{\"type\": \"state\", \"state\": \"finishing\"}"],
                                ["#ffa657", "{\"type\": \"final\", \"text\": \"Remind me to call mom…\"}"],
                                ["#7ee787", "❯ git log --oneline | head -3"],
                                ["#e3b341", "1abf6a7 feat: wake word overlay prototype"],
                                ["#8b949e", "0c3e2d1 chore: models + test clips"],
                                ["#8b949e", "4f1a9b0 init"],
                                ["#7ee787", "❯ █"]
                            ]
                            Text { required property var modelData; text: modelData[1]; color: modelData[0]; font.family: "GeistMono NF"; font.pixelSize: 15 }
                        }
                    }
                }
            }

            Loader {
                id: loader
                anchors.fill: parent
                source: Quickshell.shellDir + "/../../Bubble.qml"
                onLoaded: {
                    item.backdrop = desk;
                    item.manual = true;
                    item.holdDone = 2.4;
                    item.holdCancel = 1.6;
                }
            }
        }

        property var b: loader.item
        property string out: Quickshell.env("HW_FRAMES") || "/tmp"
        property int every: parseInt(Quickshell.env("HW_EVERY") || "1")
        property int frame: 0
        property int step: 0
        readonly property string say: "Remind me to call mom tomorrow at five, and then play some lo-fi music while I cook dinner."
        readonly property var script: [
            [0.25, () => b.wake("hey_hermes")],
            [1.55, () => b.partial("Remind me")],
            [1.95, () => b.partial("Remind me to call mom")],
            [2.45, () => b.partial("Remind me to call mom tomorrow at five,")],
            [2.95, () => b.partial("Remind me to call mom tomorrow at five, and then play some")],
            [3.5, () => b.partial("Remind me to call mom tomorrow at five, and then play some lo-fi music while I cook")],
            [4.0, () => b.partial(win.say)],
            [4.5, () => b.finishing()],
            [5.0, () => b.finalText(win.say, false)],
            [8.6, () => b.wake("ok_hermes")],
            [10.4, () => b.finalText("", true)],
            [13.2, () => Qt.quit()]
        ]

        function speech(t) {
            if (t < 1.2 || t > 4.3)
                return 0.0012;
            const syll = Math.pow(Math.abs(Math.sin(t * 13.0)), 2.5) * (0.6 + 0.4 * Math.sin(t * 2.3));
            return 0.003 + 0.06 * syll;
        }

        function advance() {
            const t = frame / 60;
            while (step < script.length && script[step][0] <= t)
                script[step++][1]();
            b.level = speech(t);
            b.tick(1 / 60);
            const f = frame++;
            if (f % every === 0)
                stage.grabToImage(r => {
                    r.saveToFile(out + "/" + String(f).padStart(4, "0") + ".jpg");
                    Qt.callLater(advance);
                });
            else
                Qt.callLater(advance);
        }

        Timer {
            interval: 300
            running: win.b !== null
            onTriggered: win.advance()
        }
    }
}
