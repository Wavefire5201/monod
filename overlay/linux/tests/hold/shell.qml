import QtQuick
import Quickshell

// The follow-up ring is full and holds while the reply is spoken, drains only from followupStart;
// the reply card is named for the brain. Run: tests/hold.sh
ShellRoot {
    FloatingWindow {
        implicitWidth: 1600; implicitHeight: 900
        Item {
            anchors.fill: parent
            Loader { id: l; anchors.fill: parent; source: Quickshell.shellDir + "/../../Bubble.qml"
                onLoaded: { item.manual = true; } }
        }
        Timer {
            interval: 200; running: l.item !== null
            onTriggered: {
                const b = l.item;
                const ticks = n => { for (let i = 0; i < n; i++) b.tick(1 / 60); };
                const ok = (name, cond, d) => console.log(cond ? "PASS" : "FAIL", name, d ?? "");
                b.model = "mono";
                b.wake("hey_mono"); ticks(30);
                b.finalText("hi", false); b.thinking(); ticks(30);
                b.reply("Hello there."); b.replyEnd("Hello there."); ticks(60);
                const bot = b.cards.find(c => c.active && c.role === "hermes");
                ok("mono label", bot && bot.label === "Mono", bot && bot.label);
                b.followupHold(); ticks(240);
                ok("ring shown while held", b.dropCoreValue > 0.9 && !b.followup, b.dropCoreValue);
                ok("ring full while held", b.followLeft === b.followWindow, b.followLeft + "/" + b.followWindow);
                b.followupStart(6); ticks(120);
                ok("ring drains after followup", b.followup && b.followLeft < b.followWindow - 1.5, b.followLeft + "/" + b.followWindow);
                b.model = ""; ok("hermes label otherwise", b.agentName === "Hermes");
                Qt.quit();
            }
        }
    }
}
