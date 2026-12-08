import QtQuick
import Quickshell

// Regression: a layer window can still be 0×0 when the wake arrives. The bubble must end up
// centred on the screen, not on x = 0. Run: tests/place.sh
ShellRoot {
    FloatingWindow {
        implicitWidth: 400; implicitHeight: 300
        Item {
            id: host
            width: 0; height: 0
            Loader { id: l; anchors.fill: parent; source: Quickshell.shellDir + "/../../Bubble.qml"
                onLoaded: { item.manual = true; } }
        }
        Timer {
            interval: 200; running: l.item !== null
            onTriggered: {
                const b = l.item;
                b.wake("hey_hermes");
                for (let i = 0; i < 3; i++) b.tick(1 / 60);
                host.width = 2560; host.height = 1440;
                for (let i = 0; i < 120; i++) b.tick(1 / 60);
                b.partial("hello there");
                for (let i = 0; i < 120; i++) b.tick(1 / 60);
                const off = Math.abs(b.sx - b.anchorX);
                console.log(off < 1 ? "PASS" : "FAIL", "bubble x", b.sx.toFixed(1), "anchor", b.anchorX, "phase", b.phase);
                Qt.quit();
            }
        }
    }
}
