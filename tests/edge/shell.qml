import QtQuick
import Quickshell

// Edge cases for the conversation UI: tests/edge.sh <out-dir>
// Steps the bubble one tick per rendered frame through hostile timelines, logs PASS/FAIL for each
// check and saves a frame at each check to $HW_FRAMES.
ShellRoot {
    FloatingWindow {
        id: win
        implicitWidth: 1600
        implicitHeight: 900
        color: "black"

        Item {
            id: stage
            anchors.fill: parent
            Rectangle {
                id: desk
                anchors.fill: parent
                gradient: Gradient {
                    GradientStop { position: 0; color: "#20304f" }
                    GradientStop { position: 0.55; color: "#e9e4dc" }
                    GradientStop { position: 1; color: "#3b2346" }
                }
            }
            Loader {
                id: l
                anchors.fill: parent
                source: Quickshell.shellDir + "/../../Bubble.qml"
                onLoaded: {
                    item.manual = true;
                    item.backdrop = desk;
                    item.model = "glm-5.3-flash";
                }
            }
        }

        readonly property var b: l.item
        property int frame: 0
        property int step: 0
        property int fails: 0
        property string out: Quickshell.env("HW_FRAMES") || ""

        function words(n, seed) {
            const pool = ["so", "the", "thing", "is", "I", "was", "thinking", "about", "maybe", "going", "to", "the",
                          "store", "later", "and", "picking", "up", "some", "groceries", "for", "dinner", "tonight", "if", "that", "works"];
            const r = [];
            for (let i = 0; i < n; i++)
                r.push(pool[(i * 7 + seed) % pool.length]);
            return r.join(" ");
        }
        readonly property string ramble: words(120, 3)
        readonly property string flood: words(220, 5) + "."

        function check(name, ok, detail) {
            console.log((ok ? "PASS " : "FAIL ") + name + (detail ? "  (" + detail + ")" : ""));
            if (!ok)
                fails++;
        }
        function active() { return b.cards.filter(c => c.active && !c.retiring); }
        function newest(role) { return b.stack().find(c => c.role === role); }
        // every word in the card is on screen and fully faded in
        function settled(c) {
            if (!c || c.pending.length)
                return false;
            for (let i = 0; i < c.words.count; i++)
                if (b.clock - c.words.get(i).born < 0.5)
                    return false;
            return true;
        }
        function lines(c) { return Math.round((c.th - b.padTop - b.headerH - b.gap - b.padBottom + b.wordGap) / (b.lineH + b.wordGap)); }

        // [time, action, shot name]
        readonly property var script: [
            // A. a 30 s ramble (music caught by the mic): partials keep rewriting earlier words
            [0.2, () => b.wake("hey_hermes")],
            ...Array.from({ length: 16 }, (_, i) => [0.6 + i * 0.45, () => b.partial((i % 3 ? "" : "uh ") + words(8 + i * 7, 3 + (i % 2)))]),
            [8.0, () => b.finishing()],
            [8.3, () => b.finalText(ramble, false)],
            [9.4, () => {
                const c = newest("you");
                check("long transcript fully visible 1.1 s after final", settled(c), c ? `pending ${c.pending.length}` : "no card");
                check("long transcript capped at 4 lines", c && lines(c) <= 4, c ? `${lines(c)} lines` : "");
            }, "a-ramble"],

            // B. a flood: 220 words in one second
            [9.5, () => b.thinking()],
            ...Array.from({ length: 20 }, (_, i) => [10.0 + i * 0.05, () => b.reply(flood.slice(0, Math.round(flood.length * (i + 1) / 20)))]),
            [10.6, () => {
                const c = newest("hermes");
                // 220 words/s incoming: the shown text may trail by at most ~0.3 s of stream
                check("flood: text trails the stream by ≤ 0.3 s", c && c.pending.length <= 0.3 * 220, `pending ${c.pending.length}`);
            }, "b-flood"],
            [11.0, () => b.replyEnd(flood)],
            [11.8, () => check("flood: every word on screen 0.85 s after the stream", newest("hermes").pending.length === 0, `pending ${newest("hermes").pending.length}`)],
            [11.85, () => b.followupStart(6)],

            // C. a follow-up that was only noise: the card retires, the conversation stays
            [12.4, () => b.listen()],
            [12.9, () => b.finalText("", true)],
            [13.8, () => check("noise follow-up retired, conversation alive", b.phase === "talk" && !b.stack().some(c => c.role === "live"), b.phase), "c-noise"],

            // D. an empty reply
            [14.0, () => b.listen()],
            [14.3, () => b.partial("Still there?")],
            [14.6, () => b.finalText("Still there?", false)],
            [14.65, () => b.thinking()],
            [15.2, () => b.replyEnd("  ")],
            [16.0, () => {
                const c = newest("hermes");
                check("empty reply shows 'No reply.' muted", c && c.muted && c.text === "No reply.", c ? c.text : "");
            }, "d-empty"],

            // E. rapid turns: slots recycle, never more than three cards on screen
            ...[0, 1, 2, 3].reduce((all, k) => {   // (no flatMap in QML's JS)
                const t = 16.2 + k * 0.9;
                return all.concat([[t, () => b.listen()], [t + 0.15, () => b.finalText("Turn " + (k + 1), false)],
                                   [t + 0.2, () => b.thinking()], [t + 0.5, () => b.replyEnd("Reply " + (k + 1) + ".")]]);
            }, []),
            [20.3, () => {
                const shown = b.stack().filter(c => c.hw.target > 0);
                check("rapid turns: at most 3 cards shown", shown.length <= 3, `${shown.length} shown, ${active().length} active`);
                check("rapid turns: newest reply is at the bottom", b.stack()[0].text === "Reply 4.", b.stack()[0].text);
                const lit = b.stack().filter(c => c.role === "you" && c.glow > 0.02);
                check("settled 'you' cards don't glow", lit.length === 0, lit.map(c => c.glow.toFixed(2)).join(" "));
            }, "e-rapid"],

            // F. error, unicode and an unbreakable URL
            [20.5, () => b.listen()],
            [20.7, () => b.finalText("寿司はどこ？ 🍣 café naïve", false)],
            [20.75, () => b.thinking()],
            [21.2, () => b.replyEnd("See https://example.com/a/really/long/path/that/never/breaks/anywhere/at/all/because/it/is/one/word/okay for 寿司 🍣.")],
            [22.4, () => {
                const c = newest("hermes");
                check("URL card no wider than the max", c.tw <= b.maxW + 0.5, `${c.tw.toFixed(0)} vs ${b.maxW}`);
            }, "f-unicode"],
            [22.5, () => b.listen()],
            [22.7, () => b.finalText("And the weather?", false)],
            [22.75, () => b.thinking()],
            [23.3, () => b.replyError("OpenCode Go: 429 rate limited")],
            [24.0, () => check("error reply muted", newest("hermes").muted), "g-error"],

            // H. cancelled mid-stream: everything closes
            [24.2, () => b.listen()],
            [24.4, () => b.finalText("Tell me a long story", false)],
            [24.45, () => b.thinking()],
            ...Array.from({ length: 6 }, (_, i) => [24.8 + i * 0.1, () => b.reply(flood.slice(0, 40 * (i + 1)))]),
            [25.4, () => b.end()],
            [25.5, () => b.reply(flood.slice(0, 400))],   // a straggler after the end must not resurrect anything
            [27.6, () => check("end mid-stream closes fully", b.phase === "hidden" && active().length === 0, `${b.phase}, ${active().length} active`), "h-closed"],

            // I. listen() while hidden wakes; J. a wake during the close starts clean
            [27.8, () => b.listen()],
            [28.2, () => check("listen while hidden wakes", b.phase === "talk" && active().length === 1, b.phase)],
            [28.3, () => b.dismiss()],
            [28.45, () => b.wake("hey_hermes")],
            [29.2, () => check("wake during close starts clean", b.phase === "talk" && active().length === 1, `${b.phase}, ${active().length}`), "j-rewake"],
            // K. Hermes tools and approvals
            [29.3, () => b.partial("What's the weather")],
            [29.4, () => b.finalText("What's the weather in Austin?", false)],
            [29.45, () => b.thinking()],
            [29.8, () => b.tool("Searching the web")],
            [30.4, () => {
                const c = newest("hermes");
                check("tool shows its label while working", c.placeholder === "Searching the web…" && c.thinking && c.words.count === 0, c.placeholder);
            }, "k-tool"],
            [30.5, () => b.reply("It's 48 degrees ")],
            [30.9, () => check("words replace the tool status", !newest("hermes").thinking && newest("hermes").words.count > 0)],
            [31.0, () => b.replyEnd("It's 48 degrees and cloudy.")],
            [31.2, () => b.listen()],
            [31.4, () => b.finalText("Delete my old screenshots", false)],
            [31.45, () => b.thinking()],
            [31.9, () => b.approval("May I delete 214 files in ~/Pictures/Screenshots? Say yes or no.")],
            [32.0, () => b.followupStart(15)],
            [32.8, () => {
                const c = newest("hermes");
                check("approval question shown, droplet listening", c.text.startsWith("May I") && !c.streaming && b.followup, c.text);
            }, "l-approval"],
            [33.0, () => b.listen()],
            [33.2, () => b.finalText("Yes.", false)],
            [33.25, () => b.thinking()],
            [33.8, () => b.replyEnd("Done, 214 screenshots are gone.")],
            [34.6, () => check("conversation carries on after the answer", newest("hermes").text.startsWith("Done") && b.stack().filter(c => c.hw.target > 0).length <= 3), "m-after"],
            [34.7, () => {
                console.log(fails ? `EDGE: ${fails} FAILED` : "EDGE: all passed");
                Qt.quit();
            }]
        ]

        function advance() {
            if (!script) {
                console.log("EDGE: FAIL script did not build");
                Qt.quit();
                return;
            }
            const t = frame / 60;
            let shot = "";
            while (step < script.length && script[step][0] <= t) {
                const s = script[step++];
                s[1]();
                if (s[2])
                    shot = s[2];
            }
            b.level = 0.02;
            b.tick(1 / 60);
            frame++;
            if (shot && out)
                stage.grabToImage(r => r.saveToFile(out + "/" + shot + ".jpg"));
        }

        // One step per rendered frame (as live), so layout keeps up; the timeline is in frames, not wall time.
        FrameAnimation {
            running: win.b !== null
            onTriggered: win.advance()
        }
    }
}
