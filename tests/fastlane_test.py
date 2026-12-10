"""Fast lane without network or desktop side effects: routing, hand-off to Hermes, Hermes being told about
fast-lane turns, a model that goes quiet after acting, and the tools with the shell stubbed out.
Run: .venv/bin/python tests/fastlane_test.py"""
import json
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import fastlane  # noqa: E402

fails = 0


def check(name, ok, detail: object = ""):
    global fails
    fails += not ok
    print(("ok   " if ok else "FAIL ") + name + ("" if ok else f"  ({detail})"))


class FakeHermes:
    label = "davinci"

    def __init__(self):
        self.asked, self.session, self.history, self.pending = [], "s1", [], None
        self.on_tool = self.on_approval = None

    def reset(self):
        pass

    def stop(self, wait=False):
        pass

    def answer(self, choice):
        return True

    def ask(self, text, on_delta, on_done, on_error, context=""):
        self.asked.append((text, context))
        on_done("hermes says hi")


def scripted(*replies):
    """Stand-in for one model call per reply: (text, [tool calls])."""
    it = iter(replies)
    return lambda messages, session, cancel, on_delta, must_use_tool=False: next(it)


def call(name, args="{}"):
    return {"id": "c1", "name": name, "args": args}


def run(router, text):
    out, done = {}, threading.Event()
    router.ask(text, lambda t: None, lambda t: (out.update(text=t), done.set()), lambda m: (out.update(err=m), done.set()))
    done.wait(5)
    return out


ran = []
fastlane.RUN = {"system_status": lambda: ran.append("status") or {"ram_used_gib": 20},
                "set_volume": lambda percent=None, change=None: ran.append(("vol", percent)) or {"volume_percent": percent}}
hermes = FakeHermes()
r = fastlane.Router(hermes, "m")
r.fast.gw.key = "k"
tools = []
r.on_tool = lambda label, detail: tools.append(label)

r.fast._stream = scripted(("", [call("system_status")]), ("About 20 gigabytes.", []))
out = run(r, "How much RAM am I using?")
check("desktop request answered locally", out.get("text") == "About 20 gigabytes." and not hermes.asked and ran == ["status"], (out, hermes.asked))
check("tool label shown", tools == ["Checking the system"], tools)

out = run(r, "What's the capital of Australia?")
check("other requests go straight to Hermes", hermes.asked[-1][0] == "What's the capital of Australia?", hermes.asked)
check("Hermes is told about the fast-lane turn", "About 20 gigabytes." in hermes.asked[-1][1], hermes.asked[-1][1])

r.fast._stream = scripted(("", [call("hand_to_hermes")]))
out = run(r, "Play some music by Bonobo")
check("hand_to_hermes passes the turn on", hermes.asked[-1][0] == "Play some music by Bonobo" and hermes.asked[-1][1] == "", hermes.asked[-1])

r.fast._stream = scripted(("", [call("set_volume", '{"percent": 30}')]))
ran.clear()
out = run(r, "Set the volume to 30")
check("an action is phrased locally, without a second model call", out.get("text") == "Volume's at 30 percent."
      and ran == [("vol", 30)], (out, ran))

r.fast._stream = scripted(("", [call("system_status")]), ("", []), ("", []))
ran.clear()
out = run(r, "How much RAM is free?")
check("quiet after looking says Done, never re-runs it in Hermes", out.get("text") == "Done." and ran == ["status"]
      and hermes.asked[-1][0] != "How much RAM is free?", (out, ran))

check("timer and media phrasing", fastlane.said("set_timer", {}, {"started": True, "seconds": 3660, "label": "tea"})
      == "Timer for tea set for 1 hour and 1 minute." and fastlane.said("media", {"action": "next"},
      {"title": "Kerala", "artist": "Bonobo"}) == "Now playing Kerala by Bonobo."
      and fastlane.said("media", {"action": "status"}, {}) is None)

r.fast._stream = scripted(("", []))
n = len(hermes.asked)
out = run(r, "Turn the volume down")
check("no tool and no text falls back to Hermes", len(hermes.asked) == n + 1, hermes.asked)

r.fast._stream = lambda *a, **k: (_ for _ in ()).throw(fastlane.urllib.error.URLError("down"))
out = run(r, "How much RAM is free?")
check("fast lane network error falls back to Hermes", out.get("text") == "hermes says hi", out)

# The real tools, shell stubbed
calls = []
fastlane.sh = lambda *cmd: calls.append(cmd) or ("Volume: 0.40 [MUTED]" if cmd[:2] == ("wpctl", "get-volume") else "")
fastlane.RUN = {}  # unused below
check("relative volume uses wpctl's step syntax", fastlane.set_volume(change=-10)["volume_percent"] == 40
      and ("wpctl", "set-volume", "-l", "1.0", "@DEFAULT_AUDIO_SINK@", "10%-") in calls, calls)
check("volume clamps to 100", (fastlane.set_volume(percent=150), calls[-2])[1][-1] == "100%", calls[-2])
check("muted state reported", fastlane.mute(True)["muted"] is True)
t = fastlane.set_timer(300, "tea")
check("timer is a transient systemd user timer + notify-send", calls[-1][0] == "systemd-run" and "--on-active=300" in calls[-1]
      and calls[-1][-2:] == ("tea", "Time's up.") and t["seconds"] == 300, calls[-1])
s = fastlane.system_status()
check("system status reads /proc and sysfs", s["ram_total_gib"] > 0 and "uptime_hours" in s, s)

for text, want in [("How much RAM am I using?", True), ("turn it up louder", True), ("what's playing", True),
                   ("set a timer for ten minutes", True), ("what's the weather", False), ("tell me a joke", False)]:
    check(f"desktop? {text!r} = {want}", bool(fastlane.DESKTOP.search(text)) == want)

# --llm local: qwen4 with thinking off while the Strata slot is free, else Go with the fast model
import chat  # noqa: E402
gw = chat.Gateway("local", "claude-haiku-5-5")
for free, url, model in [(True, chat.LOCAL_URL, "qwen4"), (False, chat.URL, "claude-haiku-5-5")]:
    chat.local_free = lambda free=free: free
    req = gw.request({"messages": []}, "s")
    body = json.loads(req.data)
    check(f"local gateway, slot {'free' if free else 'busy'} -> {model}", req.full_url.startswith(url)
          and body["model"] == model and ("chat_template_kwargs" in body) == free and gw.last == ("local" if free else "go"))
chat.local_free = lambda timeout=0.3: False
print("FAIL" if fails else "PASS")
sys.exit(1 if fails else 0)
