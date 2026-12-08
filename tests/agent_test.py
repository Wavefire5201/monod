"""HermesAgent against a fake Hermes Runs API (no network): streamed text, a tool, an approval answered
by voice, a failed run, stopping, and yes/no parsing. Run: .venv/bin/python tests/agent_test.py"""
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agent import HermesAgent, yes_or_no  # noqa: E402

posts = []             # (path, body) the client sent
approved = threading.Event()
SCRIPT = {}            # run input -> list of events (or "WAIT_APPROVAL")


class Fake(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _json(self, obj, code=200):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        assert self.headers["Authorization"] == "Bearer k"
        posts.append((self.path, body))
        if self.path == "/v1/runs":
            self._json({"run_id": "run_" + body["input"].split()[0], "status": "started"}, 202)
        elif self.path.endswith("/approval"):
            approved.set()
            self._json({"ok": True})
        else:
            self._json({"status": "stopping"})

    def do_GET(self):
        if self.path.endswith("/events"):
            key = self.path.split("/")[3][4:]
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for ev in SCRIPT[key]:
                if ev == "WAIT_APPROVAL":
                    approved.wait(5)
                    continue
                if ev == "HANG":
                    time.sleep(3)
                    return
                self.wfile.write(b": keepalive\n\n")
                self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode())
                self.wfile.flush()
                time.sleep(0.02)
        else:  # run status: the gateway's pending control identity
            self._json({"status": "waiting_for_approval",
                        "pending_controls": [{"prompt_id": "p1", "execution_generation": 3}]})


SCRIPT["weather"] = [
    {"event": "message.delta", "delta": "Let me check."},
    {"event": "tool.started", "tool": "web_search", "preview": "austin weather"},
    {"event": "tool.completed", "tool": "web_search", "error": False},
    {"event": "message.delta", "delta": "It's **48°F** "},
    {"event": "message.delta", "delta": "and cloudy."},
    {"event": "run.completed", "output": "It's **48°F** and cloudy."},
]
SCRIPT["delete"] = [
    {"event": "approval.request", "command": "rm -rf ~/x", "description": "delete ~/x recursively",
     "choices": ["once", "deny"]},
    "WAIT_APPROVAL",
    {"event": "message.delta", "delta": "Done."},
    {"event": "run.completed", "output": "Done."},
]
SCRIPT["broken"] = [{"event": "run.failed", "error": "provider timed out"}]
SCRIPT["slow"] = ["HANG"]

srv = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
threading.Thread(target=srv.serve_forever, daemon=True).start()
fails = 0


def check(name, ok, detail: object = ""):
    global fails
    fails += not ok
    print(("ok   " if ok else "FAIL ") + name + ("" if ok else f"  ({detail})"))


def turn(agent, text):
    got = {"deltas": [], "tools": [], "approvals": [], "done": None, "error": None}
    fin = threading.Event()
    agent.on_tool = lambda label, detail: got["tools"].append((label, detail))
    agent.on_approval = lambda q, ev: got["approvals"].append(q)
    agent.ask(text, got["deltas"].append,
              lambda t: (got.__setitem__("done", t), fin.set()),
              lambda m: (got.__setitem__("error", m), fin.set()))
    return got, fin


a = HermesAgent({"HERMES_API_URL": f"http://127.0.0.1:{srv.server_port}/v1", "HERMES_API_KEY": "k"})
a.reset()
sid = a.session

got, fin = turn(a, "weather in austin")
fin.wait(5)
check("run carries our session and voice instructions",
      posts[0][1].get("session_id") == sid and "voice overlay" in posts[0][1].get("instructions", ""), posts[0][1])
check("tool start becomes a friendly label", got["tools"] == [("Searching the web", "austin weather")], got["tools"])
check("commentary before a tool is dropped, answer streams in plain text",
      got["deltas"][-1] == "It's 48°F and cloudy." and "Let me check." not in got["deltas"][-1], got["deltas"])
check("final answer is the run's output, markdown stripped", got["done"] == "It's 48°F and cloudy.", got["done"])
check("history counts the turn", len(a.history) == 2, a.history)

got, fin = turn(a, "delete ~/x")
for _ in range(100):
    if got["approvals"]:
        break
    time.sleep(0.02)
check("approval becomes a spoken question", got["approvals"] == ["May I delete ~/x recursively? Say yes or no."], got["approvals"])
check("answer sends the gateway's prompt identity", a.answer("once") and posts[-1] ==
      ("/v1/runs/run_delete/approval", {"choice": "once", "request_id": "p1", "execution_generation": 3}), posts[-1])
fin.wait(5)
check("run continues after the yes", got["done"] == "Done.", got)
check("same session across turns", all(p[1].get("session_id") == sid for p in posts if p[0] == "/v1/runs"))

got, fin = turn(a, "broken thing")
fin.wait(5)
check("failed run reports an error", got["error"] == "Hermes: provider timed out", got)

got, fin = turn(a, "slow thing")
time.sleep(0.3)
a.stop()
time.sleep(0.3)
check("stop asks Hermes to stop the run", ("/v1/runs/run_slow/stop", {}) in posts, posts[-1])
fin.wait(3.5)
check("a stopped run reports nothing", got["done"] is None and got["error"] is None, got)

for text, want in [("Yes.", "once"), ("yeah go ahead", "once"), ("Sure, do it", "once"), ("No.", "deny"),
                   ("don't do that", "deny"), ("yes, no wait", "deny"), ("do not", "deny"), ("Hmm, what?", None)]:
    check(f"yes_or_no({text!r}) = {want}", yes_or_no(text) == want, yes_or_no(text))

print("FAIL" if fails else "PASS", f"({fails} failed)" if fails else "")
sys.exit(1 if fails else 0)
