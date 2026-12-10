"""mono (monod) as the brain: JSON lines over its unix socket, one connection and reader thread per brain.

Same shape as HermesAgent (reset/ask/stop/answer/history, on_tool/on_approval), plus on_display and on_announce.
Socket: $MONO_SOCKET, else $XDG_RUNTIME_DIR/mono/mono.sock. Every message carries "v": 1 (src/protocol.rs in mono).
The connection is made lazily on ask and again after it drops. Callbacks run on the reader thread.
"""

import json
import os
import socket
import threading
import uuid
from pathlib import Path

VERSION = 1
MAX_LINE = 1 << 20
SUFFIX = "Say yes or no."


def socket_path():
    if os.environ.get("MONO_SOCKET"):
        return os.environ["MONO_SOCKET"]
    return str(Path(os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}") / "mono" / "mono.sock")


class MonoBrain:
    label = "mono"

    def __init__(self):
        self.history = []  # only for the engine's "has this conversation started" check; monod holds the real one
        self.conv = str(uuid.uuid4())
        self.turns = 0
        self.pending = None  # confirm_id waiting for a yes/no
        self.on_tool = lambda label, detail: None
        self.on_approval = lambda question, event: None
        self.on_display = lambda kind, ref: None
        self.on_announce = lambda text: None
        self._lock = threading.RLock()
        self._sock = None
        self._turn = None  # the live turn: {"conv", "on_delta", "on_done", "on_error"}; None when idle or cancelled

    def _connect(self):
        """Open the socket and say hello; True when connected. Caller holds the lock."""
        if self._sock:
            return True
        s = socket.socket(socket.AF_UNIX)
        s.settimeout(2)
        try:
            s.connect(socket_path())
            s.settimeout(None)
            s.sendall(self._line({"type": "hello", "client": "hermes-wake"}))
        except OSError:
            s.close()
            return False
        self._sock = s
        threading.Thread(target=self._read, args=(s,), daemon=True).start()
        return True

    @staticmethod
    def _line(msg):
        return (json.dumps({"v": VERSION, **msg}) + "\n").encode()

    def _send(self, msg):
        with self._lock:
            if not self._sock:
                return False
            try:
                self._sock.sendall(self._line(msg))
                return True
            except OSError:
                self._drop(self._sock)
                return False

    def _drop(self, s):
        with self._lock:
            if self._sock is s:
                self._sock = None
            try:
                s.close()
            except OSError:
                pass

    def reset(self):
        self.stop()
        with self._lock:
            if self.turns:
                self._send({"type": "end", "conv": self.conv})
            self.conv = str(uuid.uuid4())
            self.turns = 0
            self.history = []

    def stop(self, wait=False):
        with self._lock:
            turn, self._turn = self._turn, None
            self.pending = None
            if turn:
                self._send({"type": "cancel", "conv": turn["conv"]})

    def ask(self, text, on_delta, on_done, on_error, context=""):
        """context (the fast lane's turns) is unused: monod has its own fast path and history."""
        with self._lock:
            if not self._connect():
                err = "mono isn't running."
            else:
                self._turn = {"conv": self.conv, "on_delta": on_delta, "on_done": on_done, "on_error": on_error}
                self.history.append({"role": "user", "content": text})
                if self._send({"type": "ask", "conv": self.conv, "text": text, "source": "voice"}):
                    return
                self._turn = None
                err = "mono isn't running."
        on_error(err)

    def answer(self, choice):
        """choice: True/False or the "once"/"deny" strings yes_or_no returns."""
        with self._lock:
            cid, self.pending = self.pending, None
            if cid is None:
                return False
            return self._send({"type": "answer", "conv": self.conv, "confirm_id": cid,
                               "yes": choice is True or choice == "once"})

    def _read(self, s):
        buf = b""
        try:
            while True:
                chunk = s.recv(65536)
                if not chunk:
                    break
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    if len(line) > MAX_LINE:
                        raise OSError("oversize line")
                    if line.strip() and self._handle(line, s) is False:
                        return
                if len(buf) > MAX_LINE:
                    raise OSError("oversize line")
        except OSError:
            pass
        self._drop(s)
        with self._lock:
            turn, self._turn = self._turn, None
            self.pending = None
        if turn:
            turn["on_error"]("mono went away.")

    def _handle(self, line, s):
        """False when the connection must close."""
        try:
            msg = json.loads(line)
            kind = msg["type"]
        except (ValueError, KeyError, TypeError):
            return True
        if msg.get("v") != VERSION:
            with self._lock:
                turn, self._turn = self._turn, None
            self._drop(s)
            if turn:
                turn["on_error"]("mono speaks a newer protocol.")
            return False
        with self._lock:
            turn = self._turn
            mine = turn is not None and msg.get("conv") == turn["conv"]
            if kind in ("done", "error") and (mine or (kind == "error" and msg.get("conv") is None and turn)):
                self._turn = None
                self.pending = None
                if kind == "done":
                    self.turns += 1
                    self.history.append({"role": "assistant", "content": msg.get("text", "")})
            if kind == "confirm" and mine:
                self.pending = msg.get("confirm_id")
        if kind == "announce":
            self.on_announce(str(msg.get("text", "")))
        elif not turn:
            return True  # idle or cancelled: late deltas, tools, confirms, dones are dropped
        elif kind == "delta" and mine:
            turn["on_delta"](msg.get("text", ""))
        elif kind == "tool" and mine:
            self.on_tool(msg.get("label", ""), msg.get("detail", ""))
        elif kind == "confirm" and mine:
            q = str(msg.get("question", "")).strip()
            self.on_approval(q if q.endswith(SUFFIX) else f"{q} {SUFFIX}", msg)
        elif kind == "display" and mine:
            self.on_display(msg.get("kind", ""), msg.get("ref", ""))
        elif kind == "done" and mine:
            turn["on_done"](msg.get("text", ""))
        elif kind == "error" and (mine or msg.get("conv") is None):
            turn["on_error"](msg.get("message") or "mono failed.")
        return True
