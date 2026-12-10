"""Always-on wake word listener and voice chat loop. Emits JSON lines on stdout for the overlay.

Events: ready, wake {keyword}, listen (a follow-up turn started without the wake word),
state {idle|listening|finishing|thinking|replying|followup_pending|followup, window?}, level {rms},
partial {text}, final {text, cancelled}, reply {text} (streamed, full text so far),
reply_end {text}, reply_error {message}, tool {label, detail} (Hermes started a tool),
approval {text} (Hermes asks permission; the next utterance answers yes or no), end (conversation over), error {message},
announce {text} (mono said something unprompted while idle), display {kind, ref} (mono wants something shown),
rejected {where: wake|barge_in|followup, score} (the speaker check turned a voice away; --speaker me).
followup_pending: the reply is complete but still being spoken; the follow-up ring shows full and holds until
state followup (with window) starts it draining. ready {phrases, model} carries the brain label ("mono", "hermes", ...).
Stdin commands: "trigger" (fake a wake), "cancel", "ask <text>" (type instead of speak).
"""

import argparse
import collections
import json
import os
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import wave
from pathlib import Path

import numpy as np

from agent import HermesAgent, load_config as hermes_config, yes_or_no
from fastlane import Router
from monobrain import MonoBrain
from chat import PROVIDERS, Chat
from speech import DEFAULT_VOICE, Speaker
from wake import PHRASES, SR, WakeDetector, make_vad, strip_wake

BLOCK = 1600  # 100 ms
VAD_PRIME = 0.6  # s of the wake audio replayed into the reset VAD


_out = threading.Lock()
_mirror = None  # queue of events for --mirror
_mirror_level_at = 0.0
_mirror_when = "always"  # or "screen-off": only while every desktop monitor is asleep
_mirror_live = False     # whether the current conversation is being mirrored


def screens_off():
    """True when every Hyprland monitor is DPMS-off (or none is active). False if it can't tell."""
    try:
        out = subprocess.run(["hyprctl", "monitors", "-j"], capture_output=True, text=True, timeout=2).stdout
        return all(not m.get("dpmsStatus", True) for m in json.loads(out))
    except (OSError, ValueError, subprocess.SubprocessError):
        return False


def _mirror_put(line):
    if _mirror.qsize() < 200:
        _mirror.put(line)


def emit(kind, **data):
    line = json.dumps({"type": kind, **data})
    with _out:
        sys.stdout.write(line + "\n")
        sys.stdout.flush()
    if _mirror is None:
        return
    global _mirror_level_at, _mirror_live
    if kind in ("wake", "listen"):
        # Decided per turn: a conversation shows on the TV only while the desk screen is off. If the
        # screen wakes mid-conversation the TV is told it ended; if it sleeps, the TV joins at this turn.
        live = _mirror_when == "always" or screens_off()
        if _mirror_live and not live:
            _mirror_put(json.dumps({"type": "end"}))
        _mirror_live = live
    if kind == "ready":
        _mirror_put(line)
        return
    if not _mirror_live:
        return
    if kind == "level":  # the TV only needs ~10 a second
        now = time.monotonic()
        if now - _mirror_level_at < 0.1:
            return
        _mirror_level_at = now
    _mirror_put(line)
    if kind == "end":
        _mirror_live = False


def start_mirror(url, when="always"):
    """POST conversation events to url (e.g. tv-desk's /api/hermes) so another screen can follow along."""
    global _mirror, _mirror_when
    _mirror = queue.Queue()
    _mirror_when = when

    def pump():
        warned = False
        while True:
            line = _mirror.get()
            try:
                req = urllib.request.Request(url, line.encode(), {"Content-Type": "application/json"})
                urllib.request.urlopen(req, timeout=2).read()
                warned = False
            except OSError as e:
                if not warned:
                    sys.stderr.write(f"mirror: {e}\n")
                    warned = True

    threading.Thread(target=pump, daemon=True).start()


TRAILING = set("""a an the and or but so to of for with in on at from by about like um uh my your our their
this that these those if because then than is are was were be am i we you he she they it's what's when where which
who how and,""".split())


def sounds_finished(text):
    """The transcript ends a sentence: final punctuation, not an ellipsis, not a dangling function word."""
    t = text.strip()
    if not t or t.endswith("...") or t.endswith("…") or t[-1] not in ".?!":
        return False
    last = t.rstrip(".?!").split()[-1].lower().strip(",") if t.rstrip(".?!").split() else ""
    return last not in TRAILING


HEX_API = Path.home() / ".local/share/hex/local-api.json"
_hex_seen = (0.0, False)


def hex_service_up():
    """Whether the hex service is running (its pid from local-api.json is alive); rechecked every 5 s."""
    global _hex_seen
    now = time.monotonic()
    if now - _hex_seen[0] < 5:
        return _hex_seen[1]
    try:
        os.kill(int(json.loads(HEX_API.read_text())["pid"]), 0)
        up = True
    except (OSError, ValueError, KeyError, TypeError):
        up = False
    _hex_seen = (now, up)
    return up


class Transcriber:
    """Runs `hex transcribe` on a snapshot of the utterance, one job at a time."""

    def __init__(self, model, phrase=PHRASES["hermes"]):
        self.model = model
        self.dir = Path(os.environ.get("XDG_RUNTIME_DIR", tempfile.gettempdir())) / "hermes-wake"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.busy = threading.Lock()
        self.n = 0
        self.through_wake = False
        self.phrase = phrase

    def run(self, samples, retries=0, raw=False, name=None, timeout=20):
        """The transcript, with the wake phrase stripped unless raw. None when hex couldn't answer."""
        self.n += 1
        path = self.dir / (name or f"utt-{self.n % 4}.wav")
        pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2")
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SR)
            w.writeframes(pcm.tobytes())
        cmd = ["hex", "transcribe", str(path), "--json"]
        if self.model:
            cmd += ["--model", self.model]
        text = None
        for attempt in range(retries + 1):
            try:
                out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
                reply = json.loads(out.stdout) if out.stdout.strip() else {}
            except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError) as e:
                if not raw:
                    emit("error", message=f"hex transcribe failed: {e}")
                break
            if reply.get("status") == "transcript":
                text = reply.get("text", "")
                break
            if reply.get("code") == "no-speech":  # nothing said yet, not a failure
                text = ""
                break
            if reply.get("code") != "busy" or attempt == retries:
                if not raw:
                    emit("error", message=reply.get("message") or out.stderr.strip() or "hex transcribe failed")
                break
            time.sleep(0.15 if retries > 2 else 0.03)
        if raw:
            return text
        text = text or ""
        # On the wake turn the clip starts before the wake phrase ("Hey Mono, what time is it?").
        return strip_wake(text, self.phrase) if self.through_wake else self.phrase.prefix.sub("", text).strip()

    def wake_check(self, samples):
        """For the wake detector: the raw transcript; "" when hex is busy; None when its service is down (the
        keyword spotter then decides alone).
        Never without the hex service: `hex transcribe` would then load the model itself, every call."""
        if not hex_service_up():
            return None
        # Busy means hex is taking a dictation: whatever is being said there isn't meant for us.
        text = self.run(samples, retries=1, raw=True, name="wake.wav", timeout=3)
        return "" if text is None else text

    def final(self, samples):
        # Wait out any in-flight partial: hex serves one transcription at a time.
        with self.busy:
            return self.run(samples, retries=20)

    def check_async(self, samples, cb):
        """Like partial_async, but waits its turn instead of skipping when hex is busy."""
        def job():
            with self.busy:
                cb(self.run(samples, retries=5))

        threading.Thread(target=job, daemon=True).start()

    def partial_async(self, samples, cb):
        if not self.busy.acquire(blocking=False):
            return

        def job():
            try:
                cb(self.run(samples))
            finally:
                self.busy.release()

        threading.Thread(target=job, daemon=True).start()


class Engine:
    """idle → (wake) listening → finishing → thinking → replying → followup → (speech) listening …
    followup times out → end, idle. Without chat, finishing goes straight back to idle."""

    PREROLL = 0.6  # s of audio kept before a follow-up turn's speech is detected

    def __init__(self, args):
        self.args = args
        self.vad = make_vad(min_silence=0.1)  # turn-end timing counts from here, so report silence quickly
        self.tx = Transcriber(args.model, PHRASES[args.wake])
        # Without confirmation the keyword spotter decides alone, as before (and misses ~half of varied voices).
        self.wake_det = WakeDetector(self.tx.wake_check if args.confirm else (lambda _s: None), self.vad,
                                   self.tx.phrase)
        self.voice_id = self.load_voice_id(args)
        self.chat, self.brain_label = self.make_brain(args)
        self.queued_announce = None  # latest announcement that arrived mid-conversation, spoken once idle
        self.approving = False  # Hermes asked for permission; the next utterance answers it
        self.cmds = queue.Queue()
        # Replies are spoken too. The mic hears the speakers, so while it talks only the wake phrase (barge-in)
        # is listened for, and the follow-up window opens once it has finished.
        self.speaker = None
        if self.chat and args.voice != "off":
            self.speaker = Speaker(args.voice, args.voice_device)
            self.speaker.on_done = lambda: self.cmds.put("_spoken")
            self.speaker.on_start = lambda: emit("speaking")
        self.after_speech = None  # (reply words, window) of the follow-up to open once the speaker is done
        self.reply_text = ""
        self.preroll = collections.deque(maxlen=int(self.PREROLL * SR / BLOCK))
        self.reset_listen()
        self.mode = "idle"
        self.followup_left = 0.0

    def load_voice_id(self, args):
        """The speaker check for --speaker me, or None (= everyone) with one error event (logged by the overlay, not shown) if it can't load.
        A gate on waking, barge-in and follow-ups only; it never authorizes anything. Called from __init__."""
        if args.speaker != "me":
            return None
        try:
            from speaker import SpeakerCheck
            sc = SpeakerCheck()
            if sc.loaded:
                return sc
            why = "No voiceprint yet"
        except Exception as e:
            why = f"Voiceprint unusable ({e})"
        emit("error", message=f"{why}, so anyone can wake me. Run tests/enroll.py to enrol your voice.")
        return None

    def voice_ok(self, audio, where, tail=True):
        """Whether the enrolled voice said it. Always True without a voiceprint (--speaker any, or none enrolled)
        or when the check can't tell or fails: the user is never locked out. Wake and barge-in audio runs from the
        start of the stretch of speech, so its tail is scored too (a reply or a TV may fill the head); a follow-up
        is judged on its first seconds. Each score is computed once, on capped audio."""
        if self.voice_id is None:
            return True
        try:
            ok, score = self.voice_id.check(audio, tail)
            if ok:
                return True
        except Exception as e:
            print(f"speaker check failed, accepting: {e!r}", file=sys.stderr, flush=True)
            return True
        emit("rejected", where=where, score=None if score is None else round(float(score), 3))
        return False

    def make_brain(self, args):
        brain = args.brain if args.chat else "none"
        if brain == "auto":
            brain = "hermes" if hermes_config() else "opencode"
        if brain == "hermes":
            agent = Router(HermesAgent(), args.fast_model, args.llm) if args.fast_lane else HermesAgent()
            agent.on_tool = lambda label, detail: emit("tool", label=label, detail=detail[:200])
            agent.on_approval = lambda question, _ev: self.cmds.put("_approval " + question)
            return agent, agent.label
        if brain == "mono":
            mono = MonoBrain()
            mono.on_tool = lambda label, detail: emit("tool", label=label, detail=detail[:200])
            mono.on_approval = lambda question, _ev: self.cmds.put("_approval " + question)
            mono.on_display = lambda kind, ref: emit("display", what=kind, ref=ref)
            mono.on_announce = lambda text: self.cmds.put("_announce " + text)
            return mono, mono.label
        if brain == "opencode":
            return Chat(args.chat_model, provider=args.llm), args.chat_model
        return None, ""

    def reset_listen(self):
        self.utt = []
        self.heard_speech = False
        self.silence = 0.0
        self.elapsed = 0.0
        self.since_partial = 0.0
        self.last_partial = ""
        self.early = None  # (text) from the transcript taken at the first short pause, or "" while it runs

    def set_mode(self, mode, **extra):
        self.mode = mode
        emit("state", state=mode, **extra)
        if mode == "idle" and self.queued_announce:
            text, self.queued_announce = self.queued_announce, None
            self.cmds.put("_announce " + text)

    def wake(self, keyword, heard=None):
        """heard: the detector's Wake, whose audio (the wake phrase and whatever followed it) starts the turn."""
        emit("wake", keyword=keyword)
        self.approving = False
        self.hush()
        if self.speaker:
            self.speaker.warm()  # loads while you talk and it thinks
        if self.chat:
            self.chat.reset()
        self.reset_listen()
        self.vad.reset()
        self.tx.through_wake = True
        if heard is not None and len(heard.audio):
            self.utt = [heard.audio]
            # Only words after the wake phrase count as the request having started. Wake confirmed after
            # "Hey Mono." and a pause: wait for the request (no-speech timeout), don't end the turn on silence.
            self.heard_speech = bool(strip_wake(heard.text, self.tx.phrase))
            # A fresh VAD hears ongoing speech as silence for its first few blocks; prime it so a request
            # still being spoken when the wake is confirmed isn't cut off at the first word gap. Not after a
            # bare wake phrase: its tail would read as the request starting.
            if self.heard_speech:
                self.vad.accept_waveform(heard.audio[-int(VAD_PRIME * SR):])
                while not self.vad.empty():
                    self.vad.pop()
        self.set_mode("listening")

    def hush(self):
        self.after_speech = None
        self.reply_text = ""
        if self.speaker:
            self.speaker.stop()

    def say(self, text, final=False):
        if self.speaker:
            self.speaker.feed(text, final)

    def end_conversation(self):
        self.approving = False
        self.hush()
        if self.chat:
            self.chat.stop()
            self.chat.reset()
        emit("end")
        self.wake_det.reset()
        self.set_mode("idle")

    def finish(self, cancelled=False, text=None):
        audio = np.concatenate(self.utt) if self.utt else np.zeros(0, np.float32)
        if (not cancelled and self.heard_speech and not self.tx.through_wake
                and not self.voice_ok(audio, "followup", tail=False)):
            # Someone else: retire their live card (a cancelled, empty final) and clear their words from the mirror,
            # and spend the time they took from the window, so chatter can't keep the mic open for ever.
            emit("final", text="", cancelled=True)
            self.followup_left -= self.elapsed
            if self.followup_left <= 0:
                self.end_conversation()
            else:
                self.start_followup(0, window=self.followup_left)
            return
        self.set_mode("finishing")
        if text is None:
            text = "" if cancelled or not self.heard_speech else self.tx.final(audio)
        emit("final", text=text, cancelled=cancelled or not text)
        if text and self.approving:
            self.answer_approval(text)
        elif text and self.chat:
            self.ask(text)
        elif self.chat and self.chat.history:
            self.end_conversation()  # a follow-up that turned out to be nothing
        else:
            self.wake_det.reset()
            self.set_mode("idle")

    def ask(self, text):
        self.hush()
        self.wake_det.reset()  # listens for a barge-in while it answers
        self.set_mode("thinking")
        self.chat.ask(text, self.on_reply, self.on_reply_end, self.on_reply_error)

    def on_reply(self, text):
        if self.mode == "thinking":
            self.set_mode("replying")
        if self.mode == "replying":
            emit("reply", text=text)
            self.reply_text = text
            self.say(text)

    def on_reply_end(self, text):
        if self.mode not in ("thinking", "replying"):
            return
        emit("reply_end", text=text)
        self.reply_text = text
        self.say(text, final=True)
        self.cmds.put("_followup " + str(len(text.split())))

    def on_reply_error(self, message):
        if self.mode not in ("thinking", "replying"):
            return
        emit("reply_error", message=message)
        self.hush()
        self.cmds.put("_followup 8")

    def echoes(self, text):
        """Whether a transcript heard while speaking is just the speakers: most of its words are the reply's."""
        words = re.findall(r"[a-z0-9']+", text.lower())
        said = set(re.findall(r"[a-z0-9']+", self.reply_text.lower()))
        return len(words) >= 2 and sum(w in said for w in words) >= 0.6 * len(words)

    def barge_in(self, heard):
        """The wake phrase while it was answering: stop talking and take a new turn in the same conversation."""
        emit("reply_end", text=self.reply_text or "Stopped.")
        self.hush()
        if self.chat:
            self.chat.stop()
        self.approving = False
        emit("listen")
        self.reset_listen()
        self.vad.reset()
        self.tx.through_wake = True
        self.utt = [heard.audio]
        self.heard_speech = bool(strip_wake(heard.text, self.tx.phrase))
        self.set_mode("listening")

    def answer_approval(self, text):
        choice = yes_or_no(text)
        if choice is None:
            emit("approval", text="Sorry, was that a yes or a no?")
            if self.speaker:
                self.hush()
                self.reply_text = "Sorry, was that a yes or a no?"
                self.say(self.reply_text, final=True)
                self.after_speech = (0, 10.0)
                self.set_mode("replying")
                emit("state", state="followup_pending")
            else:
                self.start_followup(0, window=10.0)
            return
        self.approving = False
        self.set_mode("thinking")  # the run resumes (or wraps up after a no) on the same stream
        if not self.chat.answer(choice):
            emit("reply_error", message="Couldn't send your answer to Hermes.")
            self.cmds.put("_followup 8")

    def start_followup(self, words, window=None):
        # Long enough to read the reply (or, once it has been spoken, to start answering), then reply
        # without the wake word.
        if window is None:
            window = min(10.0, 5.0 + 0.05 * words) if self.speaker else min(16.0, 5.0 + 0.28 * words)
        self.followup_left = window
        self.preroll.clear()
        self.vad.reset()
        self.set_mode("followup", window=round(self.followup_left, 1))

    def on_partial(self, text):
        if self.mode == "listening" and text and text != self.last_partial:
            self.last_partial = text
            emit("partial", text=text)

    def command(self, c):
        if isinstance(c, tuple):  # ("_early", utterance length when transcribed, text)
            _, n, text = c
            if self.mode == "listening" and self.early == "" and n <= len(self.utt):
                # Empty (only the wake phrase so far): settled for this pause, so don't re-check every block.
                self.early = text or "…"
            return
        verb, _, arg = c.partition(" ")
        if verb == "trigger" and self.mode == "idle":
            self.wake("manual")
        elif verb == "cancel":
            if self.mode == "listening":
                self.finish(cancelled=True)
            elif self.mode in ("thinking", "replying", "followup"):
                self.end_conversation()
        elif verb == "ask" and arg and self.mode in ("idle", "followup"):
            if self.mode == "idle":
                self.wake("typed")
                self.tx.through_wake = False
            else:
                emit("listen")
            emit("final", text=arg, cancelled=False)
            if self.approving:
                self.answer_approval(arg)
            elif self.chat:
                self.ask(arg)
            else:
                self.set_mode("idle")
        elif verb == "_followup" and self.mode in ("thinking", "replying"):
            if self.speaker and self.speaker.speaking:
                self.after_speech = (int(arg or 0), None)  # opened by "_spoken"
                emit("state", state="followup_pending")
            else:
                self.start_followup(int(arg or 0))
        elif verb == "_spoken" and self.after_speech and self.mode in ("thinking", "replying"):
            words, window = self.after_speech
            self.after_speech = None
            self.start_followup(words, window)
        elif verb == "_announce" and arg.strip():
            if self.mode == "idle":
                emit("announce", text=arg)
                self.reply_text = arg
                self.say(arg, final=True)
            else:
                self.queued_announce = arg  # busy: the latest one waits for idle
        elif verb == "_approval" and self.mode in ("thinking", "replying"):
            emit("approval", text=arg)
            self.approving = True
            if self.speaker:
                self.hush()
                self.reply_text = arg
                self.say(arg, final=True)
                self.after_speech = (0, 15.0)
                emit("state", state="followup_pending")
            else:
                self.start_followup(0, window=15.0)

    def feed(self, block):
        dt = len(block) / SR
        rms = float(np.sqrt(np.mean(block**2))) if len(block) else 0.0
        while not self.cmds.empty():
            self.command(self.cmds.get())

        if self.mode == "idle":
            heard = self.wake_det.feed(block)
            if heard and self.voice_ok(heard.audio, "wake"):
                self.wake(heard.keyword, heard)
            return

        if self.mode == "followup":
            emit("level", rms=round(rms, 4))
            self.preroll.append(block)
            self.vad.accept_waveform(block)
            speaking = self.vad.is_speech_detected()
            while not self.vad.empty():
                self.vad.pop()
            if speaking:
                emit("listen")
                self.reset_listen()
                self.tx.through_wake = False
                self.utt = list(self.preroll)
                self.heard_speech = True
                self.set_mode("listening")
                return
            self.followup_left -= dt
            if self.followup_left <= 0:
                self.end_conversation()
            return

        if self.mode in ("thinking", "replying") and self.speaker:
            heard = self.wake_det.feed(block)
            if (heard and not self.echoes(strip_wake(heard.text, self.tx.phrase) or heard.text)
                    and self.voice_ok(heard.audio, "barge_in")):
                self.barge_in(heard)
            return

        if self.mode != "listening":
            return
        emit("level", rms=round(rms, 4))
        self.utt.append(block)
        self.elapsed += dt
        self.since_partial += dt
        self.vad.accept_waveform(block)
        speaking = self.vad.is_speech_detected()
        while not self.vad.empty():
            self.vad.pop()
        if speaking:
            self.heard_speech = True
            self.silence = 0.0
            self.early = None  # they kept talking: whatever the pause looked like, it wasn't the end
        else:
            self.silence += dt

        # Early end: at a short pause, transcribe; if that reads as a finished sentence, stop waiting
        # for the full end-silence. A pause mid-thought ("set a timer for...") still waits it out.
        if self.heard_speech and self.args.early_silence and self.silence >= self.args.early_silence:
            if self.early is None:
                self.early = ""
                snapshot = len(self.utt)
                self.tx.check_async(np.concatenate(self.utt), lambda t, n=snapshot: self.cmds.put(("_early", n, t)))
            elif self.early and sounds_finished(self.early):
                self.finish(text=self.early)
                return

        if self.heard_speech and self.since_partial >= self.args.partial_every:
            self.since_partial = 0.0
            self.tx.partial_async(np.concatenate(self.utt), self.on_partial)

        if self.heard_speech and self.silence >= self.args.end_silence:
            self.finish()
        elif not self.heard_speech and self.elapsed >= self.args.no_speech_timeout:
            self.finish(cancelled=True)
        elif self.elapsed >= self.args.max_seconds:
            self.finish()

    def read_stdin(self):
        for line in sys.stdin:
            self.cmds.put(line.strip())
        # EOF: the overlay (our parent) is gone, so stop holding the mic, and stop any Hermes run still going.
        if not self.args.keep_alive:
            if self.chat:
                self.chat.stop(wait=True)
            os._exit(0)

    def run_mic(self):
        import sounddevice as sd

        threading.Thread(target=self.read_stdin, daemon=True).start()
        q = queue.Queue()

        def cb(indata, _frames, _time, _status):
            q.put(indata[:, 0].copy())

        with sd.InputStream(samplerate=SR, channels=1, dtype="float32", blocksize=BLOCK,
                            device=self.args.device, callback=cb):
            emit("ready", phrases=self.tx.phrase.ready, model=self.brain_label)
            self.set_mode("idle")
            while True:
                self.feed(q.get())

    def run_file(self, path, realtime):
        """Test mode: stream a WAV (any rate, mono) through the same path, then pad silence."""
        with wave.open(path) as w:
            rate, n = w.getframerate(), w.getnframes()
            x = np.frombuffer(w.readframes(n), "<i2").astype(np.float32) / 32768
        if rate != SR:
            x = np.interp(np.arange(0, len(x), rate / SR), np.arange(len(x)), x).astype(np.float32)
        x = np.concatenate([np.zeros(SR // 2, np.float32), x, np.zeros(SR * 4, np.float32)])
        emit("ready", phrases=self.tx.phrase.ready, model=self.brain_label)
        self.set_mode("idle")
        for i in range(0, len(x), BLOCK):
            self.feed(x[i:i + BLOCK])
            if realtime:
                time.sleep(BLOCK / SR)
        time.sleep(0.5)


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-confirm", dest="confirm", action="store_false",
                    help="wake on the keyword spotter alone (old behaviour) instead of confirming candidates with hex")
    ap.add_argument("--wake", choices=sorted(PHRASES), default="mono", help="wake phrase: hey mono (default) or hey hermes")
    ap.add_argument("--speaker", choices=["me", "any"], default="me",
                    help="me: only the enrolled voice (tests/enroll.py) wakes, barges in or continues; any: everyone")
    ap.add_argument("--device", default=None, help="input device name or index")
    ap.add_argument("--model", default=None, help="hex model id (default: hex's selected model)")
    ap.add_argument("--end-silence", type=float, default=1.3)
    ap.add_argument("--early-silence", type=float, default=0.2,
                    help="end the turn after this much silence when the transcript reads as a finished sentence; 0 disables")
    ap.add_argument("--no-speech-timeout", type=float, default=5.0)
    ap.add_argument("--max-seconds", type=float, default=30.0)
    ap.add_argument("--partial-every", type=float, default=0.45)
    ap.add_argument("--keep-alive", action="store_true", help="keep listening after stdin closes")
    ap.add_argument("--brain", choices=["auto", "hermes", "opencode", "mono"], default="auto",
                    help="hermes: the Hermes Agent API (tools, memory) from ~/.config/hermes-wake/hermes.env; "
                         "opencode: plain chat with --chat-model; mono: monod over its socket ($MONO_SOCKET); auto: hermes when configured")
    ap.add_argument("--llm", choices=PROVIDERS, default="local",
                    help="gateway for the fast lane and --brain opencode: go (OpenCode Go); local (the Qwen4 Strata server "
                         "on :8095, ~4x faster first token, Go whenever its one slot is busy); cpa (the local CLIProxyAPI "
                         "on :8317, ChatGPT/Copilot logins, ~0.4 s slower per call). Hermes picks its own.")
    ap.add_argument("--chat-model", default="gpt-5.6-luna",
                    help="OpenCode Go model for --brain opencode and the fast lane (free option: subq-savant-1.4-free)")
    ap.add_argument("--fast-model", default=None,
                    help="model for the fast lane (default: claude-haiku-5-5 on go and as local's fallback; gpt-5.6-luna on "
                         "cpa, which has no Claude)")
    ap.add_argument("--no-fast-lane", dest="fast_lane", action="store_false",
                    help="send desktop requests (volume, media, RAM, timers) to Hermes too")
    ap.add_argument("--no-chat", dest="chat", action="store_false", help="transcribe only")
    ap.add_argument("--voice", default=DEFAULT_VOICE,
                    help="Phonon voice that reads replies aloud (Hadley, Miles, Maeve, Harper, ...; "
                         "`uvx ptts -l en --list-voices`), or off for text only")
    ap.add_argument("--voice-device", default=None, help="output device name or index for the voice")
    ap.add_argument("--mirror", help="also POST every event to this URL (e.g. http://127.0.0.1:8790/api/hermes)")
    ap.add_argument("--mirror-when", choices=["always", "screen-off"], default="screen-off",
                    help="mirror a conversation only while every desktop monitor is asleep (default), or always")
    ap.add_argument("--file", help="feed a WAV instead of the mic (testing)")
    ap.add_argument("--realtime", action="store_true", help="with --file, pace at real time")
    args = ap.parse_args(argv)
    if args.fast_model is None:
        args.fast_model = "gpt-5.6-luna" if args.llm == "cpa" else "claude-haiku-5-5"
    if args.device and args.device.isdigit():
        args.device = int(args.device)
    if args.file:
        args.chat = False
    return args


def main():
    args = parse_args()
    if args.mirror:
        start_mirror(args.mirror, args.mirror_when)

    eng = Engine(args)
    try:
        if args.file:
            eng.run_file(args.file, args.realtime)
        else:
            eng.run_mic()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
