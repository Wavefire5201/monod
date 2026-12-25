# How the look was made

Paths are relative to `overlay/linux/` unless noted. The voice and wake-word sections describe `voice/`.

This is the honest account of how mono-overlay's liquid-glass UI came together: what was researched, what was
decided by eye, every number that matters, and the loop that produced it. It's written so you can reproduce the
process, not just the result.

## The brief

The direction came in a handful of sentences:

- "a really cool transition into a speech bubble"
- "completely refine the design to make it liquid-glass like, apple level quality. the smoothness, the details, the
  animations. transitions etc. no slop. you can use references from online"
- "make sure the back and forth design is crisp and beautiful just like it so far"

"No slop" was the useful constraint. It ruled out the defaults a generated UI reaches for: monospace labels,
neon rings, gradient borders, glows for their own sake. Every element had to be something Apple's own
material would plausibly do.

## Research

Before the redesign, three sources were read for technique. Their code was re-implemented, not copied.

| Source | What it gave |
|---|---|
| [ybouane/liquidglass](https://www.npmjs.com/package/@ybouane/liquidglass) `src/shaders.ts` | Rounded-rect SDF, a circular-arc bevel height `h = sqrt(d(2R − d))`, normals by finite differences of the SDF, refraction offset from IOR 1.5, R/G/B sampled along the normal for chromatic aberration, Blinn-Phong lobes plus fresnel, a saturation boost |
| [Prismal](https://github.com/styropyr0/Prismal) `TECHNICAL.md` | The same pipeline from another angle, and one warning that mattered: keep the bevel under about 35% of the shape's half-size or small shapes break |
| Haze's liquid-glass notes | A catalogue of bezel profiles (circle, squircle, lip, concave). The circular arc won: it reads as a thick lens without looking inflated |
| Apple's Liquid Glass announcement (June 2025) | The behavioural spec: refracts and reflects what's behind it, specular highlights that react, tint taken from surrounding content, adapts to light and dark |

These weren't researched; they came from prior knowledge or were picked by eye, and they're labelled that way below:

- the Apple-Intelligence-like hue palette;
- the spring model (SwiftUI's response/damping parameterisation);
- SF Pro (already installed on the machine).

The Quickshell and Qt APIs weren't looked up online either. They were read from the machine:

- `quickshell-wayland-screencopy.qmltypes` for `ScreencopyView`;
- `qsb` in `/usr/lib/qt6/bin`;
- an existing Quickshell shell (noctalia) for layer-shell, input masks and `MultiEffect` usage;
- a throwaway 1×1 overlay that timed a one-shot screen capture at about 18 ms.

## Architecture of the look

### A live backdrop

Real refraction needs the pixels behind the glass, and a Wayland overlay can't read them. So on wake, the
overlay maps transparent and takes one wlr-screencopy frame (`ScreencopyView`, recreated per wake) before it
draws anything. A 250 ms timeout shows the glass without refraction if the capture never arrives. That first,
clean frame serves the wake ripple; once the ripple is done the capture goes live.

A live capture contains the overlay itself. Neither of the obvious fixes works:

- Hyprland's `no_screen_share` layer rule doesn't leave the layer out of a capture. It paints the layer's
  whole box black, so a full-screen overlay captures as a black screen.
- Sampling the capture inside a card samples the card, and the glass refracts itself.

What the glass does instead (tested in a nested Hyprland over a scrolling page):

- The rim samples only outside the shapes. A lens edge pulls in what's just beyond it, so the bezel samples
  outward. Each sample is checked against the current shapes, with a margin that grows with how fast the
  springs moved last frame because the capture lags a frame or two. A sample that lands on any card fades
  to nothing.
- The body is a translucent smoke over the compositor's own live blur, from the layer rule
  `hl.layer_rule({ match = { namespace = "mono-overlay" }, blur = true, ignore_alpha = 0.26 })`. Every glass
  pixel keeps at least 0.3 alpha so the blur covers the whole shape. The drop shadows stay below 0.26 so
  they aren't blurred. How dark the smoke gets depends on the brightness sampled beside the card, where the
  stack never is.

Without the rule the body shows the unblurred desktop through the smoke. It's still readable, just not frosted.

### In the compositor (`overlay/hyprland-glass/`)

The capture path compromises because a client can't see under itself. The compositor can, so the
`mono-glass` Hyprland plugin runs the original full shader (refraction through the whole card, frost from
a blurred copy) on the live screen. `overlay/hyprland-glass/glass.frag` is the pre-live `shaders/glass.frag` with the backdrop
lookups pointed at the plugin's copies.

- It hooks `IHyprRenderer::renderLayer`. When the layer is `mono-overlay-glass`, it adds a custom pass element
  just before the layer's own surface, so the glass lands over everything beneath and under the text.
- At draw time the framebuffer holds the finished scene below the overlay. The element blits the glass
  box (plus 16 px for the ripple) into its own texture and blurs it with dual Kawase: down to 1/8, back up
  to 1/2. Then it draws the shader over the box, scissored to the frame's damage. Hyprland draws its
  framebuffers top-down: `glScissor` takes logical y unchanged, so the copy needs no flip. Getting that
  wrong mirrors the copy about the screen's middle; the first test showed it as a navy drop over a cyan bar.
- Damage: each update from the overlay damages the old and new capture areas, so the area is fully redrawn
  before it's copied. If other damage covers only part of it, the element asks for a full-monitor redraw
  that frame rather than refract last frame's glass.
- The overlay sends one line per frame: `G` and 54 floats (box, four cards, their properties, drops,
  goo, refraction, glow phase, flash, ripple, shadow, opacity), or `OFF`. Nothing arriving for 1.5 s,
  or the socket closing, turns the glass off.
- Memory: the four textures cover only the glass area, grow in 64 px steps, and are freed 3 s after the
  glass goes away. A three-card stack holds about 6 MiB of VRAM. Measured in a nested 1920×1080 Hyprland
  during the demo, the overlay used 88 MiB of VRAM with the plugin against 152 MiB with the capture path,
  and Hyprland 173 against 201 MiB. Process RAM was the same either way (Pss 124 MB).

The layer namespace can't change while it's mapped, so the overlay picks the plugin or the capture path on
each wake, by whether the socket is connected.

### One shader (`shaders/glass.frag`)

Everything glass is a single fragment shader over a box that tightly bounds the shapes, compiled with
`qsb --glsl "300es,330" --hlsl 50 --msl 12`.

**Shape.**
- Up to four cards and two droplets.
- Cards are rounded rects with superellipse corners: exponent `n = 2 + 0.7·morph`. They're circles while they are
  the orb and become continuous Apple-style corners as they turn into a card.
- Everything is joined with a polynomial smooth-min, `min(a,b) − h²·k/4`. That join is the "goo": the neck between
  a card and the droplet, a reply budding out of your card, cards parting.
- Goo radius is 30 between drops and 24 between cards. Cards sit 16 px apart: at 14 px the union left a bright seam.

**Lens.**
- A circular-arc bezel: `t = clamp(−d/bz)`, height `h = sqrt(1 − (1−t)²)`, `bend = 1 − h`.
- The slope is capped at 4, and the normal is `normalize(n·slope·0.55, 1)`.
- Bezel width is `lerp(30, 15, morph)`, clamped to the shape's own half-thickness, so a 6 px droplet is a full dome
  instead of a clipped lens with a dark speck in the middle.
- Refraction: `disp = −n·bend·0.75·bz`.
- Chromatic aberration: `bend·0.75·3.2` px along the normal, twice that on the blurred sample.
- The rim's outward sample fades out with depth, `(1−t)^1.4`, so the edge is crisp and the body is the compositor's frost.
- Saturation ×1.35 (Rec.709 luma). Rim darkening `×(1 − 0.22·bend²)`.

**Legibility.** White text has to read over a white document and a black terminal alike, so the card body
smokes adaptively:

    smoke = glass · mix(0.34, 0.15, smoothstep(0.25, 0.9, luma)) + (0.035, 0.037, 0.048)

This is weighted toward the interior. It's excluded from the droplets, which would otherwise pick up the grey tint.

**Light.**
- Key light from the top left, `(−0.5, −0.8, 0.6)`, exponent 70 at 0.85.
- Fill light from the bottom right, `(0.55, 0.75, 0.8)`, exponent 40 at 0.3.
- Fresnel `(1 − N.z)^2.5 · 0.22`.
- A hairline rim that brightens where it faces the key light.
- A faint top sheen through the slab.

**Colour.**
- Five hues cycled around the rim with smoothstep, picked by eye to sit near Apple Intelligence's palette:
  `#bd82f2 #f5baeb #8c9eff #ff6678 #ffba70`.
- The same hues swirl inside the orb, so it stays visible on a white page, where a clear droplet looked like a
  flat disc.
- The glow pools inside the rim and bleeds onto the desktop as `0.32·exp(−d/22)`.
- It follows your voice while listening and pulses faster while thinking.

**Moments.**
- A ripple through the desktop on wake: a 34 px band expanding over 1.4 s.
- A light sweep across a card when its text lands.
- A brief specular flash.
- A shake when nothing was heard.
- A shadow of `0.15·exp(−(d/24)²) + 0.09·exp(−d/2.5)`: the first version (0.26 / 0.10) was too heavy.

### Motion

Every animated value is a damped spring in SwiftUI's terms: `response` is the period in seconds and `damping`
is the fraction of critical damping. In code, `k = (2π/response)²` and `c = 4π·damping/response`, integrated in
substeps of 1/480 s.

| Moment | response, damping |
|---|---|
| Orb pops in | 0.36, 0.52 (bouncy on purpose) |
| Card rises out of the orb | position 0.6/0.76, width 0.58/0.72, height 0.52/0.8, corner 0.5/0.85, morph 0.55/1 |
| Card follows its text afterwards | 0.42, 0.86 |
| Tail droplet settles | 0.62, 0.6 |
| Close: sink into the droplet | 0.44, 0.84, staggered 0.08 s per card |
| Evaporate | 0.3, 1 |
| No-speech shake | an impulse of 720 px/s on a 0.5/0.82 spring |

Words don't type on. Each fades and rises 7 px out of a blur over 0.5 s. Each card keeps a queue of new words
and releases them at about 20 a second, faster when it falls behind, so a burst from the model still reads as a
cadence. Only released words are laid out, which keeps the caret and the card's height in step with what you
can see. While a reply streams, the half-typed last word is held back, and the card opens to full width at once
so lines never re-wrap mid-sentence.

Type: SF Pro Display 24 Medium for the words, SF Pro Text 13 DemiBold for labels.

Hyprland: a layer rule `no_anim` for namespace `mono-overlay` stops the compositor's own fade from fighting all
of this.

## The loop that made it good

The quality came from iteration on rendered frames, not from getting it right the first time.

1. **One clock.** All motion is stepped by `Bubble.tick(dt)`. Live, a `FrameAnimation` drives it. In tests, a
   harness calls it exactly once per rendered frame. Stepping in a tight loop skips layout and leaves text sizes stale.
2. **Headless, frame-exact renders.** Use `QT_QPA_PLATFORM=offscreen QT_QUICK_BACKEND=rhi QSG_RHI_BACKEND=opengl`;
   the software renderer silently drops Shapes and `MultiEffect`. `tests/ui/shell.qml` puts the bubble over a fake
   desktop chosen to be hostile to glass: a white document, a dark terminal and saturated wallpaper blobs. It plays
   a scripted conversation and saves every frame.
3. **Look at it.** `ffmpeg` makes a 60 fps video. `magick montage` makes a contact sheet of the key moments, and
   cropped strips of the details. Critique those the way a designer would, fix, and render again.
4. **Check the real thing invisibly.** A 1×1 layer surface timed the capture. A second instance rendered the real
   bubble over a real screen capture without showing anything on screen.

What that loop caught, in order:

| Problem | Fix |
|---|---|
| Shapes and effects missing in headless renders | Use the RHI OpenGL backend |
| The whole overlay vanished after the first ripple | `target: parent` in a delegate animation hit the root; target the delegate |
| Orb invisible on white | Coloured swirl inside it, plus rim darkening |
| Dark speck in small droplets | Bezel clamped to the shape's thickness |
| White text unreadable over white | Adaptive smoke |
| Droplets tinted grey | Exclude them from the smoke |
| Shadow too heavy | Lighter, tighter shadow |
| A speck left after evaporating | Fade opacity in the last stage |
| Bubble drawn at the left edge on the first live run | The layer surface is 0×0 when the wake lands; place it on the first tick with a real size (`tests/place.sh`) |
| Bright seam between stacked cards | Wider gap, less goo between cards |
| Reply re-wrapping as it streamed | Full width while streaming |
| Empty "You" card and a caret racing ahead | A stagger delay that never reset; replaced with a per-card word queue (`tests/edge.sh`) |

## Latency

> Historical: these numbers were measured with the Hermes brain and the fast lane, both removed in M4 (mono-overlay now talks only to mono).

Time from the end of speech to the first word on screen, measured with `tests/latency.py` (a one-breath
"Hey Mono, …" small-talk clip (`lat_ask_mono`) played in real time; every engine event stamped from the last word):

| Stage | First pass | 2026-12-08 (second pass) |
|---|---|---|
| Waiting for silence | 1.2 s, or ~0.7 s when the transcript was a finished sentence | 0.3-0.5 s |
| Transcription (`hex`, warm) | ~0.05 s | same |
| Hermes, first words | 2.4-4 s with `glm-5.3-flash` (0.7-1.8 s when first measured) | 0.8-1.2 s with `gpt-5.6-luna`, low reasoning |
| Speech end → first words, Hermes | 3.4-3.9 s | 1.3-1.5 s |
| Speech end → answer, desktop action | ~2 s | ~1 s (one model call, the answer from a template) |
| Speech end → answer, desktop lookup | 2.1-2.5 s | ~1.7 s |
| Speech end → first spoken word (Phonon) | | 1.4 s (trivia), 2.0 s (RAM lookup) |

What the numbers showed:

- Hermes itself costs about 0.17 s (run created, event stream open). The model is the cost.
- The silence wait was mostly the VAD: Silero reports silence only after its `min_silence_duration`, and the
  early-end timer started after that. The listening VAD now reports after 0.1 s, the early end waits 0.2 s more,
  and the full end waits 1.3 s (about the old 1.2 s + 0.25 s).
- `gpt-5.6-luna` at its default effort reasons a variable amount: first words anywhere from 0.8 to 2.8 s for the
  same question. Hermes's run API takes `model_options.reasoning.effort`; at `low` it holds at 0.8-1.2 s.
  `none` and `minimal` were no faster. On the Go gateway with a 13k-token prompt: luna 0.6 s, glm 1.1-1.3 s,
  Haiku 1.6 s (0.5 s with a short prompt), deepseek 2.7 s, gemini 6 s.
- With the default effort luna also reached for tools on trivia (once it ran code to answer "tallest mountain",
  8.6 s). The voice instructions now say to answer from what it knows and use a tool only when it must.
- The fast lane stays on Haiku: luna picked the same tools (11/11) at about the same speed. What it saves is
  the second call: an action's answer is a template.
- Replaying earlier turns as chat messages without their tool calls made Haiku decide those answers had been
  made up: it apologised for them or returned nothing. The fast lane gives it the conversation as a transcript in
  the system prompt instead.
- The local CLIProxyAPI (ChatGPT/Codex and Copilot logins) works for both the fast lane and plain chat, and every
  model picked the right fast-lane tool, but it is slower: first token 0.85-1 s against Go's 0.5 s, a tool pick
  1.1-1.5 s against 0.65 s, at any reasoning effort (`minimal` is refused). Speech end to first spoken word for
  a RAM lookup: 2.7 s against 2.0 s. It is `--llm cpa`.
- The local Qwen4-35B-A3B on the Strata server (already running for other agents, so no extra VRAM) with
  thinking off: first token 0.13 s, a tool pick 0.47 s, 5/5 tools right, whole short answers in 0.3-0.6 s.
  Speech end to first spoken word for a RAM lookup: 1.0 s. It has one slot, so each call checks `/slots`
  (4 ms) and goes to Go while it is busy (measured: 1.8 s) or down. This is the default (`--llm local`).
- A dedicated local model would hold most of the 16 GB of VRAM all the time; sharing the Qwen4 server that runs
  anyway costs nothing.

## Voice

Picked 2026-12-09 from Artificial Analysis's open-weights TTS arena and measurements on this machine
(RX 7800 XT, ROCm 7.2; hex transcribed every sample to check the words):

| | Phonon 31M (replies) | Ming-3.0-tts-0.5b (`ming/render.py`) |
|---|---|---|
| Arena Elo | 1103 (Kokoro 82M: 1058) | 1175, behind only Fish Drama 3 and Breeze 2 |
| Runs on | CPU, Rust (`ptts`), 2 threads | GPU, PyTorch ROCm |
| First audio | ~25 ms after a sentence is handed over | whole fragment at once |
| Speed | 11-13x real time | 0.7-0.8x real time |
| Memory | ~150 MB RAM | ~3 GB VRAM |
| Licence | Apache-2.0 | MIT |

- The two models ranked above Ming don't fit: Fish Drama 3 is 20.8 GB even at int4 and needs NVIDIA kernels;
  Breeze TTS 2 is NVIDIA-only. The GPU streaming models (Qwen3-TTS, Maya 2, MOSS-Realtime) are CUDA-first,
  and the local LLM server holds ~8.7 GB of the 16 GB VRAM.
- The reply streams in as text; `speech.py` cuts it at sentence ends (the first segment at a comma after five
  words), so speech starts as soon as the first clause exists. Markdown leftovers are stripped and "Dec 12"
  becomes "December 12" (it read "deck"); Phonon reads numbers, decimals and units itself.
- Hermes's streamed text isn't append-only: `plain()` rewrites `**bold**` once the pair closes, and text before
  a tool call is replaced by the answer. The speaker tracks what it has consumed by letters and digits only, and
  treats a mismatch as a new reply, so neither repeats nor skips speech.
- No echo cancellation: while it talks the mic hears it. Follow-up listening waits until it is done, and during
  speech only the wake detector runs. "Hermes" said by the voice itself is ignored when most words of the
  transcript are words of the reply.
- A freshly loaded Phonon takes ~170 ms on its first sentence; the warm-up at wake synthesizes a throwaway word.

## Wake word

The first version woke on a sherpa-onnx open-vocabulary keyword spotter (the 3.3M-parameter GigaSpeech model) at
fixed thresholds. Measured on 600 synthetic clips (LibriTTS-R, 900 voices, 0.8-1.3x speed, -30 to -3 dB, 5-35 dB
SNR, half with reverb; `tests/wake_clips.py`), it caught 50.5%. Its misses didn't depend on level or noise; it
just never found "Hermes" for many voices. No threshold, boost, beam width or extra spelling got it past ~80%,
and by then 30% of confusable phrases ("Hey Herman", "her mess") fired. A 20M streaming recognizer with
"HERMES" as a hotword did no better (49%).

`hex transcribe` heard "Hermes" in 92% of the same clips in ~70 ms. So `wake.py` uses the spotter, run loose
(threshold 0.01, beam 16, a few spellings), only to propose candidates, and adds candidates of its own:
checkpoints at 0.6, 1.1, 1.7, 2.4 and 3.2 s into every stretch of speech, plus one look at any short stretch
when it ends. hex then transcribes the stretch so far. It wakes when a sentence starts with the wake phrase:
"Hermes" as the first or second word (a quick "Yo Hermes" comes out "You Hermes"), or "hey/okay/hi/yo" plus a
near-miss ("hurries", "Hermies"). "I left Hermes running" doesn't wake.

| | spotter alone | two stages |
|---|---|---|
| recall, 600 clips | 50.5% | 95.3% |
| confusables woke (300) | 21 | 1-2 |
| false wakes, 0.6 h of the user's dictations | 0 | 0 |
| false wakes, 1.5 h of LibriSpeech | | 0 |

Most remaining misses are clips the synthetic voice garbled ("You'll hear me's"). The checks cost ~2.5% of a
core, plus a hex call every few seconds while someone is talking (hex transcribe saves nothing to its
history). The spotter and VAD are shared with the rest of the engine, so the process stays at ~91 MB. When hex
is busy or down, the spotter's strict phrases decide alone, as before.

Because the wake is decided on the transcript, the wake phrase and the request can be one breath: the audio from
the start of that stretch becomes the turn, and the transcript is cut after the wake phrase.

### "Hey Mono" (the default since 2026-12-10)

"Hermes" collided with the agent's name and was hard to say quickly. The default is now "Hey Mono": the same two
stages with another phrase (`wake.PHRASES`). A lead word (hey/ok/okay/hi/yo/hello) is required, so a bare "mono"
never wakes, and "monospace", "mono-tasking" and "mono audio" don't. `--wake hermes` keeps the old phrase.

| | ungated | `--speaker me` |
|---|---|---|
| recall, the user's clips (20) | 19/20 = 95.0% (the miss is near-silent: hex hears no speech) | 19/20 (0 rejected) |
| confusables woke (300) | 4 (1.3%): hex hears "Hey Mona/Moto/Bono" as "Hey, Mono." | 0 (the gate rejected those 4) |
| false wakes, 0.63 h of the user's dictations | 0 | 0 |
| false wakes, 1.54 h of LibriSpeech | 0 | 0 |
| recall, 600 synthetic clips (reference only) | 72.7% | 0.5% (other voices, as intended) |

Read these numbers with their limits. Ungated, 4/300 confusables (1.3%) woke: above the 1% bar set for this phrase
and above Hermes's 2/300 baseline. The gated 0/300 only shows that the gate rejects synthetic voices; it says nothing
about the user's own near-misses ("Hey Mona" in their voice), because the user's hard set is empty (`uhard`: they chose
not to record more). The gated 19/20 on the user's clips is in-sample (those clips are in the voiceprint); the
held-out evidence is `speaker_eval`'s 0% rejects of the user's wake clips with a voiceprint of dictations only.

The synthetic recall is below Hermes's 95.3% because hex mishears the TTS "Mono" as Mona/Mana/Milo ("Yo Mono"
worst). It is a reported aim, not a bar: the user's own voice is what counts.

### Speaker check

Wakes, barge-ins and follow-ups are checked against a voiceprint of the user (`--speaker me`, the default;
`tests/enroll.py`, stored in `~/.local/state/mono/voiceprint.npz`, mode 0600). Wake and barge-in
audio runs from the start of the speech stretch (up to 8 s), which during a reply is mostly mono's own voice, so
`SpeakerCheck.check` keeps only the voiced frames (20 ms frames under peak - 40 dB are dropped: silence or a noise
floor around the phrase dilutes the embedding, and a follow-up's audio carries pre-roll and trailing quiet), scores the
first 3.5 s and, if there is more, the last 1.5 s, and passes when either does; follow-ups are judged on their first
3.5 s. Under 0.4 s voiced can't be told, and a window that can't be scored is skipped (fail-open only if none can be).
Each window is embedded once (~10 ms per second of audio), at most 5 s (~50 ms) in total. `tests/speaker_eval.py` enrols on 61 dictations and tests
on the user's other dictations and 20 wake clips against 300 synthetic voices, 262 LibriSpeech clips, 32 clips of
the reply voice and 6 more:

| model | threshold | user rejected (dictations / wake clips) | others accepted | median per check |
|---|---|---|---|---|
| CAM++ | 0.41 | 0.0% / 5.0% | 0.2% | 16.0 ms |
| WeSpeaker (chosen) | 0.44 | 0.0% / 0.0% | 0.5% | 16.0 ms |
| TitaNet | 0.35 | 0.0% / 0.0% | 0.3% | 13.4 ms |

Targets: rejects the user at most 2%, accepts others at most 1%, at most 30 ms. All three keep others under 1%
and the dictation rejects at 0%; CAM++ rejects 1 of the 20 wake clips, the others none (scores are of the voiced audio only). None of the 32 reply-voice clips
(6 of them mono's own voice) passes, so a spoken "hey mono" can't barge in on itself. A rejected
wake stays idle (a `rejected` event), a rejected barge-in is ignored, and a rejected follow-up doesn't extend the
window (its live card is retired by an empty, cancelled `final`). Audio too short to judge counts as the user. With
no voiceprint, or an unusable one (another model, wrong size, not unit length), the engine emits one `error` event,
which the overlay only logs, and runs as `--speaker any`.

**Known limit: overlapped speech.** `speaker_eval` mixes the reply voice in under the user's wake clip (same span; gain
from voiced RMS) at -20, -12, -6 and 0 dB relative to the user. WeSpeaker at 0.44 rejects the user's clip in 30-40% of
the 20 cases at -20 dB, 75-85% at -12 dB, 95-100% at -6 and 0 dB (CAM++ and TitaNet are worse). So with the gate on, a
spoken barge-in over a reply at -12 dB or louder relative to the user is mostly rejected, and only a quiet reply
(-20 dB) mostly passes (typing, the cancel command or waiting still work). The threshold was not tuned; fixing it needs
echo cancellation or ducking the reply while the mic listens. Silence padding is not the cause: a follow-up's pre-roll
and trailing quiet rejected 55% of clips untrimmed and 0% scored voiced-only.

## The TV version

The Android TV runs the same conversation in a WebView. Its GPU animates blur and filters at a few frames a
second, so nothing there refracts. Instead it uses:

- dark smoked cards with a hairline highlight;
- glows as static box-shadows whose opacity pulses;
- every motion done with opacity and transform only;
- FLIP transforms to move cards when the stack changes.

It was tested in headless Chromium at the TV's 1280×720, and then on the TV itself over adb.

## Related work

Similar projects, as of December 2026:

- [hey-jarvis](https://github.com/Atzingen/hey-jarvis): wake word, follow-up listening, Hyprland.
- [juno-assistant](https://github.com/sarthax10/juno-assistant): sherpa-onnx keyword spotting with a Quickshell orb.
- [MacShell](https://github.com/0-ss/MacShell): Quickshell with a liquid-glass refraction shader, for a bar and dock.
- [end-4/dots-hyprland](https://github.com/end-4/dots-hyprland): a Quickshell AI chat sidebar.
- [kube.io's write-up](https://kube.io/blog/liquid-glass-css-svg/): a clear explanation of the refraction technique.

What mono-overlay adds is the combination: screen-refracting gooey glass cards that a streamed reply fills in,
inside a voice overlay.
