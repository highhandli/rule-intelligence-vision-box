# voice/ — vision-box voice line (ported from voice-box)

Status: **end-to-end live-verified on Pi 5** (2026-12-21). Full chain closed:
speech → recognition → engine → rule execution → state query, in final form
after two rounds of architectural correction. Chinese canonical: `README.md`
(same directory).

## Final architecture (pipeline_vad.py)

```
arecord (plughw USB mic)
  → VadSegmenter          own energy VAD, T113 field constants: 3 frames open /
                          7 frames (0.7s) close; noise floor auto-calibrated at
                          startup, threshold = floor*2.5 ∈ [300,1500]
  → SherpaStreaming       ctypes driving libsherpa-onnx-c-api.so directly,
                          resident recognizer; fresh stream per segment +
                          trailing silence padding + InputFinished flush
  → text → home_voice_rules engine (T113 field engine ported as-is)
  → device action / state query JSON
```

Model: **sherpa-onnx streaming zipformer bilingual zh-en** (int8 encoder,
mobile assets as shipped). enable_endpoint=0 — endpoint detection authority
fully reclaimed by our own VAD.

## Why not sherpa-onnx-alsa one-shot (autopsy of the first architecture)

The initial version used the official `sherpa-onnx-alsa` binary subprocess.
Three causes of death:

1. **Endpoint detection never closes in real acoustic environments** — two
   commands merged into one endlessly continuing partial-result stream, the
   second command lost forever. Root cause: segmentation authority outsourced
   to an internal VAD blind to the noise floor.
2. **No tail-frame flushing** — light syllables ("了吗") crushed and lost at the
   streaming tail; "is the living room light on" misrecognized into something
   else entirely.
3. **No endpoint newlines** — output is a `\x1b[2K\r\r0:` overwrite chain;
   line-based reading inevitably deadlocks.

The core judgment of the fix: **"when is an utterance finished" is a
system-level semantic decision and cannot be outsourced to a generic
component's default parameters**. With VAD holding segmentation authority and
the recognizer only transcribing within segments, all three diseases vanished:
two utterances cleanly separated (3.2s each), "了吗" fully decoded, state query
loop closed.

## ctypes ABI discipline (blood and tears)

- Copy struct layouts byte-for-byte from c-api.h, **never invent fields** —
  FeatureConfig actually has only 2 int32s (sample_rate/feature_dim); fields
  added by "reasonable imagination" segfault immediately.
- Symbol names drift with versions: v2.x is `SherpaOnnxOnlineStreamAcceptWaveform`
  (not SherpaOnnxAcceptWaveform); `GetOnlineStreamResult` returns a struct
  pointer — the easy path is `GetOnlineStreamResultAsJson` + corresponding
  destroy. Verify with `nm -D` on the library + the header; never write
  bindings from memory.

## Wake-word ownership: text-layer compatibility, not acoustic-layer trench warfare (voice-box heritage verified)

"小律" drifts persistently at the acoustic layer (homophone family), hotword
score 2.0~4.0 can only bend vowels, cannot suppress homophone selection.
**But this is not a blocker**: the engine's 19-entry misrecognition alias table
normalizes variants at the text layer, honestly marked `canonical: false`.
Field evidence: recognition produced "小绿小绿打开风扇" (wrong characters for
the wake word) and the engine still executed `home.living_room_fan.turn_on.v1`.
A dedicated KWS acoustic channel (sherpa-onnx-keyword-spotter already in place
on Pi) remains an optional enhancement, not a chain dependency.

## Field verification record (2026-12-21, Pi 5 @ 192.168.0.4)

```
"小律小律，打开客厅灯"      → segment 1 "打开客厅灯"   turn_on  living_room_light
"小律小律，客厅灯打开了吗"  → segment 2 "客厅灯打开了吗" query_power → power_on=True
                             answer: "客厅灯现在是开着的" (the light is on)
```

State memory read/write paths mutually verify: turn_on reported
already_in_state (previously turned on), query honestly returned power_on=True —
engine state is not decoration.

## Deployment (Pi 5)

```sh
# runtime: sherpa-onnx v2.0.4 aarch64 static binary (no cp313 wheel on pip)
# placed at ~/sherpa-onnx/{bin,lib}, model at ~/models/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20
bash ~/start_voice.sh    # clean zombie processes + start pipeline_vad (venv/bin/python)
```

Known pits (all stepped in): `shell=True` kills parent not child — zombie
sherpa-onnx-alsa holds the mic and everything after fails Device busy — must
pkill-clean before starting; service-liveness verification precedes behavior
verification (one SyntaxError caused three rounds of empty-output misdiagnosis).

## Crossmodal closed loop (2026-12-21 afternoon field run)

Voice question → visual memory → lineage answer loop closed; measurement data
in docs/CROSSMODAL_TEST.md: "what's in the room" → enumeration fan-out synthesis
(legal enumeration on closed vocabulary, all numbers engine lineage); "how many
chairs" → single-entity passthrough "chair count 1 (bound to turn-3 input)".
Routing: scene query patterns (有什么/多少/几个/哪里) precede the device
engine — otherwise "房间" (room) would be misrouted by the device engine to
bedroom_light.

## Low-level deafness and AGC (second architectural correction)

USB mic speech peak RMS ~500, zipformer training distribution expects several
thousand — low-level input **cleanly returns empty strings** (no error, no
partial correctness). Controlled-variable experiment proved gain is the only
effective variable (padding irrelevant). Fix: segment-level AGC peak normalized
to 2500, cap 8x; VAD threshold floor 300→80. Lesson on the books: **"recognition
returns empty" is itself a pathology requiring controlled-variable isolation —
do not default-attribute it to pronunciation or the model**.

## Open items

- when the wake word is entirely lost at the acoustic layer, bare commands also
  execute — whether gate semantics ("no wake word, no action") is needed awaits
  product decision
- device actions are currently simulated hooks
  (state_verification.hook_mode=simulated); connecting GPIO/relays makes lights
  real
- echo cancellation / TTS not integrated
- after observation propositions enter session memory, the freshness semantics
  of "is there a cup on the desk" — r36 candidate topic, see docs/ROADMAP.md
  section 3
