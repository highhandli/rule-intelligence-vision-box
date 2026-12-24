# Vision Line Roadmap: Meter Reading, Scene OCR, Object Finding

Status: meter pipeline v2 live-verified on Pi 5 (2026-12-24) as an
installation-calibrated prototype. Voice line (2026-12-21) PORTED and
live-verified end-to-end on Pi 5 -- see section 4.

## 1. Meter reading -- LIVE v2, installation-calibrated

`perception/meter_reading.py` reads utility-meter digit counters. The original
v1 used a fixed strip crop plus whole-line OCR; the live deployment exposed
why that was insufficient: the camera can move, and the counter is not a row
of independent static glyphs but a set of continuously rolling gear wheels.

Field evidence that shaped the design:

- Whole-image OCR fails at EVERY rotation, always confidently wrong
  (dial tick numbers, serial fragments -- never the counter). The model
  offers no uncertainty signal: silent wrong answers, the exact fabricated
  -fact hazard the engine's zero-emission discipline exists to block.
- v1 initially reported **24.9 m3** -- CORRECTED 2026-12-23 to **249 m3**
  integer by user ground truth: digit-wheel separators were misparsed as a
  decimal point. Structural gates block unreadable strips but cannot block
  wrong-but-parseable values.
- Live v1 sometimes produced a consistently wrong `00229` because the
  half-transition `4/5` wheel looks like a single `2` to line OCR. User
  ground truth: significant wheels are `2`, `4/5` halfway, `9/0` halfway;
  the reading is approximately **249.5 m3**.
- Low-resolution whole-strip OCR cannot recover missing stroke detail. The
  correct representation is per-wheel digit plus vertical rolling phase.

Current v2 architecture:

```
voice query ("水表读数多少")
  -> fresh capture NOW (5 frames, median denoise; no stale memory)
  -> ORB reference matching + RANSAC homography
       meter face may move with the camera; no stale fixed crop fallback
  -> perspective-rectified counter strip
  -> GearWheelReader / wheelnet
       five independent wheel crops
       digit head + rolling-phase head
       confidence/margin gates
  -> EMIT reading  |  REFUSE with wheel/localization diagnostics
  -> piper TTS speaks the honest result
```

Live verification (2026-12-24, Pi 5 @ 192.168.0.4):

- ORB localization succeeded after camera-position changes (example:
  43/54 inliers, mean reprojection error 1.308 px).
- Two consecutive voice loops answered **249.5 m3** and spoke
  `水表读数约为二百四十九点五立方米，实时观察。`
- Subsequent darker frames were refused either because wheel confidence was
  insufficient or because homography inliers were too low. That is correct
  zero-fabrication behavior.
- `models/wheel_net_meter.pt` is an installation-calibrated artifact
  (sha256 `c527a9e455cc94266dd69de389f6a222161687894575a07928ee644ac6c2fc22`),
  trained almost entirely on this meter/current reading. It is NOT a general
  meter-reading model.
- The fractional part is currently inferred from the main wheel phase. The
  lower fractional pointer dials have not yet been independently read; doing
  so is the next correctness upgrade.

Key contracts:

- **Confidence is a pipeline artifact, not a model output.** Gates are
  structural; there is no probabilistic self-report anywhere.
- **Refusal is a first-class result.** A wrong reading committed to
  session memory is a fabricated fact; refusing is the correct behavior
  under uncertainty. `MeterReading.refused` + `refusal_reason` +
  per-wheel/localization diagnostics.
- **Freshness is part of the query semantics.** A meter query means
  "look again now", not "recall what the camera saw minutes ago".
- **Per-installation calibration is explicit scope.** Automatic meter
  detection/generalization across meter types remains future work.

When readings are committed to engine session memory, consumption
queries ("how much more than last month?") are plain change queries over
the engine's lineage semantics -- no vision-specific logic required.

## 2. Scene text OCR -- shared regional layer

The validated meter pipeline IS the prototype of the general regional
pipeline. Shared infrastructure to extract when the second use case
lands:

```
region acquisition (detection / hint / calibration)
  -> orientation handling -> upscale -> OCR
  -> structural gates -> emit | refuse
```

Scene text differs from meter counters in what the output MEANS: text
content is evidence/propositions (signs, labels, packaging), not numeric
facts. It should enter the engine as referenced evidence, not as
quantity commitments. Do not reuse the meter parse gates; do reuse
crop/rotate/upscale/refuse.

## 3. Object finding -- highest engine content, schema decided NOW

Object finding is where the engine stops being a discipline layer and
becomes the capability itself:

```
"the keys are on the table"     (perception proposition, turn 5)
"the keys are in the living room" (location update, turn 12, supersedes)
"where are my keys?"  -> living room, bound to turn 12 -- not turn 5
```

Latest-wins, ellipsis binding, lineage loyalty -- all already built and
season-tested in the engine. No generic VLM demo can answer this.

Schema requirement that MUST be baked into perception propositions from
the start: **entity + measure + location**, never bare values. Location
is a first-class measure-like attribute so that updates supersede
correctly through the existing lineage machinery.

Pipeline sketch: open-vocabulary detection -> location description
propositions -> session memory -> temporal/ellipsis queries.

### Presence verification is a different semantics than object finding

"Is there a cup on the desk?" is NOT the same question type as "where
are my keys?":

- object finding is a temporal lineage query -- latest location binding
- presence verification is a current-state question whose honest answer
  depends on observation freshness: a cup seen two hours ago is not
  evidence the cup is there now. Absence of updates is not evidence of
  persistence -- the world moves on its own

Honest presence answers must therefore carry the evidence turn, not just
yes/no: "yes -- seen at turn 12" is a truthful answer; bare "yes" is a
fabrication risk. Where freshness matters, the correct resolution is a
fresh perception pass (look now) rather than memory recall; whether the
answer came from memory or fresh perception must be explicit in the
response. This distinction is the voice-box era's first new semantic
requirement on the engine side, and it inherits the season's
fabrication discipline directly.

## 4. Voice integration -- PORTED AND LIVE-VERIFIED (2026-12-21)

The voice line landed in `voice/` (see voice/README.md for the full
architecture autopsy and verification record). End-to-end chain proven
on Pi 5: speech -> VAD-owned segmentation -> ctypes zipformer ASR ->
T113 home_voice_rules engine -> device action + truthful state query
("is the living room light on?" answered from remembered state).

Key architectural outcome: utterance segmentation is owned by OUR VAD
(T113-proven constants), never by sherpa endpoint detection -- which
never fired on the real noise floor and merged consecutive commands into
one endless stream. Wake-word accuracy is handled at the text layer by
the engine's 19-entry misrecognition alias table, so acoustic-layer
drift of the wake phrase is not a blocker.

Open items before the voice line meets the vision line:

- device actions are simulated hooks (no GPIO yet)
- no TTS / echo cancellation
- the wake gate ("no wake word, no execution") is a product decision
- once perception propositions enter session memory, "is there a cup on
  the desk?" becomes live -- the freshness semantics of section 3 stops
  being a schema requirement and becomes the r36 entry point

## Cross-cutting: confidence gating doctrine

Florence-2 has no intrinsic uncertainty output. Any perception feature
that wires model output into engine facts MUST implement pipeline-level
gates and zero-emission refusal. This is not negotiable per-feature; it
is the vision line's constitution, inherited from the engine's
fabrication discipline and confirmed by the meter field test.
