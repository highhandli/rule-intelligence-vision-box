# Video Line Field Archive (2026-12-21 rerun, Pi 5 @ 4×A76, 4GB)

Full-chain measurement: video → frame extraction → per-frame OD → change
throttling → propositions into engine → lineage Q&A. Measurement harness
`demo/video_line_measured.py`; raw output is machine-greppable RESULT lines.
The voice pipeline was resident on the same machine during measurement
(325MB) — these numbers are the real deployment shape, not a lab bench.
Chinese canonical: `VIDEO_LINE_TEST.md`.

## 1. Input and chain parameters

- Video: `zebra_crowd.mp4`, 268 seconds, 25fps, 1280x720 (street crowd timelapse)
- Extraction: 30-second intervals, 960px wide, **9 frames** total, extraction took 11.3s
- Model: Florence-2-base, OD task, CPU; load 4.4s

## 2. Per-frame cost (core measurement)

| frame | OD time | detections | emitted propositions | scene notes |
|---|---|---|---|---|
| 1 | 61.0s | 57 | 12 | intersection panorama: person15/shoes13/face6/wheels4/trafficlights4… |
| 2 | 29.0s | 24 | 13 | scene cut, full redeclaration |
| 3 | 30.2s | 25 | 6 | bus enters frame |
| 4 | 45.0s | 44 | 6 | crowd peak: person20/shoes20 |
| 5 | 34.5s | 32 | 4 | |
| 6 | 46.4s | 45 | 5 | shoes22 |
| 7 | 32.7s | 30 | 4 | |
| 8 | 56.5s | 58 | 3 | person22/face16 |
| 9 | 29.4s | 26 | 3 | person17/face9 |

**OD time strongly correlates with detection count**: 24 detections 29s ↔ 58
detections 56-61s, roughly 15s base + 0.7-0.8s/detection. Total 381s to process
268s of video — **processing rate 0.7x realtime**, reconfirming the
minute-cadence extraction route, not realtime monitoring.

## 3. Engine semantic layer verification (the most important part)

**ChangeGate throttling working honestly**: first frame 12 propositions (full
declaration of a new scene), second frame 13 (scene cut), then decaying to 3-6 —
the world stabilizes and emission sparse out. The engine is not a framerate
consumer but a change consumer; the measured curve is the evidence.

**Vanishing redeclaration discipline on duty throughout**: glasses/land-vehicle/
streetlight/traffic-light/trousers/wheels/truck/handbag/motorcycle/umbrella
appeared in early frames then vanished; final recall all **0 with lineage turns**
("glasses为0个（绑定第17轮输入）") — silence is not zero; vanishing was
explicitly redeclared.

**Lineage recall**: final-frame state fully queryable — "person为22个
(bound to turn-52 input)", "humanface为9个 (turn-54)".

**Entity fragmentation honestly on the books**: `human face` is not mapped into
the person aggregate (man/woman already collapse to 人物/person, but human face
exists as an independent class) — the same body double-counted by "face" and
"person". Unmapped labels like fancydress/trousers/glasses survive in raw-token
concatenated form. Aggregating into person would double-count (face+body same
person); the correct fix is spatial dedupe in the normalize layer (box-overlap
merging) — a known v1 backlog item.

## 4. Resource occupation

| metric | value | notes |
|---|---|---|
| process RSS peak | **1802MB** | torch+Florence-2+engine fully loaded |
| process RSS final | 1643MB | does not fall back after inference — torch memory-pool retention, occupation not leakage |
| system memory peak | **2274MB / 4048MB** | including resident voice pipeline 325MB |
| system final | 2161MB | ~1.9GB headroom |
| total duration | 381.4s | 9 frames, extraction+load+inference+Q&A |
| OD per-frame mean/min/max | 40.5s / 29.0s / 61.0s | |

Versus yesterday's concurrency measurement (static images): vision process peak
1.5-1.6GB — the video line peaks higher at 1.8GB due to high-detection frames
(57-58) post-processing and larger memory occupation. **Verdict for video line
on 4GB: feasible, but memory water level 56% — do the math before adding any
third resident service.**

## 5. Cross-platform comparison and an unplanned patch reproduction (2026-12-21 supplementary)

Same video, same parameters, one pass each on Pi 5 and Windows PC
(torch 2.5.1+cpu) — plus an unplanned live reproduction of an engine patch.
This section is the day's most valuable data.

### 5.1 Performance comparison

| metric | Pi 5 (4×A76) | Windows PC | ratio |
|---|---|---|---|
| extraction (268s→9 frames) | 11.1s | 15.0s | ≈ |
| model load | 4.4s | 19.4s | Pi 4x faster (memory-mapping difference) |
| OD per-frame mean | 40.7s | **26.1s** | PC 1.6x faster |
| OD range | 29.1-60.4s | 20.9-33.3s | |
| total duration | 382.9s | **271.4s** | |
| relative to video length | 0.70x realtime | **≈1.0x realtime** (268s video processed in 271s) | |
| process RSS peak | 1773MB | 1490MB | |

**PC's measured answer: at 30-second extraction density it sits exactly on the
realtime line** — processing takes about as long as the video. Pi is 0.7x, PC
is 1.0x; both confirm the minute-cadence route judgment, but PC has reached
the realtime edge.

### 5.2 Same-machine determinism and cross-machine divergence

Two Pi reruns match frame-by-frame almost second-by-second (60.4/61.0,
29.1/29.0, 56.9/56.5), detection counts identical per frame — **same-machine
same-torch inference is deterministic**. But cross-platform detection counts
diverge: frame1 Pi 57 detections vs PC 46 (torch 2.16 vs 2.5.1, operator
implementation detail differences). Implication honestly on the books:
**perception-layer numbers cannot be cross-checked across platforms; audit
replay must run on the same platform and version.**

### 5.3 Unplanned live reproduction of PATCH-001

During the first Pi rerun, the Pi-side engine snapshot was from 12-18
(pre-PATCH-001); recall returned "shoes为22个 (bound to turn-45)" — but the
shoe count had clearly changed again at frames 7 and 8. Sequence analysis:
13→5→1→20→vanished→22→**13**→**20**→vanished — frame 7's 13 revisits frame 1's
13, frame 8's 20 revisits frame 4's 20; both revisits swallowed by restatement
dedupe (matching already-vanished historical facts, skipping ingestion), the
binding frozen at 22 forever. **This is the exact reproduction of the bug
exposed by the 12-19 zebra first run and fixed same-day by PATCH-001 — down
to the same entity.**

After syncing the fixed engine and rerunning, everything corrected:

```
人物为17个（绑定第55轮输入）   ← final-frame count, latest binding
鞋子为0个（绑定第56轮输入）    ← vanishing zero-declaration on the last turn
fancydress/trousers vanishing zero-declarations all correctly ledgered
```

Methodological implication: this was not a planned regression test — **a stale
deployment snapshot naturally re-enacted the original failure** — and together
with the 12-19 first run and the post-patch correct behavior it forms a
three-point comparison: failure scene → fix → fix verification, spanning three
days and two machines. Deployment discipline on the books: **version drift of
the engine copy silently changes semantic behavior; vision-box's COMPAT.md
synchronization discipline is not ceremony — it is a semantic-consistency
precondition.**

## 6. Reproduction

```sh
# On Pi (voice pipeline may stay resident; measurement already includes its baseline):
venv/bin/python demo/video_line_measured.py /home/admin/zebra_crowd.mp4 30
# output is RESULT lines; adjust the second parameter (seconds) to change extraction density
```
