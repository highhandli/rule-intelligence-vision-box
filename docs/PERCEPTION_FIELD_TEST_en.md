# PERCEPTION_FIELD_TEST.md — Perception Layer Real-Scene Field Record (2026-12-19)

Field measurement data from 3 real-world photos (phone-shot, 8160×6120 originals
compressed to 2048px for archiving) + 4 stock images. This document is the
empirical basis for the normalize layer and extraction-interval design.
Test tool: `demo/_caption_probe.py` (three caption tiers + OD).
Hardware: PC CPU (torch 2.5.1+cpu) and Raspberry Pi 5 (4GB).
Chinese canonical: `PERCEPTION_FIELD_TEST.md`.

## Image set and positioning

| image | scene | test purpose |
|---|---|---|
| 01-04 | stock material (living room/bedroom/cats/shepherds) | clean baseline, countable entities |
| 05_room.jpg | real kitchen balcony, dense clutter | small objects, contextual hallucination |
| 06_room_2.jpg | extremely messy room | overlapping labels, occlusion, heavy clutter |
| 07_outside.jpg | cityscape outside window | non-object-centric scene, dense repeated objects, cost ceiling |

## Performance measurements (PC CPU, seconds/frame)

| image | OD detections | OD time | CAPTION | DETAILED | MORE_DETAILED |
|---|---|---|---|---|---|
| 01 livingroom | 21 | — | 11.2 | 14.1 | 24.7 |
| 02 bedroom | 22 | — | 9.3 | 13.7 | 19.9 |
| 03 cats | 4 | — | 9.2 | 12.0 | 16.7 |
| 04 shepherds | 4 | — | 9.1 | 11.5 | — |
| 05 room | 9 | 11.1 | 10.2 | 11.9 | 17.2 |
| 06 room_2 | 19 | 15.3 | 8.4 | 13.3 | 17.1 |
| 07 outside | **62** | **30.1** | 8.7 | 10.5 | 16.5 |

Note: PC data for 05-07 measured on the **8MP originals**; the archived 2048px
compressed versions yield different detection results (see "compression
sensitivity" below).

## Performance measurements (Pi 5, 4GB, offline mode, seconds/frame)

Measured on Pi 5 with `demo/pi_scene_probe.py` (2026-12-19, model load only
1.3s, memory stable throughout, rc=0):

| image | OD detections | OD time | DETAILED caption | frame total |
|---|---|---|---|---|
| 01 livingroom | 21 | 29.9 | 21.6 | ~52 |
| 02 bedroom | 22 | 28.4 | 22.2 | ~51 |
| 03 cats | 4 | 11.7 | 15.8 | ~28 |
| 04 shepherds | 4 | 11.7 | 16.3 | ~28 |
| 05 room | 9 | 17.7 | 23.0 | ~41 |
| 06 room_2 | 6* | 14.6 | 27.1 | ~42 |
| 07 outside | **61** | **58.6** | 17.0 | **~76** |

\* Pi ran the 2048px compressed version, fewer detections than PC originals
(19→6), see below.

### Key cost law (confirmed by Pi measurement)

**OD time is proportional to detection count, not a fixed cost.** Pi-measured
cost model approximately `OD ≈ 8s base + 0.9s/detection`: 4 detections ~12s,
21-22 detections ~29s, 61 detections ~59s. Caption fluctuates 16-27s with output
text length. Input resolution does not affect inference time (model input size
fixed); large files add only millisecond-level JPEG decoding overhead.
Implications:

- extraction-interval calibration must use the **worst case** (dense scenes),
  not single-image averages;
- full pipeline (OD+caption) worst single frame ~76s; with ×1.5-2 safety factor
  → **extraction interval 2-2.5 minutes**; if captions are downsampled (once
  every 3-5 frames), can compress to 60-90s;
- conclusion: this architecture fits minute-cadence extraction (timelapse
  material), not realtime monitoring.

### Cross-platform determinism and compression sensitivity (new findings 2026-12-19)

**Cross-platform determinism holds**: for 01-04, the same input file on x86 PC
and aarch64 Pi 5 yields character-identical caption text and completely
identical OD counts and labels. The inference pipeline is cross-platform
deterministic; evidence can be recomputed across machines.

**Compression changes detection results**: 05-07 measured on PC were 8MP
originals; on Pi the 2048px JPEG q82 compressed versions — significant
differences:

- 06: 19 → 6 detections; the most visible standing fan, second laptop, trash
  bin, phone all lost;
- 05: `gas stove` hallucination disappears (positive effect), but vague
  `home appliance` / `kitchen appliance` labels appear;
- 07: all 5 air-conditioner detections lost.

Although model input is fixed at 768×768, the pre-scaling chain (8MP→2048→768
vs 8MP→768) and JPEG artifacts do change results. Engineering implications:

- archived compressed images suit documentation, but **production-pipeline
  frame-compression parameters must be measured independently** — do not reuse
  documentation-material compression standards;
- any "recognition result" report should record the input image's exact hash,
  otherwise it is not recomputable.

## Recognition quality

### The accurate part (exceeding expectations)

- 06 extremely messy scene: laptop×2 exact hits, fan/folding-chair/trash-bin/
  phone/water-bottle categories correct;
- 07 non-object-centric scene: window/air-conditioner/building/skyscraper
  category system self-activates; skyscraper×2 exactly matches the two distant
  high-rises;
- caption scene sketches hold on all 7 images; `<DETAILED_CAPTION>` is the
  cost-performance sweet spot (~12-14s/frame, entity inventory + layout);
  `<CAPTION>` too thin; `<MORE_DETAILED_CAPTION>` costs 40% more time for more
  confident wrong details — not worth it.

### Three confirmed failure modes

**1. Contextual-association hallucination (OD)**
05 has no gas stove, yet OD reports `gas stove` — the range hood's presence
induced contextual completion. OD treats "should be there" as "seen there".

**2. Fluent-detail hallucination (caption)**
05: glass electric kettle called a coffee maker, door position reversed, one
washing machine called washer-and-dryer. 07: communication antenna tower called
a crane. The more specific the caption detail, the less it can be trusted.

**3. Overlapping-label double counting (OD, coordinates verified)**
In 06 the same pair of slippers is reported once each by `footwear` and
`sneakers`, box centers nearly identical ((5393,5976) vs (5390,5976), IoU≈1.0).
Florence-2's label system is not a mutually exclusive ontology — **raw counts
converted directly to propositions are systematically inflated**.

**4. Dense repeated objects severely undercounted (OD)**
07 reports window×52, actually far more visible; air conditioner×5 vs actual
8-10. Counts of dense small targets should be treated as **lower bounds**, not
truth.

### Cross-modal complementarity instances

- 05: OD misses washing-machine/kettle/shoes/detergent, caption catches them all;
- 04/07: OD undercounts dense goat herds/windows, caption gives correct holistic
  semantics ("a herd of goats");
- reverse: caption will never tell you there are exactly 7 vases — hard counts
  come only from OD.

## Design requirements for the normalize layer (measurement-driven)

1. **IoU dedupe + label ontology mapping**: same-box different-label
   (sneakers ⊂ footwear) must merge, otherwise count propositions inflate
   systematically. Requires maintaining a label inclusion table.
2. **Cross-modal cross-validation**: entities in caption but not OD (washing
   machine) marked "unverified" and downweighted; entities in OD but not caption
   that violate context (gas stove) likewise downweighted. Full confidence only
   when both sources agree.
3. **Count confidence grading**: propositions should carry confidence metadata,
   not bare numbers — low-density salient objects (laptop×2) trustworthy;
   dense repeated objects (window×52) only as lower bounds.
4. **Translation-table expansion backlog**: mechanical fan / air conditioner /
   trash bin/can / box / desk / laptop / cabinetry / countertop / tap /
   footwear / sneakers … the known constraint of single-character entities not
   binding still stands (worked around with multi-character translations).

## Engine behavior boundary (01-04 baseline verified)

- consumes only quantity propositions; entities vanishing across frames must be
  explicitly declared `=0` (ChangeGate fixed);
- silence is not zero;
- question answers carry lineage ("bound to turn-N input"); 01-04 full chain correct.
