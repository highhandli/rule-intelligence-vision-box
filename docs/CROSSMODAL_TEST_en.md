# Crossmodal Closed-Loop Field Archive (2026-12-21, Pi 5 @ 4×A76, 4GB)

First live verification of the end-to-end loop: voice question → visual memory
→ engine lineage answer. This archive is the raw measurement layer; for
architectural analysis see `voice/README.md`. Chinese canonical:
`CROSSMODAL_TEST.md`.

## 1. Crossmodal Q&A transcript

Visual input: `demo/images/06_room_2.jpg` (study room scene), Florence-2 OD
detected bottle/chair/desk/footwear/laptop/table; the normalize layer mapped
them to 瓶子/椅子/书桌/鞋子/笔记本电脑/桌子 (bottle/chair/desk/shoes/laptop/table)
×1 each — 6 count propositions into r7 session memory.

```
voice "房间里有什么" (what's in the room) (gain=3.0, segment 2.1s, ASR 0.49s)
  → scene-bridge enumeration fan-out answer:
    画面中有：书桌1个、桌子1个、椅子1个、瓶子1个、笔记本电脑1个、鞋子1个（第1帧观察）
    (in the frame: desk×1, table×1, chair×1, bottle×1, laptop×1, shoes×1 — frame-1 observation)

voice "椅子有几个" (how many chairs) (gain=5.8, segment 2.0s, ASR 0.49s)
  → single-entity passthrough, engine-native lineage answer:
    椅子为1个（绑定第3轮输入）(chair count 1, bound to turn-3 input)
```

Semantic point: enumeration is NOT an engine capability ("what's in the room"
is outside the quantitative rule domain — the engine honestly refuses, as
verified); the bridge layer fans out over the **closed perception vocabulary**
into per-entity count queries and synthesizes. Every number is the engine's own
recall carrying lineage turns; the enumeration behavior itself does not violate
the engine's enumeration taboo because vocabulary closure is an artifact of the
perception frontend.

## 2. Low-level deafness pathology and the AGC fix (controlled-variable experiment)

Symptom: short utterances (1.6-2.1s) decoded to empty; long ones occasionally
succeeded. Variable-isolation experiments (`/tmp/segN.raw` disk replay):

| configuration | seg1 (1.7s) | seg2 (1.6s) |
|---|---|---|
| raw level + 0.5s/1.5s padding | empty | empty |
| gain x3 | **text out** | empty |
| gain x6 | text out | **text out** |

Conclusion: **padding length is irrelevant; gain is the only effective
variable**. USB mic speech peak RMS ~500, zipformer's training distribution
expects several thousand — low-level input returns empty strings cleanly (no
error, no partial correctness — a clean "deafness"). Fix: segment-level AGC,
peak-frame RMS normalized to 2500, gain cap 8x (prevents pure-noise segments
from being amplified into hallucinations). Post-fix gains of 3.0/5.8 decoded
verbatim-perfect.

Incidental fixes: VAD threshold floor 300→80 (measured room noise floor only
10-12; the original floor was shredding weak syllables); hotword file path
correction (voice-hotwords.txt did not exist, actual hotwords.txt — hotwords
had been silently spinning empty; recognition rate without hotwords was already
adequate).

## 3. Concurrency performance (both lines running)

Method: pre-recorded reference speech-segment replay (eliminating the
uncontrolled variable of human repetition), vision inference looping in a
background thread, ASR decoding on the main thread; each also run solo as
baseline. `demo/concurrency_probe.py`.

| metric | solo | concurrent | degradation |
|---|---|---|---|
| ASR decode of 2s segment | 0.39s | 0.73s | 1.9x |
| Florence-2 OD single frame | 14.7s | 16.1s | 1.1x |

Reading: when vision saturates all four cores ASR latency nearly doubles, but
0.73s per 2s segment is still 2.7x realtime — imperceptible in interaction;
vision is nearly unaffected by ASR. **Minute-cadence vision + realtime voice
can co-reside on one machine; no cores need reserving for voice.**

## 3.5 Video content summarization Q&A (2026-12-21 evening closed loop)

First landing of the user's direction: frame-by-frame ingestion, final question
"what is this video about". The zebra video's 9-frame timeline replayed into
the engine via `scene_timeline.json` (56 propositions). Voice Q&A transcript:

```
"这个视频的内容是什么" (what is this video's content) →
  共9帧观察。最终画面有：humanface9个、人物17个；
  峰值：人物峰值22个（第8帧）…；
  曾出现而后消失：鞋子（峰值22个@第6帧）等13类，全部带峰值帧号
  (9 frames observed. Final frame: humanface×9, person×17;
   peaks: person peaked 22 at frame 8…;
   appeared-then-vanished: shoes (peak 22 @frame 6) and 12 more classes,
   all carrying peak frame numbers)

"房间里有什么" (what's in the room) →
  画面中有：humanface9个、人物17个（第9帧观察）——消亡实体零混入
  (final-frame entities only — zero mixing of vanished entities)
```

The two legal solutions of honest semantics unite here: **frame-as-conversation**
(memory inventory, lineage-carrying) and **frame-as-data** (structured
aggregation of final-state/peak/vanishment chronicles). This is not LLM-style
free narration — the offline version of "summarization" is a structured
inventory where every number can be replayed. Implementation points: bridge
ingest carries automatic vanishing zero-redeclaration (mirroring ChangeGate
discipline — silence is not zero); all summarization synthesis happens on the
closed vocabulary.

## 4. Resource occupation (Pi 5, 4GB, sampled live)

Sampling method: during vision inference, `ps` RSS/%CPU + `free` + loadavg
sampled every 1.5s; voice service resident on the same machine.

| object | RSS | CPU | notes |
|---|---|---|---|
| voice pipeline resident (pipeline_vad, incl. zipformer int8 + onnxruntime + dual engines) | **325MB** | idle 0.5% | rock-stable throughout vision inference; decode bursts of 0.4-0.7s escape sampling but are in the latency data |
| vision inference process (torch+Florence-2) | peak **1.5-1.6GB** | process average ~320% (≈3.2 cores) | RSS oscillates 1.4-1.6GB (torch memory management); 250-335MB during load |
| system total peak | 2187MB / 4048MB | loadavg 0.82 | **concurrency peak still leaves ~1.9GB headroom** |
| system after vision exit | ~700MB | — | no leak indication |

Conclusion: 4GB Pi 5 with voice pipeline resident + vision inference is
**memory-feasible but not generous** — adding camera realtime stream buffering
or other services, memory becomes the bottleneck before CPU.

## 5. Reproduction path

```sh
# On Pi:
venv/bin/python demo/vision_ingest.py demo/images/06_room_2.jpg /tmp/scene_counts.json
bash ~/start_voice.sh          # PIPE_SCENE_COUNTS=/tmp/scene_counts.json already in script
# speak "房间里有什么" / "椅子有几个"
venv/bin/python demo/concurrency_probe.py   # concurrency measurement (needs a prior segment dump or live recording)
```
