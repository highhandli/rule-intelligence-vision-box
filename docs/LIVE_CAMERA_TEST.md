# Live Camera + Voice Field Test (2026-12-23, Pi 5 @ 192.168.0.4)

First deployment of the vision line against a **live UVC camera and live room**,
closing the loop: camera frames → Florence-2 → count propositions → r7 session
engine → voice questions answered with lineage. This is the line's graduation
from file replay to field operation.

## Hardware

- UVC webcam 1280x720 MJPG (`/dev/video0`), with built-in mic (card 2, unused)
- New standalone USB microphone (card 3, `USB PnP Sound Device`, `plughw:3,0`)
- Raspberry Pi 5, 4GB

## Microphone commissioning forensic

1. **Capture volume defaults to ZERO.** `amixer -c 3` showed
   `Mic Capture Volume = 0/16` — recordings contained only amplified silence.
   Fix: `amixer -c 3 cset numid=3 12`. This is a commissioning trap worth
   documenting in any deployment guide: the device works, the meter shows
   signal, but the recorded stream is near-empty.
2. **Hardware AGC off.** The card exposes an `Auto Gain Control` switch
   (default on). Disabled in the startup script; noise floor stayed ~100
   regardless, so AGC was not the floor driver — but leaving it on risks
   noise-pumping during silent periods, so off it stays.
3. Noise floor with gain 12: ~100 RMS (vs ~10 on the previous mic) —
   cheap mic, higher self-noise. VAD threshold auto-calibrates to ~250.

## Camera daemon architecture (`voice/camera_daemon.py`)

- Daemon thread inside `pipeline_vad` sharing one `SceneBridge` and r7 engine
  instance with the voice query path; all bridge access serialized with a lock.
- Cycle: capture → Florence-2 OD → normalize/counts → `bridge.ingest_counts`
  → sleep `PIPE_CAMERA_INTERVAL` (90s default).
- Florence loads lazily in the camera thread: **voice is live from second one**,
  vision joins ~5s later — the correct degradation order.
- **Frozen-frame resurrection**: unplugging/replugging the camera leaves the
  v4l2 handle returning the *last buffered frame forever with `ok=True`* —
  detected as byte-identical frames across cycles (two frames md5-identical in
  the field). Cure: fingerprint each frame, reopen the device on exact repeat.
  This failure mode is invisible without hash comparison; visual inspection of
  a static scene cannot distinguish it from reality.

## Detection quality findings

| factor | effect |
|---|---|
| capture resolution 640x480 → 1280x720 | detections per frame 1 → 3 (ceiling fan, door, furniture); small objects need pixels even though Florence resizes internally |
| platform torch difference | same frame, same detector: Pi (torch 2.16.0) ndet=1 vs PC (torch 2.5.1) ndet=3 (`door`, `door handle`, `mechanical fan`) — Pi-side torch produces **sparser** detections, matching the zebra-era observation (frame1 57 vs 46). Cross-platform audit replay must pin versions |
| camera placement | first positioning (floor-level, foreground occluded) yielded `furniture,table` honestly — the detector was right, the scene was boring. Elevated unoccluded placement at brightness ~113 yields real entities |

## Voice stability: the steadiness filter

One-hour unattended observation (empty room): **66 false VAD triggers in 40
minutes**, all decoded correctly to empty (no hallucination — zero-emission
discipline holds), but burning 0.4-2.2s ASR CPU each. Forensic via AGC gain
inversion:

- noise events peak RMS ~420-620, speech ~650-830 — **levels overlap;
  volume cannot separate them**
- but shape can: sustained room noise `peak/mean ≈ 1.26`, speech bursts
  `peak/mean ≈ 2.7-4`

Fix: skip decode when `peak/mean < 1.6 and dur > 1.0s` — every skip logged
for audit. Field result: the 6-second sustained noise monsters
(ratio 1.33/1.56) caught exactly; user speech unaffected. The three 6.0s-exact
segments were the smoking gun: 6.0s is the segment cap, meaning noise never
dipped below threshold — a sustained source, not transients.

## Resource measurement (live camera + vision + voice, 1 hour)

| metric | value |
|---|---|
| pipeline RSS after warmup | **1.95GB**, flat for the full hour — zero drift |
| system memory | 2.0-2.1GB / 4GB |
| load average | 0.2-0.9 |
| inference cadence | 14-17s per frame every 90s (~18% vision duty) |
| ASR latency under vision contention | 0.45-2.4s per segment (vs 0.39s uncontended) |

Contrast with file-replay era: the live pipeline is the same memory class —
the camera itself costs nothing measurable; the cost is Florence inference,
which the 90s cadence amortizes.

## Live validation transcript

```
voice: "房间里有什么"  (2.8s segment, clean split)
  → "画面中有：ceilingfan1个、门扇1个（第1帧观察）"

frame24 (user re-entering the room after the unattended hour):
  furniture, human face, mechanical fan, person
  → memory flips from empty-room to 人物=1 — presence detection live
```

## Known deficits (honest list)

- ASR near-homophone errors: "风扇有几个" decoded as "风扇摇几个"
  (yǒu→yáo), breaking count-query pattern match — engine honestly refused.
  No architectural cure; hotword reinforcement can only mitigate.
- Sparse detection on Pi (platform gap above): 3 entities per frame is the
  current ceiling in this room's lighting.
- Fallback English tokens (`ceilingfan`, `furniture`, `humanface`) surface in
  answers — LABEL_ZH vocabulary debt, ugly but honest.
- `engine_passthrough` on malformed count queries returns the engine's raw
  refusal text verbatim — needs a friendlier rendering layer eventually.

## Deployment incantation

```bash
# ~/start_live.sh
amixer -c 3 cset numid=3 12            # capture volume (defaults to ZERO!)
amixer -c 3 sset 'Auto Gain Control' off
export PIPE_MIC=plughw:3,0 PIPE_CAMERA=1
export PIPE_CAMERA_INTERVAL=90 PIPE_CAMERA_WIDTH=1280 PIPE_CAMERA_HEIGHT=720
nohup venv/bin/python voice/pipeline_vad.py >/tmp/pipe_stdout.log 2>&1 &
```
