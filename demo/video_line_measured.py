# -*- coding: utf-8 -*-
"""Measured video-line demo (runs on Pi): video -> frame sampling -> per-frame OD
-> change-gated propositions -> r7 engine -> lineage recall.

Full resource instrumentation: per-frame timing, process RSS sampler thread,
system memory, CPU. RESULT lines are machine-greppable; human transcript goes
to stdout too (UTF-8).

Usage:
    venv/bin/python demo/video_line_measured.py /home/admin/zebra_crowd.mp4 [interval_sec]
"""
import os
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "engine"))

INTERVAL = float(sys.argv[2]) if len(sys.argv) > 2 else 30.0

# ---------- resource sampler ----------
samples = []
stop_flag = threading.Event()


try:
    import psutil as _psutil
except ImportError:
    _psutil = None


def read_rss_kb():
    if _psutil is not None:
        return _psutil.Process().memory_info().rss // 1024
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS"):
                    return int(line.split()[1])
    except Exception:
        pass
    return 0


def read_mem_used_mb():
    if _psutil is not None:
        return int((_psutil.virtual_memory().total - _psutil.virtual_memory().available) / 1048576)
    try:
        with open("/proc/meminfo") as f:
            info = {}
            for line in f:
                k = line.split(":")[0]
                info[k] = int(line.split()[1])
            return (info["MemTotal"] - info["MemAvailable"]) // 1024
    except Exception:
        return 0


def sampler():
    while not stop_flag.is_set():
        samples.append((time.time(), read_rss_kb(), read_mem_used_mb()))
        time.sleep(1.5)


def main():
    video = sys.argv[1] if len(sys.argv) > 1 else "/home/admin/zebra_crowd.mp4"
    th = threading.Thread(target=sampler, daemon=True)
    th.start()

    t0 = time.time()
    print("RESULT phase=start ts=%.1f" % t0, flush=True)

    # 1. frame extraction
    from perception.video_frames import extract_frames
    out_dir = os.environ.get("VIDFRAME_DIR", "/tmp/vidframes")
    te = time.time()
    nframes = extract_frames(video, out_dir, interval_sec=INTERVAL)
    print("RESULT extract frames=%d interval_s=%g cost_s=%.1f" % (nframes, INTERVAL, time.time() - te), flush=True)

    # 2. model load
    from perception.florence import Florence2Detector
    tl = time.time()
    det = Florence2Detector()
    print("RESULT model_load_s=%.1f" % (time.time() - tl), flush=True)

    # 3. per-frame loop
    from PIL import Image
    from normalize.render import ChangeGate, map_label
    from ruleintel.system import RuleIntelligenceSystem

    engine = RuleIntelligenceSystem()
    gate = ChangeGate()
    frames = sorted(Path(out_dir).glob("*.jpg"))
    per_frame = []
    entities_seen = set()
    for i, fp in enumerate(frames, 1):
        tf = time.time()
        image = Image.open(fp).convert("RGB")
        out = det.detect(image)
        dt = time.time() - tf
        zh = [map_label(lb) for lb in out["labels"]]
        props = gate.propositions_for_frame(zh)
        for p in props:
            engine.ask(p)
        counts = {}
        for lb in zh:
            counts[lb] = counts.get(lb, 0) + 1
        entities_seen.update(counts)
        per_frame.append((i, dt, len(out["labels"]), len(props)))
        print("RESULT frame%d od_s=%.1f ndet=%d nprops=%d entities=%s" % (
            i, dt, len(out["labels"]), len(props),
            ",".join("%s:%d" % kv for kv in sorted(counts.items()))), flush=True)

    # 4. lineage recall for top entities
    recall = []
    for ent in sorted(entities_seen):
        r = engine.ask(ent + "的数量是多少？")
        recall.append((ent, getattr(r, "text", "")))
        print("RESULT recall %s -> %s" % (ent, getattr(r, "text", "")), flush=True)

    stop_flag.set()
    th.join(timeout=5)

    # 5. resource summary
    if samples:
        rss = [s[1] for s in samples]
        mem = [s[2] for s in samples]
        print("RESULT rss_peak_mb=%d rss_final_mb=%d sysmem_peak_mb=%d sysmem_final_mb=%d" % (
            max(rss) // 1024, rss[-1] // 1024, max(mem), mem[-1]), flush=True)
    ods = [p[1] for p in per_frame]
    total = time.time() - t0
    print("RESULT SUMMARY frames=%d od_avg_s=%.1f od_min=%.1f od_max=%.1f total_s=%.1f" % (
        len(per_frame), sum(ods) / len(ods), min(ods), max(ods), total), flush=True)


if __name__ == "__main__":
    main()
