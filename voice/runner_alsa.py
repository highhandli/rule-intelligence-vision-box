"""ALSA-binary voice runner: spawn sherpa-onnx-alsa, parse final texts.

sherpa-onnx PyPI publishes no aarch64+cp313 wheel (Pi OS ships Python 3.13),
so the Pi uses the prebuilt static binaries instead. sherpa-onnx-alsa owns
capture, VAD/endpointing and recognition internally -- this runner owns only
the text interface: stdout final lines -> engine session / JSONL.

Empty or whitespace results are never emitted; refusal stays first-class.
"""
import argparse
import json
import subprocess
import sys
import time

BIN = "/home/admin/sherpa-onnx/bin/sherpa-onnx-alsa"
LIB = "/home/admin/sherpa-onnx/lib"
MODEL = "/home/admin/models/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20"


def build_cmd(model_dir=MODEL, device=None, threads=4):
    # bilingual zh-en zipformer: int8 encoder/joiner, fp32 decoder
    # (the exact asset validated on the phone app)
    cmd = [
        BIN,
        "--encoder=%s/encoder-epoch-99-avg-1.int8.onnx" % model_dir,
        "--decoder=%s/decoder-epoch-99-avg-1.onnx" % model_dir,
        "--joiner=%s/joiner-epoch-99-avg-1.int8.onnx" % model_dir,
        "--tokens=%s/tokens.txt" % model_dir,
        "--num-threads=%d" % threads,
        "--decoding-method=greedy_search",
    ]
    if device:
        cmd.append(device)
    return cmd


def run(engine=None, device=None, model_dir=MODEL):
    env = {"LD_LIBRARY_PATH": LIB, "PATH": "/usr/bin:/bin"}
    proc = subprocess.Popen(
        build_cmd(model_dir, device),
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        env=env, bufsize=1, universal_newlines=True, encoding="utf-8", errors="replace",
    )
    for line in proc.stdout:
        text = line.strip()
        if not text or text.startswith("Recognized") or text.startswith("--"):
            continue
        # sherpa-onnx-alsa final lines are plain recognized text; partials
        # are overwritten with \r and rarely reach line-buffered pipes
        rec = {"ts": round(time.time(), 3), "text": text}
        if engine is not None:
            answer = engine.ask(text) if hasattr(engine, "ask") else engine.process(text)
            rec["answer"] = getattr(answer, "text", None) or getattr(answer, "message", None) or str(answer)
        print(json.dumps(rec, ensure_ascii=False), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default=None)
    p.add_argument("--model-dir", default=MODEL)
    p.add_argument("--engine", action="store_true")
    args = p.parse_args()
    engine = None
    if args.engine:
        sys.path.insert(0, "engine")
        try:
            from ruleintel import RuleIntelligenceSystem
            engine = RuleIntelligenceSystem()
        except Exception as e:
            print("engine-init-error: %s" % e, file=sys.stderr, flush=True)
            sys.exit(2)
    run(engine, args.device, args.model_dir)


if __name__ == "__main__":
    main()
