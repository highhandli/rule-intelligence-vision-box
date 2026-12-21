# -*- coding: utf-8 -*-
"""Persistent voice pipeline: byte-stream parser for sherpa-onnx-alsa.

Forensics facts (r35-vision-line, 2026-12-21):
- partial updates arrive as chunks: optional \x1b[2K then \r\r0:<partial text>
- endpoint close does NOT emit newline -- utterance end is detected client-side
  by idle gap after last update, or by text reset (shorter text = new utterance)
"""
import os, re, subprocess, sys, time, json, select

M = "/home/admin/models/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20"
CMD = (
    "env LD_LIBRARY_PATH=/home/admin/sherpa-onnx/lib /home/admin/sherpa-onnx/bin/sherpa-onnx-alsa"
    " --tokens=%s/tokens.txt --encoder=%s/encoder-epoch-99-avg-1.int8.onnx"
    " --decoder=%s/decoder-epoch-99-avg-1.onnx --joiner=%s/joiner-epoch-99-avg-1.int8.onnx"
    " --provider=cpu --num-threads=4 --hotwords-file=/home/admin/hotwords.txt --hotwords-score=4.0"
    " --decoding-method=modified_beam_search plughw:2,0"
) % (M, M, M, M)

IDLE_FINAL_S = 1.5

_ENGINE = None

def get_engine():
    global _ENGINE
    if _ENGINE is None:
        here = os.path.dirname(os.path.abspath(__file__))
        sys.path.insert(0, os.path.join(here, '..', 'engine'))
        sys.path.insert(0, here)
        import home_voice_rules
        _ENGINE = home_voice_rules.HomeVoiceRuleEngine(
            config_path=os.path.join(here, 'home_voice_rules.json'))
    return _ENGINE

def emit_final(text):
    try:
        rec = get_engine().process(text)
    except Exception as e:
        rec = {'ts': round(time.time(), 3), 'heard': text, 'error': str(e)}
    print(json.dumps(rec, ensure_ascii=False, default=str), flush=True)

def main():
    proc = subprocess.Popen(CMD, shell=True, stderr=subprocess.PIPE, stdout=subprocess.DEVNULL,
                            start_new_session=True)
    fd = proc.stderr.fileno()
    buf = b''
    cur = ''
    last_update = 0.0
    boot_done = False
    while True:
        r, _, _ = select.select([fd], [], [], 0.3)
        now = time.time()
        if r:
            chunk = os.read(fd, 2048)
            if not chunk:
                break
            try:
                with open('/tmp/pipe.dbg', 'ab') as _f:
                    _f.write(b'CHUNK %r\n' % chunk[:150])
            except Exception:
                pass
            buf += chunk
            if not boot_done:
                if b'Please speak' in buf:
                    boot_done = True
                    buf = b''
                else:
                    buf = buf[-200:]
                    continue
            if b'0:' not in buf:
                continue
            seg = buf.split(b'0:')[-1]
            buf = b''
            try:
                text = seg.decode('utf-8').strip()
            except UnicodeDecodeError:
                text = seg.decode('utf-8', 'ignore').strip()
            if text and text != cur:
                if cur and len(text) < len(cur):
                    emit_final(cur)
                    cur = ''
                cur = text
                last_update = now
                try:
                    with open('/tmp/pipe.dbg', 'a', encoding='utf-8') as _f:
                        _f.write('PARTIAL %r\n' % cur)
                except Exception:
                    pass
        if cur and (now - last_update) > IDLE_FINAL_S:
            emit_final(cur)
            cur = ''

if __name__ == '__main__':
    main()
