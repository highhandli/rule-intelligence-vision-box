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

WAKE = re.compile(r'^(小丽|小律|小绿)(小丽|小律|小绿)?[,，]?')
LOCATIONS = ['客厅', '卧室', '厨房', '书房', '阳台', '浴室', '餐厅']
DEVICES = ['风扇', '灯', '空调', '电视', '窗帘', '加湿器']
ACTION_RE = re.compile(r'^(打开|开启|关掉|关闭|开|关)(.*)$')
IDLE_FINAL_S = 1.5

def parse(text):
    m = ACTION_RE.match(text)
    if not m:
        return None
    verb, rest = m.group(1), m.group(2)
    action = 'on' if verb in ('打开', '开启', '开') else 'off'
    loc = next((l for l in LOCATIONS if l in rest), None)
    dev = next((d for d in DEVICES if d in rest), None)
    if not dev:
        return {'type': 'unparsed_command', 'raw': text}
    return {'type': 'device_action', 'action': action, 'location': loc, 'device': dev, 'raw': text}

def emit_final(text):
    w = WAKE.match(text)
    woke = bool(w)
    body = WAKE.sub('', text).strip() if woke else text
    rec = {'ts': round(time.time(), 3), 'heard': text, 'wake': woke}
    if woke and body:
        rec['command'] = body
        rec['parsed'] = parse(body)
    elif woke:
        rec['note'] = 'wake_only'
    else:
        rec['note'] = 'no_wake_prefix'
    print(json.dumps(rec, ensure_ascii=False), flush=True)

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
        if cur and (now - last_update) > IDLE_FINAL_S:
            emit_final(cur)
            cur = ''

if __name__ == '__main__':
    main()
