# -*- coding: utf-8 -*-
"""Controlled decode experiment on captured segments (runs on Pi).

Variables: gain amplification, trailing padding length, hotwords on/off.
"""
import sys, time
import numpy as np
sys.path.insert(0, '/home/admin/rule-intelligence-vision-box/voice')
import ctypes as C
from sherpa_ctypes import SherpaStreaming

M = '/home/admin/models/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20'
HW = '/home/admin/hotwords.txt'


def decode_with(rec, pcm, pad_samples):
    n = len(pcm)
    stream = rec.lib.SherpaOnnxCreateOnlineStream(rec.recognizer)
    try:
        buf = (C.c_float * n)(*pcm.tolist())
        rec.lib.SherpaOnnxOnlineStreamAcceptWaveform(stream, 16000, buf, n)
        if pad_samples:
            pad = (C.c_float * pad_samples)()
            rec.lib.SherpaOnnxOnlineStreamAcceptWaveform(stream, 16000, pad, pad_samples)
        rec.lib.SherpaOnnxOnlineStreamInputFinished(stream)
        while rec.lib.SherpaOnnxIsOnlineStreamReady(rec.recognizer, stream):
            rec.lib.SherpaOnnxDecodeOnlineStream(rec.recognizer, stream)
        out = rec.lib.SherpaOnnxGetOnlineStreamResultAsJson(rec.recognizer, stream)
        if not out:
            return ''
        try:
            import json
            return (json.loads(C.cast(out, C.c_char_p).value.decode('utf-8', 'replace')).get('text') or '').strip()
        finally:
            rec.lib.SherpaOnnxDestroyOnlineStreamResultJson(out)
    finally:
        rec.lib.SherpaOnnxDestroyOnlineStream(stream)


rec = SherpaStreaming(M, threads=4, hotwords_file=HW, hotwords_score=2.0)
for seg in (1, 2):
    pcm16 = np.fromfile('/tmp/seg%d.raw' % seg, dtype=np.int16)
    base = pcm16.astype(np.float32) / 32768.0
    for label, gain, pad in [
        ('asis+0.5s', 1.0, 8000),
        ('asis+1.5s', 1.0, 24000),
        ('gain3+0.5s', 3.0, 8000),
        ('gain3+1.5s', 3.0, 24000),
        ('gain6+1.5s', 6.0, 24000),
    ]:
        amp = np.clip(base * gain, -1.0, 1.0).astype(np.float32)
        t0 = time.time()
        txt = decode_with(rec, amp, pad)
        print('seg%d %-12s -> %r (%.2fs)' % (seg, label, txt, time.time() - t0), flush=True)
