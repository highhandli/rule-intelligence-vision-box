# -*- coding: utf-8 -*-
"""ASR debug: decode a recorded wav with different configs to isolate empty-output cause."""
import os, sys, time
import numpy as np
sys.path.insert(0, '/home/admin/rule-intelligence-vision-box/voice')
from sherpa_ctypes import SherpaStreaming

M = '/home/admin/models/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20'
HW = '/home/admin/voice-hotwords.txt'

raw = open('/tmp/ref_utterance.raw', 'rb').read() if os.path.exists('/tmp/ref_utterance.raw') else None
if raw is None:
    print('no ref audio'); sys.exit(1)
pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
print('ref len %.2fs' % (len(pcm) / 16000), flush=True)

for label, hw in [('greedy-no-hotwords', None), ('beam+hotwords', HW)]:
    rec = SherpaStreaming(MODEL_DIR, threads=4, hotwords_file=hw, hotwords_score=2.0)
    t0 = time.time()
    txt = rec.recognize_segment(pcm)
    print('%s -> %r (%.2fs)' % (label, txt, time.time() - t0), flush=True)
    del rec
