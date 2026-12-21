# -*- coding: utf-8 -*-
"""ctypes bindings for libsherpa-onnx-c-api.so, generated from c-api.h v2.0.4 layout.

Streaming zipformer transducer control: one persistent recognizer, one stream per
VAD segment. Utterance boundaries owned by OUR VAD, never by endpoint detection.
"""
import ctypes as C
import ctypes.util
import os

_LIB_PATHS = [
    "/home/admin/sherpa-onnx/lib/libsherpa-onnx-c-api.so",
    "libsherpa-onnx-c-api.so",
]


def load_lib():
    for p in _LIB_PATHS:
        if os.path.exists(p):
            return C.CDLL(p)
    return C.CDLL(_LIB_PATHS[-1])


# ---- struct layout (c-api.h v2.0.4, exact field order) ----

class FeatConfig(C.Structure):
    _fields_ = [("sample_rate", C.c_int32), ("feature_dim", C.c_int32)]


class TransducerConfig(C.Structure):
    _fields_ = [("encoder", C.c_char_p), ("decoder", C.c_char_p), ("joiner", C.c_char_p)]


class ParaformerConfig(C.Structure):
    _fields_ = [("encoder", C.c_char_p), ("decoder", C.c_char_p)]


class Zipformer2CtcConfig(C.Structure):
    _fields_ = [("model", C.c_char_p)]


class NemoCtcConfig(C.Structure):
    _fields_ = [("model", C.c_char_p)]


class ToneCtcConfig(C.Structure):
    _fields_ = [("model", C.c_char_p)]


class KaldiConfig(C.Structure):
    _fields_ = [("model_dir", C.c_char_p)]


class ModelConfig(C.Structure):
    _fields_ = [("transducer", TransducerConfig), ("paraformer", ParaformerConfig),
                ("zipformer2_ctc", Zipformer2CtcConfig), ("tokens", C.c_char_p),
                ("num_threads", C.c_int32), ("provider", C.c_char_p),
                ("debug", C.c_int32), ("model_type", C.c_char_p),
                ("modeling_unit", C.c_char_p), ("bpe_vocab", C.c_char_p),
                ("tokens_buf", C.c_char_p), ("tokens_buf_size", C.c_int32),
                ("nemo_ctc", NemoCtcConfig), ("t_one_ctc", ToneCtcConfig),
                ("kaldi", KaldiConfig)]


class CtcFstDecoderConfig(C.Structure):
    _fields_ = [("graph", C.c_char_p), ("max_active", C.c_int32)]


class HomophoneReplacerConfig(C.Structure):
    _fields_ = [("dict_dir", C.c_char_p), ("lexicon", C.c_char_p), ("rule_fsts", C.c_char_p)]


class RecognizerConfig(C.Structure):
    _fields_ = [("feat_config", FeatConfig), ("model_config", ModelConfig),
                ("decoding_method", C.c_char_p), ("max_active_paths", C.c_int32),
                ("enable_endpoint", C.c_int32),
                ("rule1_min_trailing_silence", C.c_float),
                ("rule2_min_trailing_silence", C.c_float),
                ("rule3_min_utterance_length", C.c_float),
                ("hotwords_file", C.c_char_p), ("hotwords_score", C.c_float),
                ("ctc_fst_decoder_config", CtcFstDecoderConfig),
                ("rule_fsts", C.c_char_p), ("rule_fars", C.c_char_p),
                ("blank_penalty", C.c_float),
                ("hotwords_buf", C.c_char_p), ("hotwords_buf_size", C.c_int32),
                ("hr", HomophoneReplacerConfig)]


class SherpaStreaming:
    """Persistent recognizer; one fresh stream per utterance segment."""

    def __init__(self, model_dir, tokens=None, threads=4, hotwords_file=None, hotwords_score=2.0):
        self.lib = load_lib()
        enc = os.path.join(model_dir, "encoder-epoch-99-avg-1.int8.onnx").encode()
        dec = os.path.join(model_dir, "decoder-epoch-99-avg-1.onnx").encode()
        joi = os.path.join(model_dir, "joiner-epoch-99-avg-1.int8.onnx").encode()
        tok = (tokens or os.path.join(model_dir, "tokens.txt")).encode()
        cfg = RecognizerConfig()
        cfg.feat_config.sample_rate = 16000
        cfg.feat_config.feature_dim = 80
        cfg.model_config.transducer.encoder = enc
        cfg.model_config.transducer.decoder = dec
        cfg.model_config.transducer.joiner = joi
        cfg.model_config.tokens = tok
        cfg.model_config.num_threads = threads
        cfg.model_config.provider = b"cpu"
        cfg.model_config.debug = 0
        cfg.decoding_method = b"modified_beam_search" if hotwords_file else b"greedy_search"
        cfg.max_active_paths = 4
        cfg.enable_endpoint = 0  # endpoint detection owned by our VAD, never sherpa
        cfg.rule1_min_trailing_silence = 2.4
        cfg.rule2_min_trailing_silence = 1.2
        cfg.rule3_min_utterance_length = 20.0
        if hotwords_file:
            cfg.hotwords_file = hotwords_file.encode()
        cfg.hotwords_score = hotwords_score
        cfg.ctc_fst_decoder_config.max_active = 3000
        cfg.blank_penalty = 0.0
        self._cfg = cfg  # keep alive
        self.lib.SherpaOnnxCreateOnlineRecognizer.restype = C.c_void_p
        self.lib.SherpaOnnxCreateOnlineRecognizer.argtypes = [C.POINTER(RecognizerConfig)]
        self.recognizer = self.lib.SherpaOnnxCreateOnlineRecognizer(C.byref(cfg))
        if not self.recognizer:
            raise RuntimeError("recognizer creation failed")
        self.lib.SherpaOnnxCreateOnlineStream.restype = C.c_void_p
        self.lib.SherpaOnnxCreateOnlineStream.argtypes = [C.c_void_p]
        self.lib.SherpaOnnxOnlineStreamAcceptWaveform.argtypes = [C.c_void_p, C.c_int32, C.POINTER(C.c_float), C.c_int32]
        self.lib.SherpaOnnxIsOnlineStreamReady.argtypes = [C.c_void_p, C.c_void_p]
        self.lib.SherpaOnnxDecodeOnlineStream.argtypes = [C.c_void_p, C.c_void_p]
        self.lib.SherpaOnnxGetOnlineStreamResultAsJson.restype = C.c_void_p
        self.lib.SherpaOnnxGetOnlineStreamResultAsJson.argtypes = [C.c_void_p, C.c_void_p]
        self.lib.SherpaOnnxDestroyOnlineStreamResultJson.argtypes = [C.c_void_p]
        self.lib.SherpaOnnxDestroyOnlineStream.argtypes = [C.c_void_p]
        self.lib.SherpaOnnxOnlineStreamInputFinished.argtypes = [C.c_void_p]

    def recognize_segment(self, pcm_f32):
        """pcm_f32: numpy float32 array 16kHz mono. Returns final text (possibly empty)."""
        n = len(pcm_f32)
        stream = self.lib.SherpaOnnxCreateOnlineStream(self.recognizer)
        try:
            buf = (C.c_float * n)(*pcm_f32.tolist())
            self.lib.SherpaOnnxOnlineStreamAcceptWaveform(stream, 16000, buf, n)
            # trailing silence padding so the final frames flush through the encoder
            pad = (C.c_float * 8000)()
            self.lib.SherpaOnnxOnlineStreamAcceptWaveform(stream, 16000, pad, 8000)
            self.lib.SherpaOnnxOnlineStreamInputFinished(stream)
            while self.lib.SherpaOnnxIsOnlineStreamReady(self.recognizer, stream):
                self.lib.SherpaOnnxDecodeOnlineStream(self.recognizer, stream)
            out = self.lib.SherpaOnnxGetOnlineStreamResultAsJson(self.recognizer, stream)
            if not out:
                return ""
            try:
                jstr = C.cast(out, C.c_char_p).value or b""
                import json as _json
                return (_json.loads(jstr.decode("utf-8", "replace")).get("text") or "").strip()
            except Exception:
                return ""
            finally:
                self.lib.SherpaOnnxDestroyOnlineStreamResultJson(out)
        finally:
            self.lib.SherpaOnnxDestroyOnlineStream(stream)
