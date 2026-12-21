"""Streaming zipformer ASR backend for the vision-box voice line.

Ported from rule-intelligence-offline-voice-box (T113, sherpa-ncnn
conv-emformer int8) with the recognizer swapped to sherpa-onnx streaming
zipformer-zh-14M. The Pi 5 has ample headroom for fp32 14M inference;
the accuracy gain over conv-emformer int8 is the point of the port.

License boundary: sherpa-onnx and model weights keep their upstream
licenses; this file is integration glue only (see LICENSING.md).
"""
import numpy as np

MODEL_DIR_DEFAULT = "/opt/models/sherpa-onnx-streaming-zipformer-zh-14M-2023-02-23"


def create_recognizer(model_dir=MODEL_DIR_DEFAULT, num_threads=4):
    import sherpa_onnx

    return sherpa_onnx.OnlineRecognizer.from_transducer(
        encoder=f"{model_dir}/encoder-epoch-99-avg-1.onnx",
        decoder=f"{model_dir}/decoder-epoch-99-avg-1.onnx",
        joiner=f"{model_dir}/joiner-epoch-99-avg-1.onnx",
        tokens=f"{model_dir}/tokens.txt",
        num_threads=num_threads,
        sample_rate=16000,
        feature_dim=80,
        decoding_method="greedy_search",
    )


class StreamingAsr:
    """Feed 16kHz mono float32 chunks; call finish() at segment end.

    The VAD layer owns segmentation; this class owns recognition only.
    Refusal is first-class: empty text is a legitimate result, never
    padded with a best guess.
    """

    def __init__(self, model_dir=MODEL_DIR_DEFAULT, num_threads=4):
        self.recognizer = create_recognizer(model_dir, num_threads)
        self.stream = self.recognizer.create_stream()

    def feed(self, pcm_f32: np.ndarray, sample_rate: int = 16000):
        self.stream.accept_waveform(sample_rate, pcm_f32.tolist())
        while self.recognizer.is_ready(self.stream):
            self.recognizer.decode_stream(self.stream)

    def finish(self) -> str:
        tail = np.zeros(int(0.5 * 16000), dtype=np.float32)
        self.stream.accept_waveform(16000, tail.tolist())
        self.stream.input_finished()
        while self.recognizer.is_ready(self.stream):
            self.recognizer.decode_stream(self.stream)
        text = self.recognizer.get_result(self.stream).strip()
        return text
