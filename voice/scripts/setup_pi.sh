#!/bin/sh
# Pi 5 deployment: sherpa-onnx + zipformer-zh-14M model.
# Run on the Pi. Model weights are NOT redistributed by this repo (licensing boundary).
set -e

pip3 install --user sherpa-onnx numpy

MODEL_DIR=/opt/models/sherpa-onnx-streaming-zipformer-zh-14M-2023-02-23
if [ ! -d "$MODEL_DIR" ]; then
  sudo mkdir -p /opt/models
  cd /opt/models
  sudo wget -q https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-zipformer-zh-14M-2023-02-23.tar.bz2
  sudo tar xf sherpa-onnx-streaming-zipformer-zh-14M-2023-02-23.tar.bz2
  sudo rm sherpa-onnx-streaming-zipformer-zh-14M-2023-02-23.tar.bz2
fi
echo "model ready: $MODEL_DIR"
ls "$MODEL_DIR" | grep onnx
echo "NOTE: if encoder/decoder/joiner filenames differ from encoder-epoch-99-avg-1.onnx etc.,"
echo "adjust voice/asr_zipformer.py create_recognizer() paths accordingly."
