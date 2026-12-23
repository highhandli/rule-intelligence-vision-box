# Raspberry Pi 5 Deployment Guide (English mirror)

Chinese canonical: `PI_DEPLOY.md`.

## System

Raspberry Pi OS Lite 64-bit (Bookworm). Preset when flashing with Raspberry Pi Imager:
- Enable SSH (password or key)
- WiFi credentials
- Hostname suggestion: `vision-box`

Do not install the desktop edition: headless operation, memory belongs to the model.

## Base environment

```bash
sudo apt update && sudo apt full-upgrade -y
sudo apt install -y python3-venv python3-pip v4l-utils git
python3 -m venv ~/venvvision
source ~/venvvision/bin/activate
```

## Dependency installation (ARM64 notes)

On Pi, torch uses the official PyPI wheel (aarch64 manylinux, CPU-only default):

```bash
pip install torch torchvision
pip install transformers timm einops pillow opencv-python-headless huggingface_hub
```

If opencv compilation hangs on aarch64, use `sudo apt install python3-opencv`
instead and create the venv with `--system-site-packages`.

## Model download

```bash
HF_ENDPOINT=https://hf-mirror.com python perception/download_model.py
```

On Chinese networks, hf-mirror is mandatory. Model ~0.5GB (base), stored in
`~/.cache/huggingface`.

## UVC camera

Verify after plugging in:

```bash
v4l2-ctl --list-devices
v4l2-ctl -d /dev/video0 --list-ctrls    # check exposure/gain control ranges
```

**Lock exposure** (frame-to-frame consistency is the premise of change detection):

```bash
v4l2-ctl -d /dev/video0 --set-ctrl auto_exposure=1
v4l2-ctl -d /dev/video0 --set-ctrl exposure_time_absolute=200
v4l2-ctl -d /dev/video0 --set-ctrl white_balance_automatic=0
```

Values vary by camera; use the ranges from `--list-ctrls`. After locking, take
two shots of a fixed scene and compare — near-zero pixel difference means locked.

## Running

```bash
python demo/run_demo.py                 # static image sequence verification
# live mode (phase 3) documented separately
```

## Performance expectation (Pi 5, CPU-only)

Florence-2-base single-image detection estimated at 5-20 seconds (A76×4). This
is not a defect — emission throttling means the engine consumes only "changes";
second-level latency is acceptable for scene-monitoring semantics.
