# SUPPLY_CHAIN.md — Supply Chain Disclosure (English mirror)

All external materials of this project are registered here. Rule: version
numbers are not enough — **hashes/signatures are the anchors**.
Chinese canonical: `SUPPLY_CHAIN.md`.

## Models

| Material | Version | Anchor | Source |
|---|---|---|---|
| Florence-2-base | microsoft/Florence-2-base (HF) | snapshot commit hash registered after download (below) | huggingface / hf-mirror |

Registered after download:
```
snapshot commit: 5ca5edf5bd017b9919c05d08aebef5e4c7ac3bac
download date: 2026-12-18
mirror path: hf-mirror.com (mirror for HF direct-connect timeout environments)
local cache: ~/.cache/huggingface/hub/models--microsoft--Florence-2-base
weights sha256: (model.safetensors hash to be registered at deployment freeze)
```

## Engine

See docs/COMPAT.md — devin_r7 copy, manifest sha256
`d94cbf5442455acf262870296be81c9e6c16fd9b6be950f14871535de2d1b900`.

## Python dependencies

Dev machine (Win10, Python 3.12 venv) verification baseline 2026-12-18:

```
torch==2.5.1+cpu          # note: torch 2.16+py3.13 fails DLL loading on Win10 1909;
torchvision==0.20.1+cpu   # 3.12+2.5.1 is the empirically working combo. No such constraint on Pi
transformers==4.48.3      # Florence-2 trust_remote_code compatible version, do not upgrade casually
timm==1.0.32
einops==0.8.2
pillow==13.0.0
opencv-python-headless==5.1.0.95
huggingface_hub==0.36.2
```

At Pi deployment freeze, register the full aarch64-side `pip freeze` output
plus per-wheel sha256.

## Demo images

`demo/images/` comes from the COCO val2017 public dataset
(images.cocodataset.org), used for pipeline verification only — not any
training/fine-tuning input.
