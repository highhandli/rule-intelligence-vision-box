# -*- coding: utf-8 -*-
"""Pre-download Florence-2-base weights via hf-mirror (for offline/Pi transfer)."""
import os
import sys
import io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from huggingface_hub import snapshot_download

path = snapshot_download("microsoft/Florence-2-base")
print("downloaded to:", path)
