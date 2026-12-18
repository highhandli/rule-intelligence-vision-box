# -*- coding: utf-8 -*-
"""Perception front-end: Florence-2 object detection on CPU.

Contract: image path/PIL.Image -> list of detections {label, box, score?}.
The perception layer is a closed-model artifact: labels come from the model's
own vocabulary. The rule engine never sees pixels or English labels — the
normalize layer mediates everything.
"""
from __future__ import annotations

import os

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

MODEL_ID = "microsoft/Florence-2-base"
TASK = "<OD>"


class Florence2Detector:
    def __init__(self, model_id: str = MODEL_ID):
        import torch
        from transformers import AutoModelForCausalLM, AutoProcessor

        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, trust_remote_code=True
        ).eval()

    def detect(self, image):
        """image: PIL.Image (RGB). Returns {'bboxes': [[x1,y1,x2,y2],...], 'labels': [str,...]}"""
        inputs = self.processor(text=TASK, images=image, return_tensors="pt")
        with self.torch.no_grad():
            generated_ids = self.model.generate(
                input_ids=inputs["input_ids"],
                pixel_values=inputs["pixel_values"],
                max_new_tokens=1024,
                num_beams=3,
            )
        text = self.processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
        parsed = self.processor.post_process_generation(
            text, task=TASK, image_size=(image.width, image.height)
        )
        out = parsed.get(TASK, {})
        return {"bboxes": out.get("bboxes", []), "labels": out.get("labels", [])}
