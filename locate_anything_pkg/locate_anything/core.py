# -*- coding: utf-8 -*-
"""High level interface around the nvidia/LocateAnything-3B model."""

from pathlib import Path
from typing import Dict, List, Optional, Union

import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor, AutoTokenizer

from .config import DEFAULT_CATEGORIES, DEFAULT_MODEL_NAME
from .postprocessing import draw_detections, parse_detections

ImageInput = Union[str, Path, Image.Image]


class LocateAnything:
    """Simple interface for UI-element detection with LocateAnything-3B.

    Example:
        >>> from locate_anything import LocateAnything
        >>> la = LocateAnything()
        >>> result = la.detect("screenshot.png")
        >>> result["total"]
        42
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        device_map: str = "auto",
        torch_dtype: torch.dtype = torch.bfloat16,
        hf_token: Optional[str] = None,
    ):
        """Load the tokenizer, processor and model once for reuse.

        Args:
            model_name: Hugging Face repo id to load.
            device_map: Passed straight through to ``from_pretrained``.
            torch_dtype: Precision to load the model weights in.
            hf_token: Optional Hugging Face token. If omitted, relies on a
                prior ``huggingface-cli login`` / cached credentials. Only
                needed if the model repo is gated.
        """
        self.model_name = model_name
        if hf_token:
            from huggingface_hub import login

            login(token=hf_token)

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
            trust_remote_code=True,
            device_map=device_map,
        ).eval()

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    def detect(
        self,
        image: ImageInput,
        categories: Optional[List[str]] = None,
        max_new_tokens: int = 2048,
        generation_mode: str = "hybrid",
        save_path: Optional[Union[str, Path]] = None,
        draw: bool = True,
    ) -> Dict:
        """Run detection on a single image.

        Args:
            image: A file path or an already-loaded ``PIL.Image``.
            categories: Labels to look for. Defaults to a broad set of
                common UI element categories.
            max_new_tokens: Generation budget passed to ``model.generate``.
            generation_mode: Passed straight through to ``model.generate``.
            save_path: If given, saves the annotated image to this path.
            draw: Whether to render an annotated copy of the image at all.

        Returns:
            Dict with keys ``raw_output``, ``detections``, ``counts``,
            ``total``, and ``annotated_image`` (``None`` if ``draw=False``).
        """
        pil_image = self._load_image(image)
        categories = categories or DEFAULT_CATEGORIES
        prompt = self._build_prompt(categories)

        inputs = self._preprocess(pil_image, prompt)
        raw_output = self._generate(inputs, max_new_tokens, generation_mode)
        detections, counts = parse_detections(raw_output, pil_image.size)

        annotated = None
        if draw:
            annotated = draw_detections(pil_image.copy(), detections)
            if save_path:
                annotated.save(save_path)

        return {
            "raw_output": raw_output,
            "detections": detections,
            "counts": dict(counts),
            "total": len(detections),
            "annotated_image": annotated,
        }

    def detect_batch(
        self,
        images: List[ImageInput],
        categories: Optional[List[str]] = None,
        **kwargs,
    ) -> List[Dict]:
        """Convenience wrapper to run ``detect`` over a list of images."""
        return [self.detect(img, categories=categories, **kwargs) for img in images]

    # -- internal helpers -------------------------------------------------

    @staticmethod
    def _load_image(image: ImageInput) -> Image.Image:
        if isinstance(image, Image.Image):
            return image.convert("RGB")
        return Image.open(image).convert("RGB")

    @staticmethod
    def _build_prompt(categories: List[str]) -> str:
        return (
            "Locate all the instances that matches the following description: "
            f"{'</c>'.join(categories)}."
        )

    def _preprocess(self, pil_image: Image.Image, prompt: str):
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        images, videos = self.processor.process_vision_info(messages)
        inputs = self.processor(
            text=[text], images=images, videos=videos, return_tensors="pt"
        ).to(self.device)

        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(self.model.dtype)
        return inputs

    def _generate(self, inputs, max_new_tokens: int, generation_mode: str) -> str:
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                tokenizer=self.tokenizer,
                max_new_tokens=max_new_tokens,
                generation_mode=generation_mode,
                use_cache=True,
            )
        response = outputs
        if isinstance(response, (tuple, list)):
            response = response[0]
        return response
