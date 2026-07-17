# -*- coding: utf-8 -*-
"""Utilities to turn raw model text output into structured detections."""

import re
from collections import Counter
from typing import Dict, List, Tuple

from PIL import Image, ImageDraw

from .config import DETECTION_PATTERN


def parse_detections(response: str, image_size: Tuple[int, int]) -> Tuple[List[Dict], Counter]:
    """Parse the model's raw text output into a list of detection dicts.

    Args:
        response: Raw decoded text returned by ``model.generate``.
        image_size: ``(width, height)`` of the original image, used to
            rescale the model's 0-1000 normalized coordinates back to pixels.

    Returns:
        A tuple of ``(detections, counts)`` where ``detections`` is a list of
        ``{"label": str, "bbox_pixels": [x1, y1, x2, y2]}`` dicts and
        ``counts`` is a ``Counter`` of detections per label.
    """
    width, height = image_size
    matches = re.findall(DETECTION_PATTERN, response)

    counts: Counter = Counter()
    detections: List[Dict] = []

    for label, x1, y1, x2, y2 in matches:
        label = label.strip() or "object"
        counts[label] += 1
        sx1, sy1 = int(int(x1) / 1000 * width), int(int(y1) / 1000 * height)
        sx2, sy2 = int(int(x2) / 1000 * width), int(int(y2) / 1000 * height)
        detections.append({"label": label, "bbox_pixels": [sx1, sy1, sx2, sy2]})

    return detections, counts


def draw_detections(
    image: Image.Image,
    detections: List[Dict],
    outline: str = "red",
    width: int = 3,
) -> Image.Image:
    """Draw bounding boxes + labels on a copy of the image and return it."""
    draw = ImageDraw.Draw(image)
    for det in detections:
        x1, y1, x2, y2 = det["bbox_pixels"]
        draw.rectangle([x1, y1, x2, y2], outline=outline, width=width)
        draw.text((x1, max(0, y1 - 15)), det["label"], fill=outline)
    return image
