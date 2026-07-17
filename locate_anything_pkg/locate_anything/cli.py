# -*- coding: utf-8 -*-
"""Command line entry point: `locate-anything image.png`"""

import argparse
import json
from pathlib import Path

from .config import DEFAULT_CATEGORIES
from .core import LocateAnything


def main():
    parser = argparse.ArgumentParser(
        description="Detect UI elements in an image with LocateAnything-3B"
    )
    parser.add_argument("image", help="Path to the input image")
    parser.add_argument(
        "--categories", nargs="*", default=None,
        help="Custom category labels to detect (defaults to a built-in UI set)",
    )
    parser.add_argument(
        "--output", "-o", default="detected_ui_elements.png",
        help="Where to save the annotated image",
    )
    parser.add_argument(
        "--json-output", default=None,
        help="Optional path to also dump raw detections as JSON",
    )
    parser.add_argument("--hf-token", default=None, help="Hugging Face access token")
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    args = parser.parse_args()

    la = LocateAnything(hf_token=args.hf_token)
    result = la.detect(
        args.image,
        categories=args.categories or DEFAULT_CATEGORIES,
        max_new_tokens=args.max_new_tokens,
        save_path=args.output,
    )

    print(f"Total detected: {result['total']}")
    for name, count in sorted(result["counts"].items()):
        print(f"{name:<25}: {count}")
    print(f"Annotated image saved to: {args.output}")

    if args.json_output:
        payload = {k: v for k, v in result.items() if k != "annotated_image"}
        Path(args.json_output).write_text(json.dumps(payload, indent=2))
        print(f"Detections saved to: {args.json_output}")


if __name__ == "__main__":
    main()
