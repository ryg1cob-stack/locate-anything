# -*- coding: utf-8 -*-
"""Default configuration values for the LocateAnything package."""

DEFAULT_MODEL_NAME = "nvidia/LocateAnything-3B"

DEFAULT_CATEGORIES = [
    "button", "icon", "text", "QR code", "toggle switch", "tab",
    "navigation icon", "status bar icon", "notification icon", "clock",
    "image", "search bar", "text field", "checkbox", "radio button",
    "slider", "menu", "card",
]

DETECTION_PATTERN = (
    r"(?:<ref>)?([^<>]*?)(?:</ref>)?\s*<box><(\d+)><(\d+)><(\d+)><(\d+)></box>"
)
