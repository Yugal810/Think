"""Offline RapidOCR fallback when Windows UI Automation exposes few or no elements."""

from __future__ import annotations

import hashlib
import numpy as np

from screen.capture import ScreenCapture, UIElement

_ocr_engine = None
_last_result = (None, None)


def _get_engine():
    global _ocr_engine
    if _ocr_engine is None:
        from rapidocr import RapidOCR

        print("[OCR] Loading RapidOCR fallback (first use)...")
        _ocr_engine = RapidOCR()
    return _ocr_engine


def get_ocr_elements(
    capture: ScreenCapture,
    max_elements: int = 60,
    min_score: float = 0.5,
) -> list[UIElement]:
    """Run RapidOCR on the resized capture and return UIElements in real screen coords."""
    try:
        engine = _get_engine()
        arr = np.array(capture.image.convert("RGB"))
        global _last_result
        key = (arr.shape, hashlib.blake2b(arr, digest_size=16).digest())
        previous, result = _last_result
        if previous != key:
            result = engine(arr)
            _last_result = (key, result)
    except Exception as exc:
        print(f"[OCR] Failed: {exc}")
        return []

    items: list[tuple[str, tuple[int, int, int, int]]] = []

    # Support both RapidOCR v3 object output (.boxes/.txts/.scores) and legacy tuple output
    if hasattr(result, "boxes") and hasattr(result, "txts"):
        boxes = result.boxes if result.boxes is not None else []
        txts = result.txts if result.txts is not None else []
        scores = result.scores if getattr(result, "scores", None) is not None else [1.0] * len(txts)
        raw_iter = zip(boxes, txts, scores)
    elif isinstance(result, tuple) and result:
        rows = result[0] or []
        raw_iter = ((r[0], r[1], float(r[2])) for r in rows if len(r) >= 3)
    else:
        return []

    for box, text, score in raw_iter:
        if score is not None and float(score) < min_score:
            continue
        label = " ".join(str(text).split()).strip()
        if not label:
            continue
        xs = [float(p[0]) for p in box]
        ys = [float(p[1]) for p in box]
        l_orig, t_orig = capture.to_screen_coords(min(xs), min(ys))
        r_orig, b_orig = capture.to_screen_coords(max(xs), max(ys))
        items.append((label[:60], (l_orig, t_orig, r_orig, b_orig)))
        if len(items) >= max_elements:
            break

    items.sort(key=lambda item: (item[1][1] // 24, item[1][0]))
    return [
        UIElement(
            id=idx,
            name=name,
            control_type="Text",
            bbox_orig=bbox,
            source="ocr",
            window_title=capture.window_title,
        )
        for idx, (name, bbox) in enumerate(items, start=1)
    ]
