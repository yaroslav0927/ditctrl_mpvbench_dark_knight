#!/usr/bin/env python3
"""Compute the scoped DiTCtrl metrics from pre-computed CLIP embeddings."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _normalized_rows(values: list[list[float]], label: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2 or array.shape[0] == 0:
        raise ValueError(f"{label} must be a non-empty 2D array")
    if not np.isfinite(array).all():
        raise ValueError(f"{label} contains a non-finite value")
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    if np.any(norms <= 0):
        raise ValueError(f"{label} contains a zero-length embedding")
    return array / norms


def compute_case(case: dict, cscv_lambda: float) -> dict:
    image = _normalized_rows(case["image_embeddings"], "image_embeddings")
    text = _normalized_rows(case["text_embeddings"], "text_embeddings")
    prompt_idx = np.asarray(case["frame_prompt_indices"], dtype=np.int64)

    if len(image) < 2:
        raise ValueError("at least two image embeddings are required")
    if prompt_idx.shape != (len(image),):
        raise ValueError("frame_prompt_indices must contain one index per image embedding")
    if np.any(prompt_idx < 0) or np.any(prompt_idx >= len(text)):
        raise ValueError("frame_prompt_indices contains an invalid text index")
    if image.shape[1] != text.shape[1]:
        raise ValueError("image and text embedding dimensions must match")

    adjacent = np.sum(image[:-1] * image[1:], axis=1)
    mean_adjacent = float(np.mean(adjacent))
    if mean_adjacent <= 0:
        raise ValueError("CSCV requires a positive mean adjacent-frame similarity")
    coefficient = float(np.std(adjacent) / mean_adjacent)
    cscv = float(1.0 / (1.0 + cscv_lambda * coefficient))

    selected_text = text[prompt_idx]
    frame_text = np.sum(image * selected_text, axis=1)
    return {
        "id": str(case.get("id", "")),
        "cscv": cscv,
        "image_image_similarity": mean_adjacent,
        "text_video_similarity": float(np.mean(frame_text)),
    }


def evaluate(payload: dict) -> dict:
    if payload.get("schema_version") != "1.0":
        raise ValueError("unsupported fixture schema_version")
    cscv_lambda = float(payload.get("lambda", 10.0))
    if not np.isfinite(cscv_lambda) or cscv_lambda < 0:
        raise ValueError("lambda must be finite and non-negative")
    cases = payload.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("fixture must contain at least one case")

    results = [compute_case(case, cscv_lambda) for case in cases]
    metric_names = ("cscv", "image_image_similarity", "text_video_similarity")
    aggregate = {
        name: float(np.mean([item[name] for item in results]))
        for name in metric_names
    }
    return {
        "schema_version": "1.0",
        "lambda": cscv_lambda,
        "cases": results,
        "aggregate": aggregate,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    payload = json.loads(args.input.read_text(encoding="utf-8"))
    result = evaluate(payload)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
