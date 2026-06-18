"""Minimal perturbation utilities for local artifact sensitivity tests."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


@dataclass
class PerturbationSpec:
    start_ms: float
    duration_ms: float = 20.0
    amplitude: float = 0.02
    mode: str = "gaussian"
    frequency_hz: float = 6000.0



def _slice_bounds(length: int, sample_rate: int, start_ms: float, duration_ms: float) -> Tuple[int, int]:
    start = max(0, int(sample_rate * start_ms / 1000.0))
    end = min(length, start + max(1, int(sample_rate * duration_ms / 1000.0)))
    return start, end



def inject_local_artifact(audio: np.ndarray, sample_rate: int, spec: PerturbationSpec) -> np.ndarray:
    output = np.array(audio, copy=True)
    start, end = _slice_bounds(len(output), sample_rate, spec.start_ms, spec.duration_ms)
    if end <= start:
        return output

    segment_len = end - start
    if spec.mode == "gaussian":
        noise = np.random.normal(0.0, spec.amplitude, size=segment_len)
        output[start:end] = output[start:end] + noise
    elif spec.mode == "sine_blip":
        t = np.arange(segment_len) / float(sample_rate)
        blip = spec.amplitude * np.sin(2 * math.pi * spec.frequency_hz * t)
        output[start:end] = output[start:end] + blip
    else:
        raise ValueError(f"Unsupported perturbation mode: {spec.mode}")

    return np.clip(output, -1.0, 1.0)



def compare_logits(reference_logits, perturbed_logits) -> Dict[str, float]:
    reference = np.asarray(reference_logits, dtype=np.float32)
    perturbed = np.asarray(perturbed_logits, dtype=np.float32)
    delta = perturbed - reference
    return {
        "l2_delta": float(np.linalg.norm(delta)),
        "max_abs_delta": float(np.max(np.abs(delta))),
        "mean_abs_delta": float(np.mean(np.abs(delta))),
    }
