"""Utilities for exporting MI hook outputs in a consistent schema."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import torch

from src.analysis.mi_hooks import ActivationStore



def summarize_store(store: ActivationStore) -> Dict[str, Any]:
    summary = {"records": []}
    for record in store.records:
        summary["records"].append(
            {
                "module_name": record.module_name,
                "record_type": record.record_type,
                "metadata": record.metadata,
                "tensors": {
                    key: {
                        "shape": list(value.shape),
                        "dtype": str(value.dtype),
                        "mean": float(value.float().mean().item()) if value.numel() else 0.0,
                        "std": float(value.float().std().item()) if value.numel() > 1 else 0.0,
                    }
                    for key, value in record.tensors.items()
                    if torch.is_tensor(value)
                },
            }
        )
    return summary



def save_store_summary(store: ActivationStore, output_path: str | Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summarize_store(store), indent=2), encoding="utf-8")
    return output_path
