"""Local research configuration for the Fake-Mamba course project.

This module centralizes paths and lightweight runtime checks so the original
cite/Fake-Mamba code can be reused without keeping machine-specific constants
inside the training/evaluation scripts.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


ROOT = Path(__file__).resolve().parents[2]
CITE_DIR = ROOT / "cite" / "Fake-Mamba"
DEFAULT_DATASET_ROOT = ROOT / "dataset" / "eval" / "LA" / "LA"
DEFAULT_PROTOCOLS_DIR = DEFAULT_DATASET_ROOT / "ASVspoof2019_LA_cm_protocols"
DEFAULT_AUDIO_ROOT = DEFAULT_DATASET_ROOT
DEFAULT_OUTPUT_ROOT = ROOT / "artifacts"
DEFAULT_SCORE_DIR = DEFAULT_OUTPUT_ROOT / "scores"
DEFAULT_MODEL_DIR = DEFAULT_OUTPUT_ROOT / "models"
DEFAULT_PRETRAIN_DIR = ROOT / "pretrained"
DEFAULT_XLSR_CANDIDATES = [
    ROOT / "xlsr2_300m.pt",
    DEFAULT_PRETRAIN_DIR / "xlsr2_300m.pt",
]


@dataclass
class ResearchPaths:
    dataset_root: Path
    protocols_dir: Path
    audio_root: Path
    pretrained_xlsr_path: Optional[Path]
    output_root: Path
    score_dir: Path
    model_dir: Path



def _env_path(name: str, default: Path | None = None) -> Optional[Path]:
    value = os.environ.get(name)
    if value:
        return Path(value).expanduser().resolve()
    if default is None:
        return None
    return default.resolve()



def get_research_paths() -> ResearchPaths:
    output_root = _env_path("FAKEMAMBA_OUTPUT_ROOT", DEFAULT_OUTPUT_ROOT)
    score_dir = _env_path("FAKEMAMBA_SCORE_DIR", output_root / "scores")
    model_dir = _env_path("FAKEMAMBA_MODEL_DIR", output_root / "models")

    xlsr_path = _env_path("FAKEMAMBA_XLSR_PATH", None)
    if xlsr_path is None:
        for candidate in DEFAULT_XLSR_CANDIDATES:
            if candidate.exists():
                xlsr_path = candidate.resolve()
                break

    return ResearchPaths(
        dataset_root=_env_path("FAKEMAMBA_DATASET_ROOT", DEFAULT_DATASET_ROOT),
        protocols_dir=_env_path("FAKEMAMBA_PROTOCOLS_DIR", DEFAULT_PROTOCOLS_DIR),
        audio_root=_env_path("FAKEMAMBA_AUDIO_ROOT", DEFAULT_AUDIO_ROOT),
        pretrained_xlsr_path=xlsr_path,
        output_root=output_root,
        score_dir=score_dir,
        model_dir=model_dir,
    )



def ensure_runtime_dirs(paths: ResearchPaths) -> None:
    paths.output_root.mkdir(parents=True, exist_ok=True)
    paths.score_dir.mkdir(parents=True, exist_ok=True)
    paths.model_dir.mkdir(parents=True, exist_ok=True)



def detect_device(preferred: Optional[str] = None) -> str:
    if preferred:
        return preferred
    try:
        import torch

        return "cuda:0" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"



def describe_missing_prereqs(paths: ResearchPaths) -> list[str]:
    missing = []
    if not paths.dataset_root.exists():
        missing.append(f"dataset_root missing: {paths.dataset_root}")
    if not paths.protocols_dir.exists():
        missing.append(f"protocols_dir missing: {paths.protocols_dir}")
    if paths.pretrained_xlsr_path is None:
        missing.append(
            "pretrained XLS-R checkpoint not configured; set FAKEMAMBA_XLSR_PATH"
        )
    elif not paths.pretrained_xlsr_path.exists():
        missing.append(f"pretrained XLS-R checkpoint missing: {paths.pretrained_xlsr_path}")
    return missing
