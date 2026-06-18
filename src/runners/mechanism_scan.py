"""Larger-scale mechanism experiment with direct delta/B/C extraction.

Runs trained Fake-Mamba and trained Transformer across larger sample sets and
multiple perturbation positions / amplitudes, then writes a machine-readable
summary for downstream plotting and reporting.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import List, Tuple

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT / "src"
CITE_DIR = ROOT / "cite" / "Fake-Mamba"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(CITE_DIR) not in sys.path:
    sys.path.insert(0, str(CITE_DIR))

from src.analysis.mi_hooks import ActivationStore, instrument_model
from src.analysis.mi_perturbation import PerturbationSpec, compare_logits, inject_local_artifact
from src.config.research_config import get_research_paths


DATASET_ROOT = ROOT / "dataset" / "eval" / "LA" / "LA"
PROTOCOL_DIR = DATASET_ROOT / "ASVspoof2019_LA_cm_protocols"
DEV_PROTOCOL = PROTOCOL_DIR / "ASVspoof2019.LA.cm.dev.trl.txt"
DEV_AUDIO_DIR = DATASET_ROOT / "ASVspoof2019_LA_dev" / "flac"
FAKEMAMBA_CKPT = ROOT / "artifacts" / "training_runs" / "fakemamba_la" / "best.pth"
TRANSFORMER_CKPT = ROOT / "artifacts" / "training_runs" / "transformer_la" / "best.pth"
OUTPUT_DIR = ROOT / "artifacts" / "mechanism_scan"
POSITIONS_MS = [220.0, 420.0, 620.0]
AMPLITUDES = [0.02, 0.08, 0.16]



def load_protocol_rows(protocol_path: Path) -> List[Tuple[str, str]]:
    rows: List[Tuple[str, str]] = []
    with protocol_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            rows.append((parts[1], parts[-1]))
    return rows



def pick_samples(rows: List[Tuple[str, str]], per_label: int = 20) -> List[Tuple[str, str]]:
    bonafide = [row for row in rows if row[1] == "bonafide"][:per_label]
    spoof = [row for row in rows if row[1] == "spoof"][:per_label]
    return bonafide + spoof



def tensorize(audio: np.ndarray, device: str):
    return torch.tensor(audio, dtype=torch.float32).unsqueeze(0).to(device)



def read_audio(audio_path: Path) -> tuple[np.ndarray, int]:
    audio, sr = sf.read(str(audio_path), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != 16000:
        raise RuntimeError(f"Expected 16000 Hz audio, got {sr} for {audio_path}")
    return audio, sr



def build_models(device: str):
    from model import Fake_Mamba, XLSR_Transformer  # type: ignore

    paths = get_research_paths()
    args = SimpleNamespace(
        emb_size=144,
        heads=4,
        kernel_size=31,
        num_encoders=7,
        FT_W2V=True,
        seed=1234,
        xlsr_path=str(paths.pretrained_xlsr_path),
    )
    fakemamba = Fake_Mamba(args, device).to(device).eval()
    fakemamba.load_state_dict(torch.load(FAKEMAMBA_CKPT, map_location=device))

    transformer = XLSR_Transformer(args, device).to(device).eval()
    transformer.load_state_dict(torch.load(TRANSFORMER_CKPT, map_location=device))
    return {"fakemamba": fakemamba, "transformer": transformer}



def summarize_delta_record(store: ActivationStore) -> dict:
    for record in reversed(store.records):
        if record.record_type == "mamba_core":
            out = {"module_name": record.module_name}
            for key in ["delta", "delta_raw", "B", "C", "A"]:
                value = record.tensors.get(key)
                if value is not None:
                    out[key] = {
                        "shape": list(value.shape),
                        "mean": float(value.float().mean().item()),
                        "std": float(value.float().std().item()) if value.numel() > 1 else 0.0,
                        "abs_mean": float(value.float().abs().mean().item()),
                        "abs_max": float(value.float().abs().max().item()),
                    }
            return out
    return {}



def run_one(model_name: str, model, audio: np.ndarray, sr: int, spec: PerturbationSpec, label: str, device: str):
    perturbed = inject_local_artifact(audio, sr, spec)
    original_store = ActivationStore()
    perturbed_store = ActivationStore()

    with instrument_model(model, original_store):
        with torch.no_grad():
            original_logits = model(tensorize(audio, device)).detach().cpu().numpy()[0]
    with instrument_model(model, perturbed_store):
        with torch.no_grad():
            perturbed_logits = model(tensorize(perturbed, device)).detach().cpu().numpy()[0]

    return {
        "model": model_name,
        "label": label,
        "position_ms": spec.start_ms,
        "amplitude": spec.amplitude,
        "logit_delta": compare_logits(original_logits, perturbed_logits),
        "original_mamba_core": summarize_delta_record(original_store),
        "perturbed_mamba_core": summarize_delta_record(perturbed_store),
    }



def aggregate(results: List[dict]) -> dict:
    summary = {}
    for model_name in sorted({r["model"] for r in results}):
        summary[model_name] = {}
        for label in sorted({r["label"] for r in results}):
            label_subset = [r for r in results if r["model"] == model_name and r["label"] == label]
            summary[model_name][label] = {}
            for pos in POSITIONS_MS:
                for amp in AMPLITUDES:
                    cell = [r for r in label_subset if r["position_ms"] == pos and r["amplitude"] == amp]
                    if cell:
                        key = f"pos_{int(pos)}ms_amp_{amp:.2f}"
                        summary[model_name][label][key] = {
                            "mean_logit_l2_delta": float(np.mean([x["logit_delta"]["l2_delta"] for x in cell])),
                            "max_logit_l2_delta": float(np.max([x["logit_delta"]["l2_delta"] for x in cell])),
                        }
    return summary



def main() -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = load_protocol_rows(DEV_PROTOCOL)
    selected = pick_samples(rows, per_label=20)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    models = build_models(device)

    results = []
    for utt_id, label in selected:
        audio_path = DEV_AUDIO_DIR / f"{utt_id}.flac"
        audio, sr = read_audio(audio_path)
        for pos in POSITIONS_MS:
            for amp in AMPLITUDES:
                spec = PerturbationSpec(start_ms=pos, duration_ms=20.0, amplitude=amp, mode="sine_blip")
                for model_name, model in models.items():
                    result = run_one(model_name, model, audio, sr, spec, label, device)
                    result["utt_id"] = utt_id
                    result["audio_path"] = str(audio_path)
                    results.append(result)

    report = {
        "experiment": "mechanism_scan_delta_bc",
        "device": device,
        "positions_ms": POSITIONS_MS,
        "amplitudes": AMPLITUDES,
        "num_samples": len(selected),
        "results": results,
        "aggregate": aggregate(results),
    }
    report_path = OUTPUT_DIR / "mechanism_scan_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report_path


if __name__ == "__main__":
    print(main())
