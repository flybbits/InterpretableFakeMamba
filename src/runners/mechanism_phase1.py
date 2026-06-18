"""Phase-one stronger mechanism scan with larger samples, richer perturbations, and statistics.

This extends the earlier mechanism scan to support multiple perturbation
families and larger sample counts so we can build a stronger evidence chain for
whether trained Fake-Mamba reacts more strongly than trained Transformer to
localized synthesis-like artifacts.
"""

from __future__ import annotations

import json
import math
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
OUTPUT_DIR = ROOT / "artifacts" / "mechanism_phase1"
POSITIONS_MS = [120.0, 320.0, 520.0, 720.0]
AMPLITUDES = [0.02, 0.08, 0.16]
MODES = ["sine_blip", "gaussian", "dropout"]
SAMPLES_PER_LABEL = 10



def load_protocol_rows(protocol_path: Path) -> List[Tuple[str, str]]:
    rows: List[Tuple[str, str]] = []
    with protocol_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            rows.append((parts[1], parts[-1]))
    return rows



def pick_samples(rows: List[Tuple[str, str]], per_label: int = SAMPLES_PER_LABEL) -> List[Tuple[str, str]]:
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



def custom_perturb(audio: np.ndarray, sample_rate: int, start_ms: float, duration_ms: float, amplitude: float, mode: str) -> np.ndarray:
    if mode in {"sine_blip", "gaussian"}:
        spec = PerturbationSpec(start_ms=start_ms, duration_ms=duration_ms, amplitude=amplitude, mode=mode)
        return inject_local_artifact(audio, sample_rate, spec)

    output = np.array(audio, copy=True)
    start = max(0, int(sample_rate * start_ms / 1000.0))
    end = min(len(output), start + max(1, int(sample_rate * duration_ms / 1000.0)))
    if end <= start:
        return output

    if mode == "dropout":
        output[start:end] = 0.0
    elif mode == "gain_boost":
        output[start:end] = np.clip(output[start:end] * (1.0 + amplitude * 4.0), -1.0, 1.0)
    else:
        raise ValueError(f"Unsupported mode: {mode}")
    return output



def latest_sequence_from_store(store: ActivationStore) -> np.ndarray | None:
    for record in reversed(store.records):
        for key in ["mamba_merged", "output", "attention_out", "projected"]:
            value = record.tensors.get(key)
            if value is not None and getattr(value, "ndim", 0) == 3:
                return value.numpy()[0]
    return None



def summarize_mamba_core(store: ActivationStore) -> dict:
    for record in reversed(store.records):
        if record.record_type == "mamba_core":
            summary = {"module_name": record.module_name}
            for key in ["delta", "delta_raw", "B", "C", "A"]:
                value = record.tensors.get(key)
                if value is not None:
                    array = value.float()
                    summary[key] = {
                        "shape": list(value.shape),
                        "mean": float(array.mean().item()),
                        "std": float(array.std().item()) if array.numel() > 1 else 0.0,
                        "abs_mean": float(array.abs().mean().item()),
                        "abs_max": float(array.abs().max().item()),
                    }
            return summary
    return {}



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



def bootstrap_ci(values: List[float], rng: np.random.Generator, n_boot: int = 1000) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float32)
    if len(arr) == 0:
        return 0.0, 0.0
    means = []
    for _ in range(n_boot):
        sample = rng.choice(arr, size=len(arr), replace=True)
        means.append(float(np.mean(sample)))
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))



def cohen_d(x: List[float], y: List[float]) -> float:
    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    if len(x) == 0 or len(y) == 0:
        return 0.0
    nx, ny = len(x), len(y)
    vx, vy = np.var(x, ddof=1), np.var(y, ddof=1)
    pooled = math.sqrt(((nx - 1) * vx + (ny - 1) * vy) / max(nx + ny - 2, 1))
    if pooled == 0:
        return 0.0
    return float((np.mean(x) - np.mean(y)) / pooled)



def run_one(model_name: str, model, audio: np.ndarray, sr: int, start_ms: float, amplitude: float, mode: str, label: str, device: str):
    perturbed = custom_perturb(audio, sr, start_ms, 20.0, amplitude, mode)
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
        "position_ms": start_ms,
        "amplitude": amplitude,
        "mode": mode,
        "logit_delta": compare_logits(original_logits, perturbed_logits),
        "original_mamba_core": summarize_mamba_core(original_store),
        "perturbed_mamba_core": summarize_mamba_core(perturbed_store),
    }



def aggregate(results: List[dict]) -> dict:
    summary = {}
    for model_name in sorted({r["model"] for r in results}):
        summary[model_name] = {}
        for label in sorted({r["label"] for r in results}):
            label_subset = [r for r in results if r["model"] == model_name and r["label"] == label]
            summary[model_name][label] = {}
            for mode in MODES:
                summary[model_name][label][mode] = {}
                for pos in POSITIONS_MS:
                    for amp in AMPLITUDES:
                        cell = [r for r in label_subset if r["position_ms"] == pos and r["amplitude"] == amp and r["mode"] == mode]
                        if cell:
                            key = f"pos_{int(pos)}ms_amp_{amp:.2f}"
                            summary[model_name][label][mode][key] = {
                                "mean_logit_l2_delta": float(np.mean([x["logit_delta"]["l2_delta"] for x in cell])),
                                "max_logit_l2_delta": float(np.max([x["logit_delta"]["l2_delta"] for x in cell])),
                            }
    return summary



def compute_statistics(results: List[dict]) -> dict:
    rng = np.random.default_rng(1234)
    stats = {}
    for label in ["bonafide", "spoof"]:
        stats[label] = {}
        for mode in MODES:
            fake_vals = [r["logit_delta"]["l2_delta"] for r in results if r["model"] == "fakemamba" and r["label"] == label and r["mode"] == mode]
            trans_vals = [r["logit_delta"]["l2_delta"] for r in results if r["model"] == "transformer" and r["label"] == label and r["mode"] == mode]
            stats[label][mode] = {
                "fakemamba_mean": float(np.mean(fake_vals)) if fake_vals else 0.0,
                "transformer_mean": float(np.mean(trans_vals)) if trans_vals else 0.0,
                "fakemamba_ci95": bootstrap_ci(fake_vals, rng),
                "transformer_ci95": bootstrap_ci(trans_vals, rng),
                "cohen_d": cohen_d(fake_vals, trans_vals),
            }
    return stats



def main() -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = load_protocol_rows(DEV_PROTOCOL)
    selected = pick_samples(rows, per_label=SAMPLES_PER_LABEL)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    models = build_models(device)

    results = []
    for utt_id, label in selected:
        audio_path = DEV_AUDIO_DIR / f"{utt_id}.flac"
        audio, sr = read_audio(audio_path)
        for mode in MODES:
            for pos in POSITIONS_MS:
                for amp in AMPLITUDES:
                    for model_name, model in models.items():
                        result = run_one(model_name, model, audio, sr, pos, amp, mode, label, device)
                        result["utt_id"] = utt_id
                        result["audio_path"] = str(audio_path)
                        results.append(result)

    report = {
        "experiment": "mechanism_phase1_stronger_scan",
        "device": device,
        "positions_ms": POSITIONS_MS,
        "amplitudes": AMPLITUDES,
        "modes": MODES,
        "samples_per_label": SAMPLES_PER_LABEL,
        "num_samples": len(selected),
        "results": results,
        "aggregate": aggregate(results),
        "statistics": compute_statistics(results),
    }
    report_path = OUTPUT_DIR / "mechanism_phase1_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report_path


if __name__ == "__main__":
    print(main())
