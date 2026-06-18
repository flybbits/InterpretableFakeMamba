"""Deeper three-model mechanism scan using trained frozen-XLSR weights.

This runner extends the earlier eval-based three-model mechanism comparison with:
- 50 matched samples per class
- multiple perturbation families
- multiple positions and amplitudes
- per-model aggregate statistics for downstream visualization

Models:
- Fake-Mamba / PN-BiMamba
- Plain Mamba
- Transformer
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Tuple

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
from src.runners.train_mamba_plain_local import Plain_Mamba_Model
from model import Fake_Mamba, XLSR_Transformer  # type: ignore


DATASET_ROOT = ROOT / "dataset" / "eval" / "LA" / "LA"
PROTOCOL_DIR = DATASET_ROOT / "ASVspoof2019_LA_cm_protocols"
EVAL_PROTOCOL = PROTOCOL_DIR / "ASVspoof2019.LA.cm.eval.trl.txt"
EVAL_AUDIO_DIR = DATASET_ROOT / "ASVspoof2019_LA_eval" / "flac"
OUTPUT_DIR = ROOT / "artifacts" / "three_model_mechanism_deep"
CHECKPOINTS = {
    "fakemamba": ROOT / "artifacts" / "training_runs" / "fakemamba_la" / "best.pth",
    "plain_mamba": ROOT / "artifacts" / "training_runs" / "mamba_plain_la" / "best.pth",
    "transformer": ROOT / "artifacts" / "training_runs" / "transformer_la" / "best.pth",
}
POSITIONS_MS = [120.0, 320.0, 520.0, 720.0]
AMPLITUDES = [0.02, 0.08, 0.16]
MODES = ["sine_blip", "gaussian", "dropout", "gain_boost"]
SAMPLES_PER_LABEL = 50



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
        raise ValueError(mode)
    return output



def latest_sequence_from_store(store: ActivationStore) -> np.ndarray | None:
    for record in reversed(store.records):
        for key in ["mamba_merged", "output", "attention_out", "projected"]:
            value = record.tensors.get(key)
            if value is not None and getattr(value, "ndim", 0) == 3:
                return value.numpy()[0]
    return None



def summarize_records(store: ActivationStore) -> Dict[str, dict]:
    layerwise = {}
    for record in store.records:
        if record.record_type == "mamba_core":
            entry = {"module_name": record.module_name, "record_type": record.record_type}
            for key in ["delta", "B", "C", "A"]:
                value = record.tensors.get(key)
                if value is not None:
                    arr = value.float()
                    entry[key] = {
                        "shape": list(value.shape),
                        "mean": float(arr.mean().item()),
                        "std": float(arr.std().item()) if arr.numel() > 1 else 0.0,
                        "abs_mean": float(arr.abs().mean().item()),
                        "abs_max": float(arr.abs().max().item()),
                    }
            layerwise[record.module_name] = entry
        elif record.record_type == "transformer_block":
            entry = {"module_name": record.module_name, "record_type": record.record_type}
            for key in ["attention_out", "output"]:
                value = record.tensors.get(key)
                if value is not None:
                    arr = value.float()
                    entry[key] = {
                        "shape": list(value.shape),
                        "mean": float(arr.mean().item()),
                        "std": float(arr.std().item()) if arr.numel() > 1 else 0.0,
                        "abs_mean": float(arr.abs().mean().item()),
                        "abs_max": float(arr.abs().max().item()),
                    }
            layerwise[record.module_name] = entry
    return layerwise



def layerwise_abs_delta(original: Dict[str, dict], perturbed: Dict[str, dict]) -> Dict[str, dict]:
    out = {}
    for layer_name in original.keys() & perturbed.keys():
        out[layer_name] = {}
        for key in original[layer_name].keys():
            if key in {"module_name", "record_type"}:
                continue
            if key in perturbed[layer_name]:
                o = original[layer_name][key]
                p = perturbed[layer_name][key]
                out[layer_name][key] = {
                    "abs_mean_delta": abs(p["abs_mean"] - o["abs_mean"]),
                    "mean_delta": p["mean"] - o["mean"],
                }
    return out



def build_args(paths) -> SimpleNamespace:
    return SimpleNamespace(
        track="LA",
        loss="WCE",
        lr=1e-6,
        emb_size=144,
        heads=4,
        kernel_size=31,
        num_encoders=7,
        FT_W2V=False,
        freeze_ssl=True,
        seed=1234,
        xlsr_path=str(paths.pretrained_xlsr_path),
    )



def build_models(device: str):
    paths = get_research_paths()
    args = build_args(paths)
    models = {
        "fakemamba": Fake_Mamba(args, device).to(device).eval(),
        "plain_mamba": Plain_Mamba_Model(args, device).to(device).eval(),
        "transformer": XLSR_Transformer(args, device).to(device).eval(),
    }
    for model_name, model in models.items():
        ckpt = CHECKPOINTS[model_name]
        if not ckpt.exists():
            raise FileNotFoundError(f"Missing checkpoint for {model_name}: {ckpt}")
        model.load_state_dict(torch.load(ckpt, map_location=device))
        for param in model.ssl_model.parameters():
            param.requires_grad = False
    return models



def run_model(model_name: str, model, audio: np.ndarray, perturbed: np.ndarray, device: str):
    original_store = ActivationStore()
    perturbed_store = ActivationStore()
    with instrument_model(model, original_store):
        with torch.no_grad():
            original_logits = model(tensorize(audio, device)).detach().cpu().numpy()[0]
    with instrument_model(model, perturbed_store):
        with torch.no_grad():
            perturbed_logits = model(tensorize(perturbed, device)).detach().cpu().numpy()[0]
    return {
        "original_logits": original_logits.tolist(),
        "perturbed_logits": perturbed_logits.tolist(),
        "logit_delta": compare_logits(original_logits, perturbed_logits),
        "original_layerwise": summarize_records(original_store),
        "perturbed_layerwise": summarize_records(perturbed_store),
        "layerwise_deltas": layerwise_abs_delta(summarize_records(original_store), summarize_records(perturbed_store)),
    }



def aggregate(results: List[dict]) -> dict:
    summary = {}
    for model_name in sorted({r["model"] for r in results}):
        summary[model_name] = {}
        for label in ["bonafide", "spoof"]:
            subset = [r for r in results if r["model"] == model_name and r["label"] == label]
            summary[model_name][label] = {}
            for mode in MODES:
                summary[model_name][label][mode] = {}
                for pos in POSITIONS_MS:
                    for amp in AMPLITUDES:
                        cell = [r for r in subset if r["mode"] == mode and r["position_ms"] == pos and r["amplitude"] == amp]
                        if cell:
                            key = f"pos_{int(pos)}ms_amp_{amp:.2f}"
                            summary[model_name][label][mode][key] = {
                                "mean_logit_l2_delta": float(np.mean([x["logit_delta"]["l2_delta"] for x in cell])),
                                "max_logit_l2_delta": float(np.max([x["logit_delta"]["l2_delta"] for x in cell])),
                            }
    return summary



def main() -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = load_protocol_rows(EVAL_PROTOCOL)
    selected = pick_samples(rows, per_label=SAMPLES_PER_LABEL)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    models = build_models(device)

    results = []
    for utt_id, label in selected:
        audio_path = EVAL_AUDIO_DIR / f"{utt_id}.flac"
        audio, sr = read_audio(audio_path)
        for mode in MODES:
            for pos in POSITIONS_MS:
                for amp in AMPLITUDES:
                    perturbed = custom_perturb(audio, sr, pos, 20.0, amp, mode)
                    for model_name, model in models.items():
                        payload = run_model(model_name, model, audio, perturbed, device)
                        payload.update({
                            "model": model_name,
                            "label": label,
                            "utt_id": utt_id,
                            "audio_path": str(audio_path),
                            "position_ms": pos,
                            "amplitude": amp,
                            "mode": mode,
                        })
                        results.append(payload)

    report = {
        "experiment": "three_model_mechanism_frozen_xlsr_deep_eval",
        "device": device,
        "checkpoints": {k: str(v) for k, v in CHECKPOINTS.items()},
        "dataset_root": str(DATASET_ROOT),
        "protocol": str(EVAL_PROTOCOL),
        "audio_dir": str(EVAL_AUDIO_DIR),
        "xlsr_path": str(get_research_paths().pretrained_xlsr_path),
        "freeze_ssl": True,
        "samples_per_label": SAMPLES_PER_LABEL,
        "positions_ms": POSITIONS_MS,
        "amplitudes": AMPLITUDES,
        "modes": MODES,
        "models": aggregate(results),
        "results": results,
    }
    report_path = OUTPUT_DIR / "three_model_mechanism_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(report_path)
    return report_path


if __name__ == "__main__":
    main()
