"""Real XLS-R + Transformer fallback experiment on ASVspoof2019 LA audio.

This script uses the actual upstream XLS-R front-end and the repository's
Transformer baseline, which is currently the highest-fidelity executable path on
this Windows machine while `mamba_ssm` remains unavailable.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Tuple

import librosa
import numpy as np

from src.analysis.mi_artifacts import save_store_summary
from src.analysis.mi_hooks import ActivationStore, instrument_model
from src.analysis.mi_perturbation import PerturbationSpec, compare_logits, inject_local_artifact
from src.analysis.mi_visualization import plot_spectrogram_with_signal, plot_state_trajectory_pca


DATASET_ROOT = Path("dataset/eval/LA/LA")
PROTOCOL_DIR = DATASET_ROOT / "ASVspoof2019_LA_cm_protocols"
DEV_PROTOCOL = PROTOCOL_DIR / "ASVspoof2019.LA.cm.dev.trl.txt"
DEV_AUDIO_DIR = DATASET_ROOT / "ASVspoof2019_LA_dev" / "flac"
XLSR_PATH = Path("xlsr2_300m.pt").resolve()
CITE_DIR = Path("cite/Fake-Mamba").resolve()



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a real Transformer fallback experiment")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/transformer_real_run"))
    parser.add_argument("--num-bonafide", type=int, default=2)
    parser.add_argument("--num-spoof", type=int, default=2)
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--perturb-start-ms", type=float, default=420.0)
    parser.add_argument("--perturb-duration-ms", type=float, default=20.0)
    parser.add_argument("--perturb-amplitude", type=float, default=0.08)
    parser.add_argument("--perturb-mode", choices=["gaussian", "sine_blip"], default="sine_blip")
    return parser.parse_args()



def load_protocol_rows(protocol_path: Path) -> List[Tuple[str, str]]:
    rows: List[Tuple[str, str]] = []
    with protocol_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            utt_id = parts[1]
            label = parts[-1]
            rows.append((utt_id, label))
    return rows



def pick_samples(rows: List[Tuple[str, str]], num_bonafide: int, num_spoof: int) -> List[Tuple[str, str]]:
    bonafide = [row for row in rows if row[1] == "bonafide"][:num_bonafide]
    spoof = [row for row in rows if row[1] == "spoof"][:num_spoof]
    return bonafide + spoof



def frame_signal(audio: np.ndarray, perturbed: np.ndarray, hop: int = 160) -> np.ndarray:
    diff = np.abs(perturbed - audio)
    usable = len(diff) - (len(diff) % hop)
    if usable <= 0:
        return np.array([0.0], dtype=np.float32)
    return diff[:usable].reshape(-1, hop).mean(axis=1)



def tensorize(audio: np.ndarray, torch, device: str):
    return torch.tensor(audio, dtype=torch.float32).unsqueeze(0).to(device)



def latest_sequence_from_store(store: ActivationStore) -> np.ndarray | None:
    for record in reversed(store.records):
        for key in ["output", "attention_out", "projected"]:
            value = record.tensors.get(key)
            if value is not None and getattr(value, "ndim", 0) == 3:
                return value.numpy()[0]
    return None



def build_model(torch):
    sys.path.insert(0, str(CITE_DIR))
    from model import XLSR_Transformer  # type: ignore
    from types import SimpleNamespace

    args = SimpleNamespace(
        emb_size=144,
        heads=4,
        kernel_size=31,
        num_encoders=7,
        FT_W2V=True,
        seed=1234,
        xlsr_path=str(XLSR_PATH),
    )
    model = XLSR_Transformer(args, "cpu")
    return model



def run() -> Path:
    import torch

    if not XLSR_PATH.exists():
        raise FileNotFoundError(f"Missing XLS-R checkpoint: {XLSR_PATH}")

    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows = load_protocol_rows(DEV_PROTOCOL)
    selected = pick_samples(rows, args.num_bonafide, args.num_spoof)
    perturb_spec = PerturbationSpec(
        start_ms=args.perturb_start_ms,
        duration_ms=args.perturb_duration_ms,
        amplitude=args.perturb_amplitude,
        mode=args.perturb_mode,
    )

    model = build_model(torch).to(args.device)
    model.eval()

    sample_reports = []
    aggregate = {"bonafide": [], "spoof": []}

    for utt_id, label in selected:
        audio_path = DEV_AUDIO_DIR / f"{utt_id}.flac"
        audio, sr = librosa.load(str(audio_path), sr=args.sample_rate)
        perturbed = inject_local_artifact(audio, sr, perturb_spec)

        original_store = ActivationStore()
        perturbed_store = ActivationStore()

        with instrument_model(model, original_store):
            with torch.no_grad():
                original_logits = model(tensorize(audio, torch, args.device)).detach().cpu().numpy()[0]
        with instrument_model(model, perturbed_store):
            with torch.no_grad():
                perturbed_logits = model(tensorize(perturbed, torch, args.device)).detach().cpu().numpy()[0]

        original_hook_path = save_store_summary(original_store, args.output_dir / f"{utt_id}_original_hooks.json")
        perturbed_hook_path = save_store_summary(perturbed_store, args.output_dir / f"{utt_id}_perturbed_hooks.json")

        sequence = latest_sequence_from_store(perturbed_store)
        state_plot = None
        if sequence is not None:
            state_plot = plot_state_trajectory_pca(
                sequence,
                args.output_dir / f"{utt_id}_transformer_state_pca.png",
                title=f"{utt_id} ({label}) Transformer state PCA",
            )

        spec_plot = plot_spectrogram_with_signal(
            perturbed,
            sr,
            frame_signal(audio, perturbed),
            args.output_dir / f"{utt_id}_transformer_spectrogram_overlay.png",
            title=f"{utt_id} ({label}) Transformer perturbation overlay",
            signal_label="Perturbation energy",
        )

        report = {
            "utt_id": utt_id,
            "label": label,
            "audio_path": str(audio_path),
            "sample_rate": sr,
            "original_logits": original_logits.tolist(),
            "perturbed_logits": perturbed_logits.tolist(),
            "logit_delta": compare_logits(original_logits, perturbed_logits),
            "artifacts": {
                "original_hooks": str(original_hook_path),
                "perturbed_hooks": str(perturbed_hook_path),
                "spectrogram_overlay": str(spec_plot),
                "state_pca": str(state_plot) if state_plot else None,
            },
        }
        sample_reports.append(report)
        aggregate[label].append(report)

    summary = {
        "experiment": "xlsr_transformer_real_audio_fallback",
        "model_runtime": "XLSR_Transformer",
        "dataset_root": str(DATASET_ROOT),
        "protocol": str(DEV_PROTOCOL),
        "audio_dir": str(DEV_AUDIO_DIR),
        "xlsr_path": str(XLSR_PATH),
        "perturbation": {
            "start_ms": args.perturb_start_ms,
            "duration_ms": args.perturb_duration_ms,
            "amplitude": args.perturb_amplitude,
            "mode": args.perturb_mode,
        },
        "num_samples": len(sample_reports),
        "samples": sample_reports,
        "aggregate": {},
    }

    for label, items in aggregate.items():
        if items:
            summary["aggregate"][label] = {
                "mean_logit_l2_delta": float(np.mean([x["logit_delta"]["l2_delta"] for x in items])),
                "max_logit_l2_delta": float(np.max([x["logit_delta"]["l2_delta"] for x in items])),
            }

    summary_path = args.output_dir / "transformer_real_run_report.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary_path


if __name__ == "__main__":
    print(run())
