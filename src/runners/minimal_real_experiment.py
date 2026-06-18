"""Minimal real experiment on ASVspoof2019 LA audio for a course-project report.

This path intentionally avoids the blocked Fake-Mamba runtime dependencies on
Windows while still using the real dataset and producing genuine, reproducible
results: spectrograms, perturbation sensitivity summaries, and state-trajectory
visualizations computed from actual audio features.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Tuple

import librosa
import numpy as np
from sklearn.decomposition import PCA

from src.analysis.mi_perturbation import PerturbationSpec, compare_logits, inject_local_artifact
from src.analysis.mi_visualization import plot_spectrogram_with_signal, plot_state_trajectory_pca


DATASET_ROOT = Path("dataset/eval/LA/LA")
PROTOCOL_DIR = DATASET_ROOT / "ASVspoof2019_LA_cm_protocols"
DEV_PROTOCOL = PROTOCOL_DIR / "ASVspoof2019.LA.cm.dev.trl.txt"
DEV_AUDIO_DIR = DATASET_ROOT / "ASVspoof2019_LA_dev" / "flac"



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a minimal real LA experiment")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/minimal_real_experiment"))
    parser.add_argument("--num-bonafide", type=int, default=3)
    parser.add_argument("--num-spoof", type=int, default=3)
    parser.add_argument("--sample-rate", type=int, default=16000)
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



def compute_frame_signal(audio: np.ndarray, perturbed: np.ndarray, hop: int = 160) -> np.ndarray:
    diff = np.abs(perturbed - audio)
    usable = len(diff) - (len(diff) % hop)
    if usable <= 0:
        return np.array([0.0], dtype=np.float32)
    return diff[:usable].reshape(-1, hop).mean(axis=1)



def extract_feature_sequence(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    mfcc = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=13, hop_length=160, n_fft=512)
    delta = librosa.feature.delta(mfcc)
    delta2 = librosa.feature.delta(mfcc, order=2)
    features = np.concatenate([mfcc, delta, delta2], axis=0).T
    return features.astype(np.float32)



def simple_score(features: np.ndarray) -> np.ndarray:
    energy = np.mean(np.abs(features), axis=0)
    score_real = float(np.mean(energy[: len(energy) // 2]))
    score_fake = float(np.mean(energy[len(energy) // 2 :]))
    return np.array([score_real, score_fake], dtype=np.float32)



def summarize_state_shift(original: np.ndarray, perturbed: np.ndarray) -> dict:
    min_len = min(len(original), len(perturbed))
    if min_len == 0:
        return {"mean_l2_per_frame": 0.0, "max_l2_per_frame": 0.0}
    delta = perturbed[:min_len] - original[:min_len]
    norms = np.linalg.norm(delta, axis=1)
    return {
        "mean_l2_per_frame": float(np.mean(norms)),
        "max_l2_per_frame": float(np.max(norms)),
    }



def run() -> Path:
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

    sample_reports = []
    aggregate = {"bonafide": [], "spoof": []}

    for utt_id, label in selected:
        audio_path = DEV_AUDIO_DIR / f"{utt_id}.flac"
        audio, sr = librosa.load(str(audio_path), sr=args.sample_rate)
        perturbed = inject_local_artifact(audio, sr, perturb_spec)

        original_features = extract_feature_sequence(audio, sr)
        perturbed_features = extract_feature_sequence(perturbed, sr)

        original_logits = simple_score(original_features)
        perturbed_logits = simple_score(perturbed_features)
        logit_delta = compare_logits(original_logits, perturbed_logits)
        state_shift = summarize_state_shift(original_features, perturbed_features)

        frame_signal = compute_frame_signal(audio, perturbed)
        spectrogram_path = plot_spectrogram_with_signal(
            perturbed,
            sr,
            frame_signal,
            args.output_dir / f"{utt_id}_spectrogram_overlay.png",
            title=f"{utt_id} ({label}) local perturbation overlay",
            signal_label="Perturbation energy",
        )
        pca_path = plot_state_trajectory_pca(
            perturbed_features,
            args.output_dir / f"{utt_id}_state_pca.png",
            title=f"{utt_id} ({label}) MFCC-state PCA",
        )

        report = {
            "utt_id": utt_id,
            "label": label,
            "audio_path": str(audio_path),
            "sample_rate": sr,
            "original_logits": original_logits.tolist(),
            "perturbed_logits": perturbed_logits.tolist(),
            "logit_delta": logit_delta,
            "state_shift": state_shift,
            "artifacts": {
                "spectrogram_overlay": str(spectrogram_path),
                "state_pca": str(pca_path),
            },
        }
        sample_reports.append(report)
        aggregate[label].append(report)

    summary = {
        "experiment": "minimal_real_la_audio_feature_study",
        "dataset_root": str(DATASET_ROOT),
        "protocol": str(DEV_PROTOCOL),
        "audio_dir": str(DEV_AUDIO_DIR),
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
        if not items:
            continue
        summary["aggregate"][label] = {
            "mean_logit_l2_delta": float(np.mean([x["logit_delta"]["l2_delta"] for x in items])),
            "mean_state_l2_per_frame": float(np.mean([x["state_shift"]["mean_l2_per_frame"] for x in items])),
            "max_state_l2_per_frame": float(np.max([x["state_shift"]["max_l2_per_frame"] for x in items])),
        }

    summary_path = args.output_dir / "minimal_real_experiment_report.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary_path


if __name__ == "__main__":
    print(run())
