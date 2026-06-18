"""Run the final trained-vs-trained comparison: trained Fake-Mamba vs trained Transformer.

This is the strongest currently available comparison in the local project: both
models share the same XLS-R front-end and both use locally trained checkpoints.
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

from src.analysis.mi_artifacts import save_store_summary
from src.analysis.mi_hooks import ActivationStore, instrument_model
from src.analysis.mi_perturbation import PerturbationSpec, compare_logits, inject_local_artifact
from src.analysis.mi_visualization import plot_spectrogram_with_signal, plot_state_trajectory_pca
from src.config.research_config import get_research_paths


DATASET_ROOT = ROOT / "dataset" / "eval" / "LA" / "LA"
PROTOCOL_DIR = DATASET_ROOT / "ASVspoof2019_LA_cm_protocols"
DEV_PROTOCOL = PROTOCOL_DIR / "ASVspoof2019.LA.cm.dev.trl.txt"
DEV_AUDIO_DIR = DATASET_ROOT / "ASVspoof2019_LA_dev" / "flac"
FAKEMAMBA_CKPT = ROOT / "artifacts" / "training_runs" / "fakemamba_la" / "best.pth"
TRANSFORMER_CKPT = ROOT / "artifacts" / "training_runs" / "transformer_la" / "best.pth"
OUTPUT_DIR = ROOT / "artifacts" / "trained_vs_trained_experiments"



def load_protocol_rows(protocol_path: Path) -> List[Tuple[str, str]]:
    rows: List[Tuple[str, str]] = []
    with protocol_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            rows.append((parts[1], parts[-1]))
    return rows



def pick_samples(rows: List[Tuple[str, str]], per_label: int = 8) -> List[Tuple[str, str]]:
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



def frame_signal(audio: np.ndarray, perturbed: np.ndarray, hop: int = 160) -> np.ndarray:
    diff = np.abs(perturbed - audio)
    usable = len(diff) - (len(diff) % hop)
    if usable <= 0:
        return np.array([0.0], dtype=np.float32)
    return diff[:usable].reshape(-1, hop).mean(axis=1)



def latest_sequence_from_store(store: ActivationStore) -> np.ndarray | None:
    for record in reversed(store.records):
        for key in ["mamba_merged", "output", "attention_out", "projected"]:
            value = record.tensors.get(key)
            if value is not None and getattr(value, "ndim", 0) == 3:
                return value.numpy()[0]
    return None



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

    return {
        "fakemamba_trained": fakemamba,
        "transformer_trained": transformer,
    }



def run_model(model_name: str, model, utt_id: str, label: str, audio: np.ndarray, perturbed: np.ndarray, sr: int, device: str):
    original_store = ActivationStore()
    perturbed_store = ActivationStore()

    with instrument_model(model, original_store):
        with torch.no_grad():
            original_logits = model(tensorize(audio, device)).detach().cpu().numpy()[0]
    with instrument_model(model, perturbed_store):
        with torch.no_grad():
            perturbed_logits = model(tensorize(perturbed, device)).detach().cpu().numpy()[0]

    original_hook_path = save_store_summary(original_store, OUTPUT_DIR / model_name / f"{utt_id}_original_hooks.json")
    perturbed_hook_path = save_store_summary(perturbed_store, OUTPUT_DIR / model_name / f"{utt_id}_perturbed_hooks.json")

    spectrogram_path = plot_spectrogram_with_signal(
        perturbed,
        sr,
        frame_signal(audio, perturbed),
        OUTPUT_DIR / model_name / f"{utt_id}_spectrogram_overlay.png",
        title=f"{utt_id} ({label}) {model_name} perturbation overlay",
        signal_label="Perturbation energy",
    )

    sequence = latest_sequence_from_store(perturbed_store)
    state_path = None
    if sequence is not None:
        state_path = plot_state_trajectory_pca(
            sequence,
            OUTPUT_DIR / model_name / f"{utt_id}_state_pca.png",
            title=f"{utt_id} ({label}) {model_name} state PCA",
        )

    return {
        "utt_id": utt_id,
        "label": label,
        "original_logits": original_logits.tolist(),
        "perturbed_logits": perturbed_logits.tolist(),
        "logit_delta": compare_logits(original_logits, perturbed_logits),
        "artifacts": {
            "original_hooks": str(original_hook_path),
            "perturbed_hooks": str(perturbed_hook_path),
            "spectrogram_overlay": str(spectrogram_path),
            "state_pca": str(state_path) if state_path else None,
        },
    }



def aggregate_reports(items: List[dict]) -> dict:
    result = {}
    for label in ["bonafide", "spoof"]:
        subset = [x for x in items if x["label"] == label]
        if subset:
            result[label] = {
                "mean_logit_l2_delta": float(np.mean([x["logit_delta"]["l2_delta"] for x in subset])),
                "max_logit_l2_delta": float(np.max([x["logit_delta"]["l2_delta"] for x in subset])),
            }
    return result



def main() -> Path:
    if not FAKEMAMBA_CKPT.exists():
        raise FileNotFoundError(FAKEMAMBA_CKPT)
    if not TRANSFORMER_CKPT.exists():
        raise FileNotFoundError(TRANSFORMER_CKPT)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = load_protocol_rows(DEV_PROTOCOL)
    selected = pick_samples(rows, per_label=8)
    perturb_spec = PerturbationSpec(start_ms=420.0, duration_ms=20.0, amplitude=0.08, mode="sine_blip")
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    models = build_models(device)

    combined = {
        "experiment": "trained_fakemamba_vs_trained_transformer_comparison",
        "device": device,
        "checkpoints": {
            "fakemamba": str(FAKEMAMBA_CKPT),
            "transformer": str(TRANSFORMER_CKPT),
        },
        "dataset_root": str(DATASET_ROOT),
        "protocol": str(DEV_PROTOCOL),
        "audio_dir": str(DEV_AUDIO_DIR),
        "xlsr_path": str(get_research_paths().pretrained_xlsr_path),
        "perturbation": {
            "start_ms": perturb_spec.start_ms,
            "duration_ms": perturb_spec.duration_ms,
            "amplitude": perturb_spec.amplitude,
            "mode": perturb_spec.mode,
        },
        "models": {},
    }

    for model_name, model in models.items():
        (OUTPUT_DIR / model_name).mkdir(parents=True, exist_ok=True)
        reports = []
        for utt_id, label in selected:
            audio_path = DEV_AUDIO_DIR / f"{utt_id}.flac"
            audio, sr = read_audio(audio_path)
            perturbed = inject_local_artifact(audio, sr, perturb_spec)
            report = run_model(model_name, model, utt_id, label, audio, perturbed, sr, device)
            report["audio_path"] = str(audio_path)
            report["sample_rate"] = sr
            reports.append(report)
        combined["models"][model_name] = {
            "num_samples": len(reports),
            "samples": reports,
            "aggregate": aggregate_reports(reports),
        }

    report_path = OUTPUT_DIR / "trained_vs_trained_report.json"
    report_path.write_text(json.dumps(combined, indent=2), encoding="utf-8")
    return report_path


if __name__ == "__main__":
    print(main())
