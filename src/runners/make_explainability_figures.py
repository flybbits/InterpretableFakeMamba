"""Generate presentation-ready explainability figures from existing three-model mechanism artifacts.

This script focuses on two goals:
1. a compact performance + mechanism overview figure
2. a sample-level explainability panel that aligns spectrogram perturbations with
   layerwise model responses for Fake-Mamba / Plain Mamba / Transformer
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Iterable, List, Tuple

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch
from scipy.signal import stft

ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT / "src"
CITE_DIR = ROOT / "cite" / "Fake-Mamba"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(CITE_DIR) not in sys.path:
    sys.path.insert(0, str(CITE_DIR))

from model import Fake_Mamba, XLSR_Transformer  # type: ignore
from src.analysis.mi_hooks import ActivationStore, instrument_model
from src.analysis.mi_perturbation import PerturbationSpec, inject_local_artifact
from src.config.research_config import get_research_paths
from src.runners.train_mamba_plain_local import Plain_Mamba_Model


FIG_DIR = ROOT / "artifacts" / "explainability_figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

EER_REPORT = ROOT / "artifacts" / "three_model_eval" / "LA" / "three_model_eer_report.json"
MECH_REPORT = ROOT / "artifacts" / "three_model_mechanism" / "three_model_mechanism_report.json"
CHECKPOINTS = {
    "fakemamba": ROOT / "artifacts" / "training_runs" / "fakemamba_la" / "best.pth",
    "plain_mamba": ROOT / "artifacts" / "training_runs" / "mamba_plain_la" / "best.pth",
    "transformer": ROOT / "artifacts" / "training_runs" / "transformer_la" / "best.pth",
}
MODEL_LABELS = {
    "fakemamba": "Fake-Mamba",
    "plain_mamba": "Plain Mamba",
    "transformer": "Transformer",
}
MODEL_COLORS = {
    "fakemamba": "#d62728",
    "plain_mamba": "#1f77b4",
    "transformer": "#2ca02c",
}
ACOUSTIC_FEATURE_LABELS = {
    "sine_blip": "narrow-window impulse / local energy spike",
    "gaussian": "local broadband noise",
    "dropout": "short-time energy drop / local hole",
    "gain_boost": "local energy boost",
    "band_noise_high": "high-frequency local noise",
    "band_noise_mid": "mid-frequency local noise",
    "band_notch_high": "high-frequency energy notch",
}
DEFAULT_SIGNAL_BY_MODEL = {
    "fakemamba": ["delta", "output"],
    "plain_mamba": ["delta", "output"],
    "transformer": ["attention_out", "output"],
}


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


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


def read_audio(audio_path: Path) -> tuple[np.ndarray, int]:
    audio, sr = sf.read(str(audio_path), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != 16000:
        raise RuntimeError(f"Expected 16000 Hz audio, got {sr} for {audio_path}")
    return audio, sr


def tensorize(audio: np.ndarray, device: str):
    return torch.tensor(audio, dtype=torch.float32).unsqueeze(0).to(device)


def run_with_hooks(model, audio: np.ndarray, device: str):
    store = ActivationStore()
    with instrument_model(model, store):
        with torch.no_grad():
            logits = model(tensorize(audio, device)).detach().cpu().numpy()[0]
    return logits, store


def to_spectrogram(audio: np.ndarray, sample_rate: int):
    hop_length = 160
    freqs, times, spec_complex = stft(audio, fs=sample_rate, nperseg=512, noverlap=512 - hop_length)
    magnitude = np.abs(spec_complex)
    spec = 20.0 * np.log10(np.maximum(magnitude, 1e-8))
    return freqs, times, spec


def aggregate_record_tensor(value: torch.Tensor) -> np.ndarray | None:
    arr = value.detach().cpu().float().numpy()
    if arr.ndim != 3:
        return None
    if arr.shape[0] != 1:
        return None
    arr = arr[0]
    if arr.shape[0] <= arr.shape[1]:
        return np.mean(np.abs(arr), axis=0)
    return np.linalg.norm(arr, axis=1)


def collect_layer_signals(store: ActivationStore, candidate_keys: Iterable[str]) -> Dict[str, Dict[str, np.ndarray]]:
    results: Dict[str, Dict[str, np.ndarray]] = {}
    for record in store.records:
        per_record = {}
        for key in candidate_keys:
            value = record.tensors.get(key)
            if value is None:
                continue
            reduced = aggregate_record_tensor(value)
            if reduced is not None:
                per_record[key] = reduced
        if per_record:
            results[record.module_name] = per_record
    return results


def choose_best_layer(clean_signals: Dict[str, Dict[str, np.ndarray]], pert_signals: Dict[str, Dict[str, np.ndarray]], candidate_keys: Iterable[str]):
    best = None
    for layer_name in sorted(clean_signals.keys() & pert_signals.keys()):
        for key in candidate_keys:
            clean = clean_signals[layer_name].get(key)
            pert = pert_signals[layer_name].get(key)
            if clean is None or pert is None:
                continue
            length = min(len(clean), len(pert))
            if length <= 1:
                continue
            score = float(np.mean(np.abs(pert[:length] - clean[:length])))
            if best is None or score > best["score"]:
                best = {
                    "layer_name": layer_name,
                    "signal_key": key,
                    "score": score,
                    "clean": clean[:length],
                    "perturbed": pert[:length],
                }
    if best is None:
        raise RuntimeError("Unable to choose a best layer from hook signals")
    return best


def select_representative_sample(report: dict) -> dict:
    samples = report["models"]["fakemamba"]["samples"]
    bonafide = [s for s in samples if s["label"] == "bonafide"]
    return max(bonafide, key=lambda s: s["logit_delta"]["l2_delta"])


def plot_overview(report: dict, eer_report: dict) -> Path:
    models = ["fakemamba", "plain_mamba", "transformer"]
    labels = [MODEL_LABELS[m] for m in models]
    eers = [float(eer_report["models"][m]["eval_eer"]) * 100.0 for m in models]
    bona = [float(report["models"][m]["aggregate"]["bonafide"]["mean_logit_l2_delta"]) for m in models]
    spoof = [float(report["models"][m]["aggregate"]["spoof"]["mean_logit_l2_delta"]) for m in models]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    x = np.arange(len(models))
    bars = axes[0].bar(x, eers, color=[MODEL_COLORS[m] for m in models], alpha=0.85)
    axes[0].set_xticks(x, labels)
    axes[0].set_ylabel("Eval EER (%)")
    axes[0].set_title("Performance comparison on ASVspoof2019 LA eval")
    axes[0].grid(True, axis="y", alpha=0.25)
    for bar, value in zip(bars, eers):
        axes[0].text(bar.get_x() + bar.get_width() / 2, value, f"{value:.3f}", ha="center", va="bottom", fontsize=9)

    width = 0.34
    axes[1].bar(x - width / 2, bona, width, label="Bonafide", color="#9467bd")
    axes[1].bar(x + width / 2, spoof, width, label="Spoof", color="#8c564b")
    axes[1].set_xticks(x, labels)
    axes[1].set_ylabel("Mean logit L2 delta")
    axes[1].set_title("Mechanism sensitivity summary on the same eval set")
    axes[1].grid(True, axis="y", alpha=0.25)
    axes[1].legend()

    fig.tight_layout()
    path = FIG_DIR / "performance_mechanism_overview.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def plot_response_panel(
    utt_id: str,
    label: str,
    clean_audio: np.ndarray,
    pert_audio: np.ndarray,
    sample_rate: int,
    start_ms: float,
    duration_ms: float,
    acoustic_feature_label: str,
    responses: Dict[str, dict],
) -> Path:
    freqs, times, clean_spec = to_spectrogram(clean_audio, sample_rate)
    _, _, pert_spec = to_spectrogram(pert_audio, sample_rate)
    diff_spec = pert_spec - clean_spec
    start_s = start_ms / 1000.0
    end_s = (start_ms + duration_ms) / 1000.0

    fig = plt.figure(figsize=(14, 13))
    gs = gridspec.GridSpec(5, 1, height_ratios=[1.15, 1.0, 1.0, 1.0, 1.0], hspace=0.42)

    ax0 = fig.add_subplot(gs[0])
    im0 = ax0.imshow(
        clean_spec,
        origin="lower",
        aspect="auto",
        extent=[times[0] if len(times) else 0.0, times[-1] if len(times) else 0.0, freqs[0] if len(freqs) else 0.0, freqs[-1] if len(freqs) else 0.0],
        cmap="magma",
    )
    ax0.axvspan(start_s, end_s, color="cyan", alpha=0.18, label="Perturbation window")
    ax0.set_title(f"Representative sample {utt_id} ({label}): clean spectrogram with perturbation window")
    ax0.set_ylabel("Frequency (Hz)")
    ax0.legend(loc="upper right")
    ax0.text(
        0.01,
        0.96,
        f"Acoustic cue: {acoustic_feature_label}\nSuspicious window: {start_ms:.0f}-{start_ms + duration_ms:.0f} ms",
        transform=ax0.transAxes,
        va="top",
        ha="left",
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.75),
    )
    fig.colorbar(im0, ax=ax0, fraction=0.02, pad=0.01, label="dB")

    ax1 = fig.add_subplot(gs[1])
    vmax = float(np.max(np.abs(diff_spec))) if diff_spec.size else 1.0
    im1 = ax1.imshow(
        diff_spec,
        origin="lower",
        aspect="auto",
        extent=[times[0] if len(times) else 0.0, times[-1] if len(times) else 0.0, freqs[0] if len(freqs) else 0.0, freqs[-1] if len(freqs) else 0.0],
        cmap="coolwarm",
        vmin=-vmax,
        vmax=vmax,
    )
    ax1.axvspan(start_s, end_s, color="black", alpha=0.10)
    ax1.set_title("Perturbed - clean spectrogram: the local suspicious acoustic cue is concentrated in this time-frequency region")
    ax1.set_ylabel("Frequency (Hz)")
    fig.colorbar(im1, ax=ax1, fraction=0.02, pad=0.01, label="Δ dB")

    for idx, model_name in enumerate(["fakemamba", "plain_mamba", "transformer"], start=2):
        payload = responses[model_name]
        ax = fig.add_subplot(gs[idx])
        clean = payload["clean"]
        pert = payload["perturbed"]
        diff = np.abs(pert - clean)
        t = np.linspace(0.0, len(clean_audio) / sample_rate, num=len(clean))
        ax.plot(t, clean, color="#1f77b4", linewidth=1.4, label="Clean response")
        ax.plot(t, pert, color="#d62728", linewidth=1.4, label="Perturbed response")
        ax.plot(t, diff, color="#2ca02c", linewidth=1.2, linestyle="--", label="|Δ response|")
        ax.axvspan(start_s, end_s, color="grey", alpha=0.12)
        ax.set_ylabel("Response")
        ax.set_title(
            f"{MODEL_LABELS[model_name]} | layer: {payload['layer_name']} | signal: {payload['signal_key']} | peak≈{payload['peak_time_s'] * 1000:.0f} ms | logit Δ={payload['logit_delta']:.3f}"
        )
        ax.grid(True, alpha=0.25)
        if idx == 2:
            ax.legend(loc="upper right", ncol=3, fontsize=8)
        if idx == 4:
            ax.set_xlabel("Time (s)")

    fig.suptitle(
        "Mechanism explainability panel: which acoustic cue appears when, and which layer/signal responds to it",
        fontsize=16,
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    path = FIG_DIR / "selected_sample_response_panel.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def plot_layer_profile(responses: Dict[str, dict]) -> Path:
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    for model_name in ["fakemamba", "plain_mamba", "transformer"]:
        payload = responses[model_name]
        labels = payload["layer_labels"]
        scores = payload["layer_scores"]
        ax.plot(range(len(scores)), scores, marker="o", linewidth=2, color=MODEL_COLORS[model_name], label=f"{MODEL_LABELS[model_name]} ({payload['signal_key']})")
        ax.scatter(payload["best_index"], payload["best_score"], color=MODEL_COLORS[model_name], s=70, zorder=3)
        ax.annotate(payload["best_short_label"], (payload["best_index"], payload["best_score"]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
    ax.set_xticks(range(max(len(responses[m]["layer_labels"]) for m in responses)), range(max(len(responses[m]["layer_labels"]) for m in responses)))
    ax.set_xlabel("Layer order")
    ax.set_ylabel("Mean |perturbed - clean| response")
    ax.set_title("Layerwise response profile on the representative sample")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    path = FIG_DIR / "selected_sample_layer_profile.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def short_label(layer_name: str) -> str:
    if ".mamba_" in layer_name:
        prefix, suffix = layer_name.split(".mamba_", 1)
        return prefix.replace("encoder.layers.", "L") + ("F" if suffix.startswith("forward") else "B")
    return layer_name.replace("encoder.layers.", "L")


def main() -> Path:
    report = load_json(MECH_REPORT)
    eer_report = load_json(EER_REPORT)
    representative = select_representative_sample(report)

    utt_id = representative["utt_id"]
    label = representative["label"]
    audio_path = Path(representative["audio_path"])
    sample_rate = int(representative["sample_rate"])
    perturbation = report["perturbation"]
    start_ms = float(perturbation["start_ms"])
    duration_ms = float(perturbation["duration_ms"])
    amplitude = float(perturbation["amplitude"])
    mode = str(perturbation["mode"])

    clean_audio, sample_rate = read_audio(audio_path)
    pert_audio = inject_local_artifact(clean_audio, sample_rate, PerturbationSpec(start_ms=start_ms, duration_ms=duration_ms, amplitude=amplitude, mode=mode))

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    models = build_models(device)

    response_payloads: Dict[str, dict] = {}
    for model_name, model in models.items():
        clean_logits, clean_store = run_with_hooks(model, clean_audio, device)
        pert_logits, pert_store = run_with_hooks(model, pert_audio, device)
        clean_signals = collect_layer_signals(clean_store, DEFAULT_SIGNAL_BY_MODEL[model_name])
        pert_signals = collect_layer_signals(pert_store, DEFAULT_SIGNAL_BY_MODEL[model_name])
        if not clean_signals or not pert_signals:
            fallback_keys = ["projected", "mamba_merged", "output", "attention_out"]
            clean_signals = collect_layer_signals(clean_store, fallback_keys)
            pert_signals = collect_layer_signals(pert_store, fallback_keys)
            candidate_keys = fallback_keys
        else:
            candidate_keys = DEFAULT_SIGNAL_BY_MODEL[model_name]
        best = choose_best_layer(clean_signals, pert_signals, candidate_keys)

        layer_scores = []
        layer_labels = []
        for layer_name in sorted(clean_signals.keys() & pert_signals.keys()):
            clean = clean_signals[layer_name].get(best["signal_key"])
            pert = pert_signals[layer_name].get(best["signal_key"])
            if clean is None or pert is None:
                continue
            length = min(len(clean), len(pert))
            layer_labels.append(layer_name)
            layer_scores.append(float(np.mean(np.abs(pert[:length] - clean[:length]))))

        response_payloads[model_name] = {
            "layer_name": best["layer_name"],
            "signal_key": best["signal_key"],
            "clean": best["clean"],
            "perturbed": best["perturbed"],
            "logit_delta": float(np.linalg.norm(np.asarray(pert_logits) - np.asarray(clean_logits))),
            "layer_labels": layer_labels,
            "layer_scores": layer_scores,
            "best_index": int(np.argmax(layer_scores)),
            "best_score": float(np.max(layer_scores)),
            "best_short_label": short_label(best["layer_name"]),
            "peak_time_s": float(np.linspace(0.0, len(clean_audio) / sample_rate, num=len(best["clean"]))[int(np.argmax(np.abs(best["perturbed"] - best["clean"])))]) if len(best["clean"]) else 0.0,
        }

    acoustic_feature_label = ACOUSTIC_FEATURE_LABELS.get(mode, mode)

    outputs = {
        "performance_mechanism_overview": str(plot_overview(report, eer_report)),
        "selected_sample_response_panel": str(plot_response_panel(utt_id, label, clean_audio, pert_audio, sample_rate, start_ms, duration_ms, acoustic_feature_label, response_payloads)),
        "selected_sample_layer_profile": str(plot_layer_profile(response_payloads)),
        "selected_sample_metadata": {
            "utt_id": utt_id,
            "label": label,
            "audio_path": str(audio_path),
            "perturbation": perturbation,
            "acoustic_feature_label": acoustic_feature_label,
            "responses": {
                model_name: {
                    "layer_name": payload["layer_name"],
                    "signal_key": payload["signal_key"],
                    "logit_delta": payload["logit_delta"],
                    "peak_time_s": payload["peak_time_s"],
                }
                for model_name, payload in response_payloads.items()
            },
        },
    }
    out_path = FIG_DIR / "figure_index.json"
    out_path.write_text(json.dumps(outputs, indent=2, ensure_ascii=False), encoding="utf-8")
    print(out_path)
    return out_path


if __name__ == "__main__":
    main()
