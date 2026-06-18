"""Generate stronger phase-one figures from the completed larger mechanism scan."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
REPORT_PATH = ROOT / "artifacts" / "mechanism_phase1" / "mechanism_phase1_report.json"
FIG_DIR = ROOT / "artifacts" / "mechanism_phase1" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)



def load_report():
    return json.loads(REPORT_PATH.read_text(encoding="utf-8"))



def plot_mode_comparison_bars(report):
    labels = ["bonafide", "spoof"]
    modes = report["modes"]
    fig, axes = plt.subplots(1, len(modes), figsize=(15, 4), sharey=True)
    if len(modes) == 1:
        axes = [axes]
    for ax, mode in zip(axes, modes):
        fake_vals = [report["statistics"][label][mode]["fakemamba_mean"] for label in labels]
        trans_vals = [report["statistics"][label][mode]["transformer_mean"] for label in labels]
        x = np.arange(len(labels))
        width = 0.35
        ax.bar(x - width / 2, fake_vals, width, label="Fake-Mamba")
        ax.bar(x + width / 2, trans_vals, width, label="Transformer")
        ax.set_xticks(x, labels)
        ax.set_title(mode)
        ax.grid(True, axis="y", alpha=0.3)
    axes[0].set_ylabel("Mean logit L2 delta")
    axes[-1].legend(loc="upper right")
    fig.tight_layout()
    path = FIG_DIR / "mode_comparison_bars.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path



def _heat_matrix(report, model_name, label, mode):
    positions = report["positions_ms"]
    amplitudes = report["amplitudes"]
    matrix = np.zeros((len(amplitudes), len(positions)), dtype=np.float32)
    for i, amp in enumerate(amplitudes):
        for j, pos in enumerate(positions):
            key = f"pos_{int(pos)}ms_amp_{amp:.2f}"
            matrix[i, j] = report["aggregate"][model_name][label][mode][key]["mean_logit_l2_delta"]
    return matrix



def plot_mode_heatmaps(report):
    for mode in report["modes"]:
        fig, axes = plt.subplots(2, 2, figsize=(12, 9))
        configs = [
            ("fakemamba", "bonafide"),
            ("fakemamba", "spoof"),
            ("transformer", "bonafide"),
            ("transformer", "spoof"),
        ]
        for ax, (model_name, label) in zip(axes.ravel(), configs):
            matrix = _heat_matrix(report, model_name, label, mode)
            im = ax.imshow(matrix, cmap="magma", aspect="auto")
            ax.set_xticks(range(len(report["positions_ms"])), [str(int(p)) for p in report["positions_ms"]])
            ax.set_yticks(range(len(report["amplitudes"])), [f"{a:.2f}" for a in report["amplitudes"]])
            ax.set_title(f"{model_name} / {label}")
            ax.set_xlabel("position (ms)")
            ax.set_ylabel("amplitude")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.suptitle(f"{mode} perturbation heatmaps", fontsize=14)
        fig.tight_layout(rect=[0, 0, 1, 0.97])
        path = FIG_DIR / f"heatmap_{mode}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)



def plot_statistics_errorbars(report):
    labels = ["bonafide", "spoof"]
    modes = report["modes"]
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(modes))
    width = 0.18
    offsets = [-1.5, -0.5, 0.5, 1.5]
    series = [
        ("Fake-Mamba / bonafide", "fakemamba", "bonafide"),
        ("Transformer / bonafide", "transformer", "bonafide"),
        ("Fake-Mamba / spoof", "fakemamba", "spoof"),
        ("Transformer / spoof", "transformer", "spoof"),
    ]
    for offset, (title, model_name, label) in zip(offsets, series):
        means = []
        lows = []
        highs = []
        for mode in modes:
            stats = report["statistics"][label][mode]
            if model_name == "fakemamba":
                mean = stats["fakemamba_mean"]
                ci = stats["fakemamba_ci95"]
            else:
                mean = stats["transformer_mean"]
                ci = stats["transformer_ci95"]
            means.append(mean)
            lows.append(mean - ci[0])
            highs.append(ci[1] - mean)
        ax.bar(x + width * offset, means, width, label=title)
        ax.errorbar(x + width * offset, means, yerr=[lows, highs], fmt="none", ecolor="black", capsize=3)
    ax.set_xticks(x, modes)
    ax.set_ylabel("Mean logit L2 delta")
    ax.set_title("Phase-one statistics with 95% bootstrap confidence intervals")
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    path = FIG_DIR / "statistics_errorbars.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path



def plot_effect_sizes(report):
    modes = report["modes"]
    bonafide = [report["statistics"]["bonafide"][m]["cohen_d"] for m in modes]
    spoof = [report["statistics"]["spoof"][m]["cohen_d"] for m in modes]
    x = np.arange(len(modes))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - width / 2, bonafide, width, label="bonafide")
    ax.bar(x + width / 2, spoof, width, label="spoof")
    ax.set_xticks(x, modes)
    ax.set_ylabel("Cohen's d (Fake-Mamba - Transformer)")
    ax.set_title("Effect sizes by perturbation family")
    ax.axhline(0.0, color="black", linewidth=1)
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    path = FIG_DIR / "effect_sizes.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path



def plot_delta_change_bar(report):
    fake_entries = [r for r in report["results"] if r["model"] == "fakemamba" and r["label"] == "bonafide" and r["mode"] == "gaussian" and r["position_ms"] == 320.0 and r["amplitude"] == 0.08]
    if not fake_entries:
        return None
    sample = fake_entries[0]
    keys = ["delta", "B", "C"]
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    for ax, key in zip(axes, keys):
        orig = sample["original_mamba_core"][key]["abs_mean"]
        pert = sample["perturbed_mamba_core"][key]["abs_mean"]
        ax.bar(["clean", "perturbed"], [orig, pert], color=["steelblue", "crimson"])
        ax.set_title(f"{key} abs mean")
        ax.set_ylabel("abs mean")
    axes[-1].set_xlabel("Condition")
    fig.tight_layout()
    path = FIG_DIR / "delta_bc_reference_bar.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path



def main():
    report = load_report()
    outputs = {
        "mode_bars": str(plot_mode_comparison_bars(report)),
        "stats_errorbars": str(plot_statistics_errorbars(report)),
        "effect_sizes": str(plot_effect_sizes(report)),
    }
    plot_mode_heatmaps(report)
    ref = plot_delta_change_bar(report)
    if ref is not None:
        outputs["delta_bc_reference"] = str(ref)
    out_path = FIG_DIR / "phase1_figure_index.json"
    out_path.write_text(json.dumps(outputs, indent=2), encoding="utf-8")
    print(out_path)


if __name__ == "__main__":
    main()
