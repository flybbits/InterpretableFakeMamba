"""Generate mechanism-analysis figures from the completed delta/B/C scan.

Produces trajectory plots, position/amplitude heatmaps, model comparison bars,
and response-distribution plots for the trained Fake-Mamba vs Transformer study.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
REPORT_PATH = ROOT / "artifacts" / "mechanism_scan" / "mechanism_scan_report.json"
FIG_DIR = ROOT / "artifacts" / "mechanism_scan" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)



def load_report():
    return json.loads(REPORT_PATH.read_text(encoding="utf-8"))



def select_reference_pair(results):
    fake = next(r for r in results if r["model"] == "fakemamba" and r["label"] == "bonafide" and r["position_ms"] == 420.0 and r["amplitude"] == 0.08)
    trans = next(r for r in results if r["model"] == "transformer" and r["label"] == "bonafide" and r["position_ms"] == 420.0 and r["amplitude"] == 0.08)
    return fake, trans



def plot_scalar_trajectory(fake_record):
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    keys = ["delta", "B", "C"]
    titles = ["Delta abs-mean", "B abs-mean", "C abs-mean"]
    for ax, key, title in zip(axes, keys, titles):
        orig = fake_record["original_mamba_core"][key]
        pert = fake_record["perturbed_mamba_core"][key]
        ax.bar(["clean", "perturbed"], [orig["abs_mean"], pert["abs_mean"]], color=["steelblue", "crimson"])
        ax.set_title(title)
        ax.set_ylabel("abs mean")
    axes[-1].set_xlabel("Condition")
    fig.tight_layout()
    path = FIG_DIR / "delta_B_C_absmean_bar.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path



def plot_heatmaps(report):
    positions = report["positions_ms"]
    amplitudes = report["amplitudes"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    configs = [
        ("fakemamba", "bonafide"),
        ("fakemamba", "spoof"),
        ("transformer", "bonafide"),
        ("transformer", "spoof"),
    ]
    for ax, (model_name, label) in zip(axes.ravel(), configs):
        matrix = np.zeros((len(amplitudes), len(positions)), dtype=np.float32)
        for i, amp in enumerate(amplitudes):
            for j, pos in enumerate(positions):
                key = f"pos_{int(pos)}ms_amp_{amp:.2f}"
                matrix[i, j] = report["aggregate"][model_name][label][key]["mean_logit_l2_delta"]
        im = ax.imshow(matrix, cmap="magma", aspect="auto")
        ax.set_xticks(range(len(positions)), [str(int(p)) for p in positions])
        ax.set_yticks(range(len(amplitudes)), [f"{a:.2f}" for a in amplitudes])
        ax.set_title(f"{model_name} / {label}")
        ax.set_xlabel("position (ms)")
        ax.set_ylabel("amplitude")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    path = FIG_DIR / "position_amplitude_heatmaps.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path



def plot_distribution(results):
    groups = {
        ("fakemamba", "bonafide"): [],
        ("fakemamba", "spoof"): [],
        ("transformer", "bonafide"): [],
        ("transformer", "spoof"): [],
    }
    for r in results:
        groups[(r["model"], r["label"])].append(r["logit_delta"]["l2_delta"])

    labels = ["FM-bona", "FM-spoof", "TR-bona", "TR-spoof"]
    data = [
        groups[("fakemamba", "bonafide")],
        groups[("fakemamba", "spoof")],
        groups[("transformer", "bonafide")],
        groups[("transformer", "spoof")],
    ]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.boxplot(data, labels=labels, showfliers=False)
    ax.set_title("Logit delta distribution across scan conditions")
    ax.set_ylabel("L2 delta")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = FIG_DIR / "logit_delta_boxplot.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path



def plot_model_comparison(report):
    labels = ["bonafide", "spoof"]
    fake_vals = []
    trans_vals = []
    for label in labels:
        vals_fake = []
        vals_trans = []
        for key, metrics in report["aggregate"]["fakemamba"][label].items():
            vals_fake.append(metrics["mean_logit_l2_delta"])
        for key, metrics in report["aggregate"]["transformer"][label].items():
            vals_trans.append(metrics["mean_logit_l2_delta"])
        fake_vals.append(float(np.mean(vals_fake)))
        trans_vals.append(float(np.mean(vals_trans)))

    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - width / 2, fake_vals, width, label="Fake-Mamba")
    ax.bar(x + width / 2, trans_vals, width, label="Transformer")
    ax.set_xticks(x, labels)
    ax.set_ylabel("Mean logit L2 delta")
    ax.set_title("Model sensitivity comparison across all scan conditions")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    path = FIG_DIR / "model_comparison_bar.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path



def main():
    report = load_report()
    results = report["results"]
    fake_ref, _ = select_reference_pair(results)
    outputs = {
        "delta_bar": str(plot_scalar_trajectory(fake_ref)),
        "heatmaps": str(plot_heatmaps(report)),
        "distribution": str(plot_distribution(results)),
        "comparison": str(plot_model_comparison(report)),
    }
    out_path = FIG_DIR / "figure_index.json"
    out_path.write_text(json.dumps(outputs, indent=2), encoding="utf-8")
    print(out_path)


if __name__ == "__main__":
    main()
