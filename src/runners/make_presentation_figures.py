"""Generate presentation-friendly summary figures from the completed experiment artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = ROOT / "artifacts" / "presentation_figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# LA eval is now available from the final artifact path.
LA_EVAL_REPORT = ROOT / "artifacts" / "three_model_eval" / "LA" / "three_model_eer_report.json"



def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))



def load_best_dev_eer() -> Dict[str, float]:
    mapping = {
        "fakemamba": ROOT / "artifacts" / "training_runs" / "fakemamba_la" / "training_metrics.jsonl",
        "plain_mamba": ROOT / "artifacts" / "training_runs" / "mamba_plain_la" / "training_metrics.jsonl",
        "transformer": ROOT / "artifacts" / "training_runs" / "transformer_la" / "training_metrics.jsonl",
    }
    out = {}
    for name, path in mapping.items():
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        best = min(rows, key=lambda r: r.get("dev_eer", float("inf")))
        out[name] = float(best["dev_eer"])
    return out



def load_la_eval_eer() -> Dict[str, float]:
    report = load_json(LA_EVAL_REPORT)
    return {name: float(payload["eval_eer"]) for name, payload in report["models"].items()}



def load_df_eval_eer() -> Dict[str, float]:
    report = load_json(ROOT / "artifacts" / "three_model_eval" / "DF" / "three_model_df_eer_report.json")
    return {name: float(payload["eval_eer"]) for name, payload in report["models"].items()}



def load_three_model_mechanism() -> Dict[str, Dict[str, float]]:
    report = load_json(ROOT / "artifacts" / "three_model_mechanism" / "three_model_mechanism_report.json")
    return {
        name: {
            "bonafide": float(payload["aggregate"]["bonafide"]["mean_logit_l2_delta"]),
            "spoof": float(payload["aggregate"]["spoof"]["mean_logit_l2_delta"]),
        }
        for name, payload in report["models"].items()
    }



def load_phase2_stats() -> Dict[str, Dict[str, Dict[str, float]]]:
    report = load_json(ROOT / "artifacts" / "mechanism_phase2" / "mechanism_phase2_report.json")
    return report["statistics"]



def plot_eer_summary(dev_eer: Dict[str, float], la_eer: Dict[str, float], df_eer: Dict[str, float]) -> Path:
    models = ["fakemamba", "plain_mamba", "transformer"]
    labels = ["Fake-Mamba", "Plain Mamba", "Transformer"]
    x = np.arange(len(models))
    width = 0.25
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width, [dev_eer[m] for m in models], width, label="Best Dev EER")
    ax.bar(x, [la_eer[m] for m in models], width, label="LA Eval EER")
    ax.bar(x + width, [df_eer[m] for m in models], width, label="DF Eval EER")
    ax.set_xticks(x, labels)
    ax.set_ylabel("EER")
    ax.set_title("Three-model EER comparison")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    path = FIG_DIR / "eer_summary.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path



def plot_mechanism_summary(mech: Dict[str, Dict[str, float]]) -> Path:
    models = ["fakemamba", "plain_mamba", "transformer"]
    labels = ["Fake-Mamba", "Plain Mamba", "Transformer"]
    x = np.arange(len(models))
    width = 0.35
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width / 2, [mech[m]["bonafide"] for m in models], width, label="Bonafide")
    ax.bar(x + width / 2, [mech[m]["spoof"] for m in models], width, label="Spoof")
    ax.set_xticks(x, labels)
    ax.set_ylabel("Mean logit L2 delta")
    ax.set_title("Three-model perturbation sensitivity on eval")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    path = FIG_DIR / "three_model_mechanism_summary.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path



def plot_phase2_family_effects(stats: Dict[str, Dict[str, Dict[str, float]]]) -> Path:
    modes = ["sine_blip", "gaussian", "dropout", "gain_boost"]
    x = np.arange(len(modes))
    width = 0.35
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    for ax, label in zip(axes, ["bonafide", "spoof"]):
        fake_vals = [stats[label][m]["fakemamba_mean"] for m in modes]
        trans_vals = [stats[label][m]["transformer_mean"] for m in modes]
        ax.bar(x - width / 2, fake_vals, width, label="Fake-Mamba")
        ax.bar(x + width / 2, trans_vals, width, label="Transformer")
        ax.set_xticks(x, modes, rotation=20)
        ax.set_title(label)
        ax.grid(True, axis="y", alpha=0.3)
    axes[0].set_ylabel("Mean logit L2 delta")
    axes[1].legend()
    fig.suptitle("Phase-2 perturbation-family sensitivity")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    path = FIG_DIR / "phase2_family_effects.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path



def main() -> Path:
    dev_eer = load_best_dev_eer()
    la_eer = load_la_eval_eer()
    df_eer = load_df_eval_eer()
    mech = load_three_model_mechanism()
    phase2 = load_phase2_stats()

    outputs = {
        "eer_summary": str(plot_eer_summary(dev_eer, la_eer, df_eer)),
        "three_model_mechanism_summary": str(plot_mechanism_summary(mech)),
        "phase2_family_effects": str(plot_phase2_family_effects(phase2)),
    }
    out_path = FIG_DIR / "presentation_figure_index.json"
    out_path.write_text(json.dumps(outputs, indent=2), encoding="utf-8")
    print(out_path)
    return out_path


if __name__ == "__main__":
    main()
