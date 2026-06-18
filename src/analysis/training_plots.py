"""Shared plotting utilities for training-run metrics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Dict

import matplotlib.pyplot as plt
import numpy as np


MetricRow = Dict[str, float]



def load_training_metrics(metrics_path: str | Path) -> List[MetricRow]:
    metrics_path = Path(metrics_path)
    rows: List[MetricRow] = []
    if not metrics_path.exists():
        return rows
    with metrics_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows



def _epochs(rows: List[MetricRow]) -> List[int]:
    return [int(r["epoch"]) for r in rows]



def _plot_metric(output_dir: Path, rows: List[MetricRow], keys: List[str], labels: List[str], title: str, ylabel: str, filename: str) -> Path:
    epochs = _epochs(rows)
    fig, ax = plt.subplots(figsize=(8, 5))
    for key, label in zip(keys, labels):
        values = [float(r.get(key, 0.0)) for r in rows]
        ax.plot(epochs, values, marker="o", label=label)
    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    path = output_dir / filename
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path



def write_training_plots(output_dir: str | Path) -> Dict[str, str]:
    output_dir = Path(output_dir)
    metrics_path = output_dir / "training_metrics.jsonl"
    rows = load_training_metrics(metrics_path)
    if not rows:
        return {}

    plots = {}
    plots["loss_curve"] = str(
        _plot_metric(
            output_dir,
            rows,
            ["train_loss", "val_loss"],
            ["Train Loss", "Val Loss"],
            "Loss Curve",
            "Loss",
            "loss_curve.png",
        )
    )
    plots["accuracy_curve"] = str(
        _plot_metric(
            output_dir,
            rows,
            ["train_acc", "val_acc"],
            ["Train Acc", "Val Acc"],
            "Accuracy Curve",
            "Accuracy (%)",
            "accuracy_curve.png",
        )
    )

    if any("train_max_memory_allocated" in r for r in rows) or any("val_max_memory_allocated" in r for r in rows):
        plots["memory_curve"] = str(
            _plot_metric(
                output_dir,
                rows,
                ["train_max_memory_allocated", "train_max_memory_reserved", "val_max_memory_allocated", "val_max_memory_reserved"],
                ["Train Alloc", "Train Reserved", "Val Alloc", "Val Reserved"],
                "GPU Memory Curve",
                "GiB",
                "memory_curve.png",
            )
        )

    # derive epoch time from timestamps if available
    if all(k in rows[0] for k in ["time"]):
        epochs = _epochs(rows)
        times = [float(r.get("time", 0.0)) for r in rows]
        durations = [0.0]
        for i in range(1, len(times)):
            durations.append(max(0.0, times[i] - times[i - 1]))
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(epochs, durations, marker="o")
        ax.set_title("Epoch Time Curve")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Seconds since previous logged epoch")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        path = output_dir / "time_curve.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        plots["time_curve"] = str(path)

    # best loss curve
    val_losses = [float(r.get("val_loss", 0.0)) for r in rows]
    best_so_far = np.minimum.accumulate(np.asarray(val_losses, dtype=np.float32))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(_epochs(rows), best_so_far, marker="o")
    ax.set_title("Best Validation Loss So Far")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Best Val Loss")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = output_dir / "best_loss_curve.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    plots["best_loss_curve"] = str(path)

    # dashboard
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.ravel()
    epochs = _epochs(rows)
    axes[0].plot(epochs, [float(r.get("train_loss", 0.0)) for r in rows], marker="o", label="Train")
    axes[0].plot(epochs, [float(r.get("val_loss", 0.0)) for r in rows], marker="o", label="Val")
    axes[0].set_title("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, [float(r.get("train_acc", 0.0)) for r in rows], marker="o", label="Train")
    axes[1].plot(epochs, [float(r.get("val_acc", 0.0)) for r in rows], marker="o", label="Val")
    axes[1].set_title("Accuracy")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    if any("train_max_memory_allocated" in r for r in rows):
        axes[2].plot(epochs, [float(r.get("train_max_memory_allocated", 0.0)) for r in rows], marker="o", label="Train Alloc")
        axes[2].plot(epochs, [float(r.get("val_max_memory_allocated", 0.0)) for r in rows], marker="o", label="Val Alloc")
        axes[2].set_title("GPU Memory")
        axes[2].grid(True, alpha=0.3)
        axes[2].legend(fontsize=8)
    else:
        axes[2].axis("off")

    if all("time" in r for r in rows):
        axes[3].plot(epochs, durations, marker="o")
        axes[3].set_title("Epoch Time")
        axes[3].grid(True, alpha=0.3)
    else:
        axes[3].axis("off")

    fig.tight_layout()
    path = output_dir / "training_dashboard.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    plots["training_dashboard"] = str(path)

    return plots
