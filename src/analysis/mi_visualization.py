"""Visualization helpers for MI analysis using matplotlib.

To avoid environment fragility from librosa+numba on this machine, the
spectrogram helper uses scipy.signal.stft directly while keeping the same
artifact purpose: time-frequency visualization plus overlayed perturbation or
hook-derived signals.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import stft
from sklearn.decomposition import PCA



def plot_spectrogram_with_signal(
    audio: np.ndarray,
    sample_rate: int,
    signal: np.ndarray,
    output_path: str | Path,
    title: str = "Spectrogram with hook overlay",
    signal_label: str = "Hook signal",
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    hop_length = 160
    freqs, times, spec_complex = stft(audio, fs=sample_rate, nperseg=512, noverlap=512 - hop_length)
    magnitude = np.abs(spec_complex)
    spec = 20.0 * np.log10(np.maximum(magnitude, 1e-8))

    signal = np.asarray(signal, dtype=np.float32)
    signal_time = np.linspace(0.0, times[-1] if len(times) else 0.0, num=len(signal))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=False)
    im = ax1.imshow(
        spec,
        origin="lower",
        aspect="auto",
        extent=[times[0] if len(times) else 0.0, times[-1] if len(times) else 0.0, freqs[0] if len(freqs) else 0.0, freqs[-1] if len(freqs) else 0.0],
        cmap="magma",
    )
    fig.colorbar(im, ax=ax1, label="dB")
    ax1.set_title(title)
    ax1.set_ylabel("Frequency (Hz)")

    ax2.plot(signal_time, signal, color="crimson", linewidth=1.5, label=signal_label)
    ax2.set_title(signal_label)
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Value")
    ax2.legend(loc="upper right")
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path



def plot_state_trajectory_pca(
    states: np.ndarray,
    output_path: str | Path,
    title: str = "State trajectory PCA",
    segment_labels: Optional[Iterable[str]] = None,
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    states = np.asarray(states, dtype=np.float32)
    if states.ndim != 2:
        raise ValueError(f"Expected 2D states array, got shape {states.shape}")

    reduced = PCA(n_components=2).fit_transform(states)
    x = reduced[:, 0]
    y = reduced[:, 1]

    fig, ax = plt.subplots(figsize=(6, 5))
    if segment_labels is None:
        colors = np.linspace(0, 1, len(x))
        scatter = ax.scatter(x, y, c=colors, cmap="viridis", s=18)
        fig.colorbar(scatter, ax=ax, label="Frame index")
    else:
        segment_labels = list(segment_labels)
        unique_labels = list(dict.fromkeys(segment_labels))
        cmap = plt.get_cmap("tab10")
        for idx, label in enumerate(unique_labels):
            mask = [value == label for value in segment_labels]
            ax.scatter(x[mask], y[mask], s=18, color=cmap(idx), label=label)
        ax.legend(loc="best")

    ax.set_title(title)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path
