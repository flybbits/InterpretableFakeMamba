"""Real-run MI analysis entrypoint for Fake-Mamba research.

This script is designed to connect the baseline runner, hook instrumentation,
and visualization helpers once the upstream runtime dependencies are available.
It intentionally performs dependency and path checks first so it can be used on
partially configured machines without failing deep inside the cite codebase.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import numpy as np

from src.analysis.mi_artifacts import save_store_summary
from src.analysis.mi_hooks import ActivationStore, instrument_model
from src.analysis.mi_perturbation import PerturbationSpec, compare_logits, inject_local_artifact
from src.analysis.mi_visualization import plot_spectrogram_with_signal, plot_state_trajectory_pca
from src.config.research_config import CITE_DIR, describe_missing_prereqs, ensure_runtime_dirs, get_research_paths



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze real Fake-Mamba / Transformer runs")
    parser.add_argument("--model", choices=["mamba", "transformer"], default="mamba")
    parser.add_argument("--checkpoint", type=Path, required=False)
    parser.add_argument("--audio-file", type=Path, required=False)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/real_analysis"))
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--emb-size", type=int, default=144)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--kernel-size", type=int, default=31)
    parser.add_argument("--num-encoders", type=int, default=7)
    parser.add_argument("--perturb-start-ms", type=float, default=420.0)
    parser.add_argument("--perturb-duration-ms", type=float, default=20.0)
    parser.add_argument("--perturb-amplitude", type=float, default=0.08)
    parser.add_argument("--perturb-mode", choices=["gaussian", "sine_blip"], default="sine_blip")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


class ArgsNamespace:
    def __init__(self, emb_size: int, heads: int, kernel_size: int, num_encoders: int, xlsr_path: Optional[str]):
        self.emb_size = emb_size
        self.heads = heads
        self.kernel_size = kernel_size
        self.num_encoders = num_encoders
        self.FT_W2V = True
        self.seed = 1234
        self.xlsr_path = xlsr_path



def _load_runtime_modules():
    sys.path.insert(0, str(CITE_DIR))
    import librosa  # type: ignore
    import torch  # type: ignore
    from model import Fake_Mamba, XLSR_Transformer  # type: ignore

    return torch, librosa, Fake_Mamba, XLSR_Transformer



def _build_model(model_name: str, args: ArgsNamespace, device: str, Fake_Mamba, XLSR_Transformer):
    if model_name == "transformer":
        return XLSR_Transformer(args, device)
    return Fake_Mamba(args, device)



def _tensor_from_audio(audio: np.ndarray, torch, device: str):
    tensor = torch.tensor(audio, dtype=torch.float32).unsqueeze(0).to(device)
    return tensor



def _extract_last_sequence(store: ActivationStore, preferred_keys: list[str]) -> Optional[np.ndarray]:
    for record in reversed(store.records):
        for key in preferred_keys:
            value = record.tensors.get(key)
            if value is not None and getattr(value, "ndim", 0) >= 2:
                array = value.numpy()
                if array.ndim == 3:
                    return array[0]
                if array.ndim == 2:
                    return array
    return None



def main() -> int:
    args = parse_args()
    paths = get_research_paths()
    ensure_runtime_dirs(paths)

    missing = describe_missing_prereqs(paths)
    if args.audio_file is None:
        missing.append("audio file not provided; pass --audio-file")
    elif not args.audio_file.exists():
        missing.append(f"audio file missing: {args.audio_file}")

    if args.checkpoint is not None and not args.checkpoint.exists():
        missing.append(f"checkpoint missing: {args.checkpoint}")

    print("Analysis configuration:")
    print(f"- model: {args.model}")
    print(f"- checkpoint: {args.checkpoint}")
    print(f"- audio_file: {args.audio_file}")
    print(f"- output_dir: {args.output_dir}")
    print(f"- xlsr_path: {paths.pretrained_xlsr_path}")

    if missing:
        print("Missing prerequisites:")
        for item in missing:
            print(f"- {item}")
        if args.dry_run:
            return 0
        print("Fix the items above or use --dry-run.")
        return 1

    if args.dry_run:
        return 0

    torch, librosa, Fake_Mamba, XLSR_Transformer = _load_runtime_modules()
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

    model_args = ArgsNamespace(
        emb_size=args.emb_size,
        heads=args.heads,
        kernel_size=args.kernel_size,
        num_encoders=args.num_encoders,
        xlsr_path=str(paths.pretrained_xlsr_path) if paths.pretrained_xlsr_path else None,
    )
    model = _build_model(args.model, model_args, device, Fake_Mamba, XLSR_Transformer)
    model = model.to(device)
    model.eval()

    if args.checkpoint is not None:
        checkpoint = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(checkpoint)

    audio, sample_rate = librosa.load(str(args.audio_file), sr=16000)
    perturb_spec = PerturbationSpec(
        start_ms=args.perturb_start_ms,
        duration_ms=args.perturb_duration_ms,
        amplitude=args.perturb_amplitude,
        mode=args.perturb_mode,
    )
    perturbed_audio = inject_local_artifact(audio, sample_rate, perturb_spec)

    original_tensor = _tensor_from_audio(audio, torch, device)
    perturbed_tensor = _tensor_from_audio(perturbed_audio, torch, device)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    original_store = ActivationStore()
    perturbed_store = ActivationStore()
    with instrument_model(model, original_store):
        with torch.no_grad():
            original_logits = model(original_tensor).detach().cpu().numpy()[0]
    with instrument_model(model, perturbed_store):
        with torch.no_grad():
            perturbed_logits = model(perturbed_tensor).detach().cpu().numpy()[0]

    original_summary = save_store_summary(original_store, args.output_dir / f"{args.model}_original_hooks.json")
    perturbed_summary = save_store_summary(perturbed_store, args.output_dir / f"{args.model}_perturbed_hooks.json")

    signal = np.abs(perturbed_audio - audio)
    signal = signal.reshape(-1, 160).mean(axis=1)
    spectrogram_plot = plot_spectrogram_with_signal(
        perturbed_audio,
        sample_rate,
        signal,
        args.output_dir / f"{args.model}_spectrogram_overlay.png",
        title=f"{args.model} perturbation overlay",
        signal_label="Perturbation energy",
    )

    states = _extract_last_sequence(perturbed_store, ["mamba_merged", "output", "attention_out"])
    state_plot = None
    if states is not None:
        state_plot = plot_state_trajectory_pca(
            states,
            args.output_dir / f"{args.model}_state_pca.png",
            title=f"{args.model} state trajectory PCA",
        )

    report = {
        "model": args.model,
        "audio_file": str(args.audio_file),
        "checkpoint": str(args.checkpoint) if args.checkpoint else None,
        "sample_rate": sample_rate,
        "perturbation": {
            "start_ms": args.perturb_start_ms,
            "duration_ms": args.perturb_duration_ms,
            "amplitude": args.perturb_amplitude,
            "mode": args.perturb_mode,
        },
        "original_logits": original_logits.tolist(),
        "perturbed_logits": perturbed_logits.tolist(),
        "logit_delta": compare_logits(original_logits, perturbed_logits),
        "artifacts": {
            "original_hook_summary": str(original_summary),
            "perturbed_hook_summary": str(perturbed_summary),
            "spectrogram_plot": str(spectrogram_plot),
            "state_plot": str(state_plot) if state_plot else None,
        },
    }
    report_path = args.output_dir / f"{args.model}_analysis_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(report_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
