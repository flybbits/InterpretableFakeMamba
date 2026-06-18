"""Counterfactual delta intervention / ablation experiment for trained Fake-Mamba.

Goal: test whether the stronger local-perturbation sensitivity of trained
Fake-Mamba depends on the selective-scan delta pathway. We do this by replacing
or neutralizing delta in the internal Mamba computation while keeping other
parts of the model intact.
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

from src.analysis.mi_perturbation import PerturbationSpec, compare_logits, inject_local_artifact
from src.config.research_config import get_research_paths


DATASET_ROOT = ROOT / "dataset" / "eval" / "LA" / "LA"
PROTOCOL_DIR = DATASET_ROOT / "ASVspoof2019_LA_cm_protocols"
DEV_PROTOCOL = PROTOCOL_DIR / "ASVspoof2019.LA.cm.dev.trl.txt"
DEV_AUDIO_DIR = DATASET_ROOT / "ASVspoof2019_LA_dev" / "flac"
FAKEMAMBA_CKPT = ROOT / "artifacts" / "training_runs" / "fakemamba_la" / "best.pth"
OUTPUT_DIR = ROOT / "artifacts" / "delta_ablation"
POSITIONS_MS = [320.0, 520.0]
AMPLITUDES = [0.08, 0.16]
MODES = ["sine_blip", "gaussian"]
SAMPLES_PER_LABEL = 20



def load_protocol_rows(protocol_path: Path) -> List[Tuple[str, str]]:
    rows: List[Tuple[str, str]] = []
    with protocol_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            rows.append((parts[1], parts[-1]))
    return rows



def pick_samples(rows: List[Tuple[str, str]], per_label: int = SAMPLES_PER_LABEL) -> List[Tuple[str, str]]:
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



def build_model(device: str):
    from model import Fake_Mamba  # type: ignore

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
    model = Fake_Mamba(args, device).to(device).eval()
    model.load_state_dict(torch.load(FAKEMAMBA_CKPT, map_location=device))
    return model



def patch_delta_mode(model, mode: str):
    from einops import rearrange
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn

    originals = []
    for idx, layer in enumerate(model.encoder.layers):
        mamba = layer.mamba
        originals.append((mamba, mamba.forward))

        def make_forward(module, layer_idx):
            def forward(hidden_states, inference_params=None):
                batch, seqlen, dim = hidden_states.shape
                xz = rearrange(
                    module.in_proj.weight @ rearrange(hidden_states, "b l d -> d (b l)"),
                    "d (b l) -> b d l",
                    l=seqlen,
                )
                if module.in_proj.bias is not None:
                    xz = xz + rearrange(module.in_proj.bias.to(dtype=xz.dtype), "d -> d 1")

                A = -torch.exp(module.A_log.float())
                x, z = xz.chunk(2, dim=1)
                x_conv = module.act(module.conv1d(x)[..., :seqlen])
                x_dbl = module.x_proj(rearrange(x_conv, "b d l -> (b l) d"))
                dt_raw, B, C = torch.split(x_dbl, [module.dt_rank, module.d_state, module.d_state], dim=-1)
                dt_proj = module.dt_proj.weight @ dt_raw.t()
                dt_proj = rearrange(dt_proj, "d (b l) -> b d l", l=seqlen)
                B = rearrange(B, "(b l) dstate -> b dstate l", l=seqlen).contiguous()
                C = rearrange(C, "(b l) dstate -> b dstate l", l=seqlen).contiguous()

                if mode == "zero_delta":
                    dt_proj = torch.zeros_like(dt_proj)
                    delta_bias = torch.zeros_like(module.dt_proj.bias.float())
                    delta_softplus = False
                elif mode == "mean_delta":
                    mean_dt = dt_proj.mean(dim=-1, keepdim=True)
                    dt_proj = mean_dt.expand_as(dt_proj)
                    delta_bias = module.dt_proj.bias.float()
                    delta_softplus = True
                elif mode == "frozen_clean_delta":
                    clean_dt = dt_proj.detach().mean(dim=-1, keepdim=True)
                    dt_proj = clean_dt.expand_as(dt_proj)
                    delta_bias = module.dt_proj.bias.float()
                    delta_softplus = True
                else:
                    raise ValueError(mode)

                y = selective_scan_fn(
                    x_conv,
                    dt_proj,
                    A,
                    B,
                    C,
                    module.D.float(),
                    z=z,
                    delta_bias=delta_bias,
                    delta_softplus=delta_softplus,
                    return_last_state=False,
                )
                y = rearrange(y, "b d l -> b l d")
                out = module.out_proj(y)
                return out

            return forward

        mamba.forward = make_forward(mamba, idx)
    return originals



def restore_model(originals):
    for module, original_forward in originals:
        module.forward = original_forward



def run_condition(model, audio: np.ndarray, sr: int, spec: PerturbationSpec, label: str, device: str, mode: str):
    perturbed = inject_local_artifact(audio, sr, spec)
    with torch.no_grad():
        base_clean = model(tensorize(audio, device)).detach().cpu().numpy()[0]
        base_perturbed = model(tensorize(perturbed, device)).detach().cpu().numpy()[0]
    baseline_delta = compare_logits(base_clean, base_perturbed)

    originals = patch_delta_mode(model, mode)
    try:
        with torch.no_grad():
            ablated_clean = model(tensorize(audio, device)).detach().cpu().numpy()[0]
            ablated_perturbed = model(tensorize(perturbed, device)).detach().cpu().numpy()[0]
        ablated_delta = compare_logits(ablated_clean, ablated_perturbed)
    finally:
        restore_model(originals)

    return {
        "label": label,
        "position_ms": spec.start_ms,
        "amplitude": spec.amplitude,
        "mode": spec.mode,
        "delta_mode": mode,
        "baseline": baseline_delta,
        "ablated": ablated_delta,
        "reduction_ratio": float(ablated_delta["l2_delta"] / baseline_delta["l2_delta"]) if baseline_delta["l2_delta"] != 0 else 0.0,
    }



def summarize(results: List[dict]) -> dict:
    summary = {}
    for label in ["bonafide", "spoof"]:
        summary[label] = {}
        for delta_mode in sorted({r["delta_mode"] for r in results}):
            vals = [r["reduction_ratio"] for r in results if r["label"] == label and r["delta_mode"] == delta_mode]
            summary[label][delta_mode] = {
                "mean_reduction_ratio": float(np.mean(vals)) if vals else 0.0,
                "median_reduction_ratio": float(np.median(vals)) if vals else 0.0,
                "count": len(vals),
            }
    return summary



def main() -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = load_protocol_rows(DEV_PROTOCOL)
    selected = pick_samples(rows, per_label=SAMPLES_PER_LABEL)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = build_model(device)

    results = []
    for utt_id, label in selected:
        audio_path = DEV_AUDIO_DIR / f"{utt_id}.flac"
        audio, sr = read_audio(audio_path)
        for mode in MODES:
            for pos in POSITIONS_MS:
                for amp in AMPLITUDES:
                    spec = PerturbationSpec(start_ms=pos, duration_ms=20.0, amplitude=amp, mode=mode)
                    for delta_mode in ["zero_delta", "mean_delta", "frozen_clean_delta"]:
                        item = run_condition(model, audio, sr, spec, label, device, delta_mode)
                        item["utt_id"] = utt_id
                        item["audio_path"] = str(audio_path)
                        results.append(item)

    report = {
        "experiment": "delta_counterfactual_ablation",
        "device": device,
        "positions_ms": POSITIONS_MS,
        "amplitudes": AMPLITUDES,
        "modes": MODES,
        "samples_per_label": SAMPLES_PER_LABEL,
        "results": results,
        "summary": summarize(results),
    }
    report_path = OUTPUT_DIR / "delta_ablation_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report_path


if __name__ == "__main__":
    print(main())
