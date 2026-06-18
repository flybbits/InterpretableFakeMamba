"""Extract direct delta/B/C trajectories from trained Fake-Mamba on real LA audio."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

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
from src.config.research_config import get_research_paths


AUDIO_PATH = ROOT / "dataset" / "eval" / "LA" / "LA" / "ASVspoof2019_LA_dev" / "flac" / "LA_D_1047731.flac"
CHECKPOINT_PATH = ROOT / "artifacts" / "training_runs" / "fakemamba_la" / "best.pth"
OUTPUT_DIR = ROOT / "artifacts" / "delta_probe"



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
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
    return model



def main() -> Path:
    if not AUDIO_PATH.exists():
        raise FileNotFoundError(AUDIO_PATH)
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(CHECKPOINT_PATH)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = build_model(device)

    audio, sr = sf.read(str(AUDIO_PATH), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    x = torch.tensor(audio, dtype=torch.float32).unsqueeze(0).to(device)

    store = ActivationStore()
    with instrument_model(model, store):
        with torch.no_grad():
            logits = model(x).detach().cpu().numpy()[0]

    hook_path = save_store_summary(store, OUTPUT_DIR / "delta_probe_hooks.json")
    report = {
        "audio_path": str(AUDIO_PATH),
        "sample_rate": int(sr),
        "checkpoint": str(CHECKPOINT_PATH),
        "logits": logits.tolist(),
        "hook_summary": str(hook_path),
    }
    report_path = OUTPUT_DIR / "delta_probe_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report_path


if __name__ == "__main__":
    print(main())
