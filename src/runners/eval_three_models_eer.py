"""Unified three-model eval-only EER evaluation.

This runner compares the frozen-XLSR architecture variants under the same
scoring setup using the held-out eval split only:
- PN-BiMamba / Fake-Mamba
- Plain Mamba
- Transformer

Primary output focus:
- eval EER
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Tuple

import numpy as np
import soundfile as sf
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT / "src"
CITE_DIR = ROOT / "cite" / "Fake-Mamba"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(CITE_DIR) not in sys.path:
    sys.path.insert(0, str(CITE_DIR))

from src.config.research_config import get_research_paths
from src.runners.nopretrain_models import Fake_Mamba_NoPretrain, XLSR_Transformer_NoPretrain  # noqa: F401
from src.runners.train_mamba_plain_local import Plain_Mamba_Model
from utils import compute_eer, read_metadata  # type: ignore
from model import Fake_Mamba, XLSR_Transformer  # type: ignore


DATASET_ROOT = ROOT / "dataset" / "eval" / "LA" / "LA"
PROTOCOL_DIR = DATASET_ROOT / "ASVspoof2019_LA_cm_protocols"
DEV_PROTOCOL = PROTOCOL_DIR / "ASVspoof2019.LA.cm.dev.trl.txt"
EVAL_PROTOCOL = PROTOCOL_DIR / "ASVspoof2019.LA.cm.eval.trl.txt"
DEV_AUDIO_DIR = DATASET_ROOT / "ASVspoof2019_LA_dev" / "flac"
EVAL_AUDIO_DIR = DATASET_ROOT / "ASVspoof2019_LA_eval" / "flac"
OUTPUT_DIR = ROOT / "artifacts" / "three_model_eval"

CHECKPOINTS = {
    "fakemamba": ROOT / "artifacts" / "training_runs" / "fakemamba_la" / "best.pth",
    "plain_mamba": ROOT / "artifacts" / "training_runs" / "mamba_plain_la" / "best.pth",
    "transformer": ROOT / "artifacts" / "training_runs" / "transformer_la" / "best.pth",
}


class LocalEvalDataset(Dataset):
    def __init__(self, utt_ids: List[str], labels: Dict[str, int], base_dir: Path):
        self.utt_ids = utt_ids
        self.labels = labels
        self.base_dir = Path(base_dir)
        self.cut = 66800

    def __len__(self):
        return len(self.utt_ids)

    def __getitem__(self, index):
        utt_id = self.utt_ids[index]
        path = self.base_dir / f"{utt_id}.flac"
        audio, sr = sf.read(str(path), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != 16000:
            raise RuntimeError(f"Expected 16000 Hz audio, got {sr} for {path}")
        x_pad = pad_audio(audio, self.cut)
        x_inp = Tensor(x_pad)
        label = self.labels[utt_id]
        return x_inp, label, utt_id



def pad_audio(x: np.ndarray, max_len: int) -> np.ndarray:
    x_len = x.shape[0]
    if x_len >= max_len:
        return x[:max_len]
    num_repeats = int(max_len / x_len) + 1
    return np.tile(x, num_repeats)[:max_len]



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
    return models



def run_split(model, dataset: LocalEvalDataset, device: str, split_name: str):
    loader = DataLoader(dataset, batch_size=20, shuffle=False, num_workers=0)
    rows = []
    with torch.no_grad():
        progress = tqdm(loader, desc=f"[{split_name}] 评估", unit="batch", leave=False)
        for batch_x, batch_y, utt_ids in progress:
            batch_x = batch_x.to(device)
            batch_out = model(batch_x)
            scores = batch_out[:, 1].detach().cpu().numpy().ravel().tolist()
            labels = batch_y.detach().cpu().numpy().ravel().tolist()
            rows.extend(list(zip(utt_ids, labels, scores)))
    bonafide_scores = np.asarray([score for _, label, score in rows if label == 1], dtype=np.float32)
    spoof_scores = np.asarray([score for _, label, score in rows if label == 0], dtype=np.float32)
    eer, threshold = compute_eer(bonafide_scores, spoof_scores)
    return rows, float(eer), float(threshold)



def save_scores(path: Path, rows: List[Tuple[str, int, float]]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for utt_id, label, score in rows:
            f.write(f"{utt_id} {label} {score}\n")



def main() -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    paths = get_research_paths()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    labels_eval, utt_ids_eval = read_metadata(str(EVAL_PROTOCOL), is_eval=False)
    eval_dataset = LocalEvalDataset(utt_ids_eval, labels_eval, EVAL_AUDIO_DIR)

    models = build_models(device)
    report = {
        "device": device,
        "xlsr_path": str(paths.pretrained_xlsr_path),
        "split": "eval",
        "models": {},
    }

    for model_name, model in models.items():
        eval_rows, eval_eer, eval_thr = run_split(model, eval_dataset, device, f"{model_name} eval")

        eval_score_path = OUTPUT_DIR / f"{model_name}_eval_scores.txt"
        save_scores(eval_score_path, eval_rows)

        report["models"][model_name] = {
            "checkpoint": str(CHECKPOINTS[model_name]),
            "eval_eer": eval_eer,
            "eval_eer_threshold": eval_thr,
            "eval_scores": str(eval_score_path),
            "eval_num_samples": len(eval_rows),
        }

    report_path = OUTPUT_DIR / "three_model_eer_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(report_path)
    return report_path


if __name__ == "__main__":
    main()
