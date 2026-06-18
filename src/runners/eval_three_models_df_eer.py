"""Unified three-model DF eval EER evaluation.

This runner evaluates the frozen-XLSR architecture variants on the ASVspoof2021
DF eval set using:
- utterance list from `ASVspoof2021.DF.cm.eval.trl.txt`
- labels aligned from `keys/CM/trial_metadata.txt`

Models compared:
- PN-BiMamba / Fake-Mamba
- Plain Mamba
- Transformer

Primary output focus:
- DF eval EER
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Tuple

import argparse
import numpy as np
import soundfile as sf
import torch
import torchaudio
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
from src.runners.train_mamba_plain_local import Plain_Mamba_Model
from utils import compute_eer  # type: ignore
from model import Fake_Mamba, XLSR_Transformer  # type: ignore


DATASET_ROOT = ROOT / "dataset" / "eval" / "DF" / "ASVspoof2021_DF_eval"
EVAL_LIST = DATASET_ROOT / "ASVspoof2021.DF.cm.eval.trl.txt"
TRIAL_METADATA = DATASET_ROOT / "keys" / "CM" / "trial_metadata.txt"
EVAL_AUDIO_DIR = DATASET_ROOT / "flac"
OUTPUT_DIR = ROOT / "artifacts" / "three_model_eval" / "DF"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate three frozen-XLSR models on ASVspoof2021 DF eval")
    parser.add_argument("--max-samples", type=int, default=0, help="Only evaluate the first N aligned DF samples (0 = all)")
    parser.add_argument("--skip-bad-audio", action="store_true", help="Skip audio files that cannot be decoded instead of crashing")
    return parser.parse_args()

CHECKPOINTS = {
    "fakemamba": ROOT / "artifacts" / "training_runs" / "fakemamba_la" / "best.pth",
    "plain_mamba": ROOT / "artifacts" / "training_runs" / "mamba_plain_la" / "best.pth",
    "transformer": ROOT / "artifacts" / "training_runs" / "transformer_la" / "best.pth",
}


class LocalEvalDataset(Dataset):
    def __init__(self, utt_ids: List[str], labels: Dict[str, int], base_dir: Path, skip_bad_audio: bool = False):
        self.utt_ids = utt_ids
        self.labels = labels
        self.base_dir = Path(base_dir)
        self.cut = 66800
        self.skip_bad_audio = skip_bad_audio
        self.bad_audio: List[str] = []

    def __len__(self):
        return len(self.utt_ids)

    def __getitem__(self, index):
        utt_id = self.utt_ids[index]
        path = self.base_dir / f"{utt_id}.flac"
        try:
            audio, sr = sf.read(str(path), dtype="float32")
        except Exception as first_error:
            try:
                audio, sr = torchaudio.load(str(path))
                if audio.ndim == 2:
                    audio = audio.mean(dim=0)
                audio = audio.numpy()
            except Exception as second_error:
                if self.skip_bad_audio:
                    self.bad_audio.append(f"{utt_id}: soundfile={first_error!r}; torchaudio={second_error!r}")
                    return None
                raise RuntimeError(
                    f"Failed to decode {path} with both soundfile and torchaudio. "
                    f"soundfile={first_error!r}; torchaudio={second_error!r}"
                )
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



def load_df_utt_ids(eval_list: Path) -> List[str]:
    with eval_list.open("r", encoding="utf-8", errors="ignore") as f:
        return [line.strip() for line in f if line.strip()]



def load_df_labels(metadata_path: Path) -> Dict[str, int]:
    labels = {}
    with metadata_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 6:
                continue
            utt_id = parts[1]
            label = parts[5]
            if label == "bonafide":
                labels[utt_id] = 1
            elif label == "spoof":
                labels[utt_id] = 0
    return labels



def collate_skip_bad(batch):
    batch = [item for item in batch if item is not None]
    if not batch:
        return None
    batch_x, batch_y, utt_ids = zip(*batch)
    return torch.stack(batch_x), torch.tensor(batch_y, dtype=torch.long), list(utt_ids)



def run_split(model, dataset: LocalEvalDataset, device: str, split_name: str):
    loader = DataLoader(dataset, batch_size=20, shuffle=False, num_workers=0, collate_fn=collate_skip_bad)
    rows = []
    with torch.no_grad():
        progress = tqdm(loader, desc=f"[{split_name}] 评估", unit="batch", leave=False)
        for batch in progress:
            if batch is None:
                continue
            batch_x, batch_y, utt_ids = batch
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
    args = parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    paths = get_research_paths()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    utt_ids = load_df_utt_ids(EVAL_LIST)
    labels = load_df_labels(TRIAL_METADATA)
    aligned_utt_ids = [utt for utt in utt_ids if utt in labels]
    missing_labels = [utt for utt in utt_ids if utt not in labels]
    if args.max_samples and args.max_samples > 0:
        aligned_utt_ids = aligned_utt_ids[: args.max_samples]
    print(f"[DF CHECK] utterances in eval list: {len(utt_ids)}")
    print(f"[DF CHECK] utterances with labels in trial_metadata: {len(aligned_utt_ids)}")
    if missing_labels:
        print(f"[DF CHECK] missing labels for {len(missing_labels)} utterances")
    dataset = LocalEvalDataset(aligned_utt_ids, labels, EVAL_AUDIO_DIR, skip_bad_audio=args.skip_bad_audio)

    models = build_models(device)
    report = {
        "device": device,
        "xlsr_path": str(paths.pretrained_xlsr_path),
        "dataset_root": str(DATASET_ROOT),
        "eval_list": str(EVAL_LIST),
        "trial_metadata": str(TRIAL_METADATA),
        "split": "DF_eval",
        "num_aligned_samples": len(aligned_utt_ids),
        "skip_bad_audio": args.skip_bad_audio,
        "models": {},
    }

    for model_name, model in models.items():
        eval_rows, eval_eer, eval_thr = run_split(model, dataset, device, f"{model_name} DF eval")
        eval_score_path = OUTPUT_DIR / f"{model_name}_df_eval_scores.txt"
        save_scores(eval_score_path, eval_rows)
        report["models"][model_name] = {
            "checkpoint": str(CHECKPOINTS[model_name]),
            "eval_eer": eval_eer,
            "eval_eer_threshold": eval_thr,
            "eval_scores": str(eval_score_path),
            "eval_num_samples": len(eval_rows),
        }

    report["num_bad_audio"] = len(dataset.bad_audio)
    if dataset.bad_audio:
        report["bad_audio_examples"] = dataset.bad_audio[:20]
    report_path = OUTPUT_DIR / "three_model_df_eer_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(report_path)
    return report_path


if __name__ == "__main__":
    main()
