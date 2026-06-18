"""Local training entrypoint for the repository's XLSR_Transformer baseline on ASVspoof2019 LA.

This mirrors the Fake-Mamba local training runner but swaps the encoder to the
repository's Transformer baseline so we can produce a fair comparison checkpoint.
"""

from __future__ import annotations

import copy
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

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
from src.analysis.training_plots import write_training_plots
from utils import read_metadata, reproducibility, compute_eer  # type: ignore
from model import XLSR_Transformer  # type: ignore


class LocalDatasetTrain(Dataset):
    def __init__(self, args, list_IDs, labels, base_dir, algo):
        self.list_IDs = list_IDs
        self.labels = labels
        self.base_dir = Path(base_dir)
        self.algo = algo
        self.args = args
        self.cut = 66800

    def __len__(self):
        return len(self.list_IDs)

    def __getitem__(self, index):
        utt_id = self.list_IDs[index]
        path = self.base_dir / f"{utt_id}.flac"
        audio, sr = sf.read(str(path), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != 16000:
            raise RuntimeError(f"Expected 16000 Hz audio, got {sr} for {path}")
        x_pad = pad_audio(audio, self.cut)
        x_inp = Tensor(x_pad)
        target = self.labels[utt_id]
        return x_inp, target



def pad_audio(x: np.ndarray, max_len: int) -> np.ndarray:
    x_len = x.shape[0]
    if x_len >= max_len:
        return x[:max_len]
    num_repeats = int(max_len / x_len) + 1
    return np.tile(x, num_repeats)[:max_len]



def save_epoch_summary(
    output_dir: Path,
    epoch: int,
    train_loss: float,
    train_acc: float,
    val_loss: float,
    val_acc: float,
    dev_eer: float,
    dev_eer_threshold: float,
):
    record_path = output_dir / "training_metrics.jsonl"
    record = {
        "epoch": epoch,
        "train_loss": train_loss,
        "train_acc": train_acc,
        "val_loss": val_loss,
        "val_acc": val_acc,
        "dev_eer": dev_eer,
        "dev_eer_threshold": dev_eer_threshold,
        "time": time.time(),
    }
    with record_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")



def evaluate_accuracy_with_progress(dev_loader, model, device, epoch_label: str):
    val_loss = 0.0
    num_total = 0.0
    correct = 0
    model.eval()

    weight = torch.FloatTensor([0.1, 0.9]).to(device)
    criterion = torch.nn.CrossEntropyLoss(weight=weight)
    score_rows = []

    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)

    with torch.no_grad():
        progress = tqdm(dev_loader, desc=f"[{epoch_label}] 验证", unit="batch", leave=False)
        for batch_x, batch_y in progress:
            batch_size = batch_x.size(0)
            num_total += batch_size
            batch_x = batch_x.to(device)
            batch_y = batch_y.view(-1).type(torch.int64).to(device)
            batch_out = model(batch_x)
            batch_loss = criterion(batch_out, batch_y)
            val_loss += batch_loss.item() * batch_size
            pred = batch_out.max(1)[1]
            correct += pred.eq(batch_y).sum().item()
            batch_accuracy = (pred == batch_y).sum().item() / batch_size
            progress.set_postfix(loss=f"{batch_loss.item():.4f}", acc=f"{batch_accuracy * 100:.2f}%")

            probs = batch_out[:, 1].detach().cpu().numpy().ravel()
            labels = batch_y.detach().cpu().numpy().ravel()
            score_rows.extend(list(zip(labels.tolist(), probs.tolist())))

    val_loss /= num_total
    val_accuracy = 100.0 * correct / num_total
    max_memory_allocated = torch.cuda.max_memory_allocated(device) / (2 ** 30) if device.startswith("cuda") else 0.0
    max_memory_reserved = torch.cuda.max_memory_reserved(device) / (2 ** 30) if device.startswith("cuda") else 0.0

    bonafide_scores = np.asarray([score for label, score in score_rows if label == 1], dtype=np.float32)
    spoof_scores = np.asarray([score for label, score in score_rows if label == 0], dtype=np.float32)
    dev_eer, dev_eer_threshold = compute_eer(bonafide_scores, spoof_scores)
    return val_loss, val_accuracy, max_memory_allocated, max_memory_reserved, float(dev_eer), float(dev_eer_threshold)



def train_epoch_with_progress(train_loader, model, optimizer, device, epoch_label: str):
    num_total = 0.0
    num_correct = 0.0
    total_loss = 0.0
    model.train()

    weight = torch.FloatTensor([0.1, 0.9]).to(device)
    criterion = torch.nn.CrossEntropyLoss(weight=weight)

    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)

    progress = tqdm(train_loader, desc=f"[{epoch_label}] 训练", unit="batch", leave=False)
    for batch_x, batch_y in progress:
        batch_size = batch_x.size(0)
        num_total += batch_size
        batch_x = batch_x.to(device)
        batch_y = batch_y.view(-1).type(torch.int64).to(device)

        batch_out = model(batch_x)
        batch_out = batch_out.view(-1, 2)
        batch_loss = criterion(batch_out, batch_y)
        _, predicted = torch.max(batch_out, 1)
        num_correct += (predicted == batch_y).sum().item()
        total_loss += batch_loss.item() * batch_size

        optimizer.zero_grad()
        batch_loss.backward()
        optimizer.step()

        batch_accuracy = (predicted == batch_y).sum().item() / batch_size
        progress.set_postfix(loss=f"{batch_loss.item():.4f}", acc=f"{batch_accuracy * 100:.2f}%")

    epoch_loss = total_loss / num_total
    epoch_accuracy = num_correct / num_total * 100
    max_memory_allocated = torch.cuda.max_memory_allocated(device) / (2 ** 30) if device.startswith("cuda") else 0.0
    max_memory_reserved = torch.cuda.max_memory_reserved(device) / (2 ** 30) if device.startswith("cuda") else 0.0
    return epoch_loss, epoch_accuracy, max_memory_allocated, max_memory_reserved



def main() -> None:
    paths = get_research_paths()
    reproducibility(1234)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    args = SimpleNamespace(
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
        comment="transformer_local_long_train",
        comment_eval=None,
        train=True,
        n_mejores_loss=5,
        average_model=True,
        n_average_model=5,
        algo=5,
        batch_size=20,
        num_epochs=50,
        weight_decay=1e-4,
        xlsr_path=str(paths.pretrained_xlsr_path),
    )

    output_root = ROOT / "artifacts" / "training_runs" / "transformer_la"
    output_root.mkdir(parents=True, exist_ok=True)

    prefix_2019 = "ASVspoof2019.LA"

    print("[DATA CHECK] train protocol:", paths.protocols_dir / f"{prefix_2019}.cm.train.trn.txt")
    print("[DATA CHECK] train audio dir:", paths.dataset_root / "ASVspoof2019_LA_train" / "flac")
    print("[DATA CHECK] dev protocol:", paths.protocols_dir / f"{prefix_2019}.cm.dev.trl.txt")
    print("[DATA CHECK] dev audio dir:", paths.dataset_root / "ASVspoof2019_LA_dev" / "flac")
    print(f"[HYPERPARAMS] batch_size={args.batch_size}, num_epochs={args.num_epochs}")
    print("[PRETRAIN] using shared XLS-R checkpoint:", args.xlsr_path)
    print("[FREEZE] freeze_ssl=True -> XLS-R frontend parameters will be frozen")

    label_trn, files_id_train = read_metadata(
        dir_meta=str(paths.protocols_dir / f"{prefix_2019}.cm.train.trn.txt"),
        is_eval=False,
    )
    labels_dev, files_id_dev = read_metadata(
        dir_meta=str(paths.protocols_dir / f"{prefix_2019}.cm.dev.trl.txt"),
        is_eval=False,
    )

    train_set = LocalDatasetTrain(
        args,
        list_IDs=files_id_train,
        labels=label_trn,
        base_dir=paths.dataset_root / "ASVspoof2019_LA_train" / "flac",
        algo=args.algo,
    )
    dev_set = LocalDatasetTrain(
        args,
        list_IDs=files_id_dev,
        labels=labels_dev,
        base_dir=paths.dataset_root / "ASVspoof2019_LA_dev" / "flac",
        algo=args.algo,
    )

    train_loader = DataLoader(train_set, batch_size=args.batch_size, num_workers=0, shuffle=True, drop_last=True)
    dev_loader = DataLoader(dev_set, batch_size=args.batch_size, num_workers=0, shuffle=False)

    model = XLSR_Transformer(args, device).to(device)
    if args.freeze_ssl:
        for param in model.ssl_model.parameters():
            param.requires_grad = False
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr, weight_decay=args.weight_decay)

    best_loss = float("inf")
    best_dev_eer = float("inf")
    not_improving = 0
    early_stopping_patience = 7

    total_progress = tqdm(range(args.num_epochs), desc="Transformer总训练进度", unit="epoch")
    for epoch in total_progress:
        if not_improving >= early_stopping_patience:
            print(f"Early stopping: no improvement for {early_stopping_patience} epochs")
            break

        epoch_label = f"Epoch {epoch}"
        print(f"######## Transformer {epoch_label} ########")
        train_loss, train_acc, *_ = train_epoch_with_progress(train_loader, model, optimizer, device, epoch_label)
        val_loss, val_acc, *_memory, dev_eer, dev_eer_threshold = evaluate_accuracy_with_progress(dev_loader, model, device, epoch_label)
        save_epoch_summary(output_root, epoch, train_loss, train_acc, val_loss, val_acc, dev_eer, dev_eer_threshold)

        if dev_eer < best_dev_eer:
            best_dev_eer = dev_eer
            best_loss = val_loss
            torch.save(copy.deepcopy(model.state_dict()), output_root / "best.pth")
            not_improving = 0
            print("New best Transformer epoch by dev EER")
        else:
            not_improving += 1

        total_progress.set_postfix(train_loss=f"{train_loss:.4f}", val_loss=f"{val_loss:.4f}", dev_eer=f"{dev_eer:.4f}", best_eer=f"{best_dev_eer:.4f}")
        print(f"Transformer Epoch {epoch} - train_loss={train_loss:.4f} train_acc={train_acc:.4f} val_loss={val_loss:.4f} val_acc={val_acc:.4f} dev_eer={dev_eer:.4f}")
        print(f"best dev_eer so far: {best_dev_eer:.4f}")

    plots = write_training_plots(output_root)
    if plots:
        print("[PLOTS] generated:")
        for name, path in plots.items():
            print(f"  {name}: {path}")


if __name__ == "__main__":
    main()
