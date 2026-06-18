"""Local training entrypoint for a plain Mamba baseline with frozen XLS-R front-end.

This version avoids the unavailable upstream `Mamba0` dependency and instead
builds the baseline directly on the currently available `mamba_ssm.modules.
 mamba_simple.Mamba` implementation.

Purpose: isolate whether Mamba itself, without the PN-BiMamba design, already
explains part of the observed advantage over Transformer.

Data split discipline:
- train: ASVspoof2019_LA_train
- dev:   ASVspoof2019_LA_dev
- eval is not used for training

Hyperparameters aligned with the current pretrained scripts:
- batch_size = 20
- num_epochs = 50
- frozen XLS-R
- best checkpoint selected by dev EER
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
import torch.nn as nn
import torch.nn.functional as F
from mamba_ssm.modules.mamba_simple import Mamba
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

from src.analysis.training_plots import write_training_plots
from src.config.research_config import get_research_paths
from utils import compute_eer, read_metadata, reproducibility  # type: ignore
from model import SSLModel  # type: ignore


class PlainMambaBlock(nn.Module):
    def __init__(self, dim: int, d_state: int = 16):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.mamba = Mamba(dim, d_state)
        self.norm2 = nn.LayerNorm(dim)
        self.feed_forward = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x_norm = self.norm1(x)
        mamba_out = self.mamba(x_norm)
        mamba_out = self.norm2(mamba_out)
        ff_out = self.feed_forward(mamba_out)
        return ff_out + residual


class PlainMambaEncoder(nn.Module):
    def __init__(self, dim: int, depth: int, d_state: int = 16):
        super().__init__()
        self.layers = nn.ModuleList([PlainMambaBlock(dim, d_state=d_state) for _ in range(depth)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.layers:
            x = block(x)
        return x


class Plain_Mamba_Model(nn.Module):
    def __init__(self, args, device):
        super().__init__()
        self.device = device
        self.ssl_model = SSLModel(self.device, getattr(args, 'xlsr_path', None))
        self.LL = nn.Linear(1024, args.emb_size)
        self.first_bn = nn.BatchNorm2d(num_features=1)
        self.selu = nn.SELU(inplace=True)
        self.encoder = PlainMambaEncoder(dim=144, depth=12, d_state=16)
        self.attention_pool = nn.Linear(144, 1)
        self.fc5 = nn.Linear(144, 2)

    def forward(self, x, return_embedding=False):
        x_ssl_feat = self.ssl_model.extract_feat(x.squeeze(-1))
        x = self.LL(x_ssl_feat)
        x = x.unsqueeze(dim=1)
        x = self.first_bn(x)
        x = self.selu(x)
        x = x.squeeze(dim=1)
        x = self.encoder(x)
        attention_weights = F.softmax(self.attention_pool(x), dim=1)
        x_pooled = torch.matmul(attention_weights.transpose(-1, -2), x).squeeze(-2)
        if return_embedding:
            return self.fc5(x_pooled), x_pooled
        return self.fc5(x_pooled)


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
    train_max_memory_allocated: float,
    train_max_memory_reserved: float,
    val_max_memory_allocated: float,
    val_max_memory_reserved: float,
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
        "train_max_memory_allocated": train_max_memory_allocated,
        "train_max_memory_reserved": train_max_memory_reserved,
        "val_max_memory_allocated": val_max_memory_allocated,
        "val_max_memory_reserved": val_max_memory_reserved,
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
        comment="mamba_plain_frozen_xlsr",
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

    output_root = ROOT / "artifacts" / "training_runs" / "mamba_plain_la"
    output_root.mkdir(parents=True, exist_ok=True)

    prefix_2019 = "ASVspoof2019.LA"
    train_protocol = paths.protocols_dir / f"{prefix_2019}.cm.train.trn.txt"
    dev_protocol = paths.protocols_dir / f"{prefix_2019}.cm.dev.trl.txt"
    train_audio_dir = paths.dataset_root / "ASVspoof2019_LA_train" / "flac"
    dev_audio_dir = paths.dataset_root / "ASVspoof2019_LA_dev" / "flac"

    print("[DATA CHECK] train protocol:", train_protocol)
    print("[DATA CHECK] train audio dir:", train_audio_dir)
    print("[DATA CHECK] dev protocol:", dev_protocol)
    print("[DATA CHECK] dev audio dir:", dev_audio_dir)
    print(f"[HYPERPARAMS] batch_size={args.batch_size}, num_epochs={args.num_epochs}")
    print("[PRETRAIN] using shared XLS-R checkpoint:", args.xlsr_path)
    print("[FREEZE] freeze_ssl=True -> XLS-R frontend parameters will be frozen")

    label_trn, files_id_train = read_metadata(dir_meta=str(train_protocol), is_eval=False)
    labels_dev, files_id_dev = read_metadata(dir_meta=str(dev_protocol), is_eval=False)

    print("[SAMPLE CHECK] train sample ids:", files_id_train[:5])
    print("[SAMPLE CHECK] dev sample ids:", files_id_dev[:5])

    train_set = LocalDatasetTrain(args, files_id_train, label_trn, train_audio_dir, args.algo)
    dev_set = LocalDatasetTrain(args, files_id_dev, labels_dev, dev_audio_dir, args.algo)

    train_loader = DataLoader(train_set, batch_size=args.batch_size, num_workers=0, shuffle=True, drop_last=True)
    dev_loader = DataLoader(dev_set, batch_size=args.batch_size, num_workers=0, shuffle=False)

    model = Plain_Mamba_Model(args, device).to(device)
    if args.freeze_ssl:
        for param in model.ssl_model.parameters():
            param.requires_grad = False
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr, weight_decay=args.weight_decay)

    best_loss = float("inf")
    best_dev_eer = float("inf")
    not_improving = 0
    early_stopping_patience = 7

    total_progress = tqdm(range(args.num_epochs), desc="Plain Mamba总训练进度", unit="epoch")
    for epoch in total_progress:
        if not_improving >= early_stopping_patience:
            print(f"Early stopping: no improvement for {early_stopping_patience} epochs")
            break

        epoch_label = f"Epoch {epoch}"
        print(f"######## Plain Mamba {epoch_label} ########")
        train_loss, train_acc, train_mem_alloc, train_mem_res = train_epoch_with_progress(train_loader, model, optimizer, device, epoch_label)
        val_loss, val_acc, val_mem_alloc, val_mem_res, dev_eer, dev_eer_threshold = evaluate_accuracy_with_progress(dev_loader, model, device, epoch_label)
        save_epoch_summary(output_root, epoch, train_loss, train_acc, val_loss, val_acc, dev_eer, dev_eer_threshold, train_mem_alloc, train_mem_res, val_mem_alloc, val_mem_res)

        if dev_eer < best_dev_eer:
            best_dev_eer = dev_eer
            best_loss = val_loss
            torch.save(copy.deepcopy(model.state_dict()), output_root / "best.pth")
            not_improving = 0
            print("New best Plain Mamba epoch by dev EER")
        else:
            not_improving += 1

        total_progress.set_postfix(train_loss=f"{train_loss:.4f}", val_loss=f"{val_loss:.4f}", dev_eer=f"{dev_eer:.4f}", best_eer=f"{best_dev_eer:.4f}")
        print(f"Plain Mamba Epoch {epoch} - train_loss={train_loss:.4f} train_acc={train_acc:.4f} val_loss={val_loss:.4f} val_acc={val_acc:.4f} dev_eer={dev_eer:.4f}")
        print(f"best dev_eer so far: {best_dev_eer:.4f}")

    plots = write_training_plots(output_root)
    if plots:
        print("[PLOTS] generated:")
        for name, path in plots.items():
            print(f"  {name}: {path}")


if __name__ == "__main__":
    main()
