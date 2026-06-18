"""Minimal LA-first baseline runner for the Fake-Mamba project.

This wrapper keeps the original cite/Fake-Mamba code mostly intact while
providing local-path configuration, model selection, and simple smoke-test
friendly commands for inference-first research work.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.config.research_config import (
    CITE_DIR,
    detect_device,
    describe_missing_prereqs,
    ensure_runtime_dirs,
    get_research_paths,
)


def parse_args() -> argparse.Namespace:
    def __init__(self, emb_size: int, heads: int, kernel_size: int, num_encoders: int, xlsr_path: str | None):
        self.emb_size = emb_size
        self.heads = heads
        self.kernel_size = kernel_size
        self.num_encoders = num_encoders
        self.FT_W2V = True
        self.seed = 1234
        self.xlsr_path = xlsr_path



def build_model(model_name: str, args: ArgsNamespace, device: str):
    if model_name == "transformer":
        return XLSR_Transformer(args, device)
    return Fake_Mamba(args, device)



def default_eval_protocol(protocols_dir: Path) -> Path:
    return protocols_dir / "ASVspoof2019.LA.cm.eval.trl.txt"



def default_eval_audio_dir(audio_root: Path) -> Path:
    return audio_root / "ASVspoof2019_LA_eval"



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Minimal Fake-Mamba baseline runner")
    parser.add_argument("--model", choices=["mamba", "transformer"], default="mamba")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--emb-size", type=int, default=144)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--kernel-size", type=int, default=31)
    parser.add_argument("--num-encoders", type=int, default=7)
    parser.add_argument("--protocol-file", type=Path, default=None)
    parser.add_argument("--audio-dir", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--score-file", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()



def main() -> int:
    cli_args = parse_args()
    paths = get_research_paths()
    ensure_runtime_dirs(paths)

    missing = describe_missing_prereqs(paths)
    if missing:
        print("Missing prerequisites:")
        for item in missing:
            print(f"- {item}")
        if cli_args.dry_run:
            return 0
        print("\nFix the items above or use --dry-run to only inspect configuration.")
        return 1

    protocol_file = (cli_args.protocol_file or default_eval_protocol(paths.protocols_dir)).resolve()
    audio_dir = (cli_args.audio_dir or default_eval_audio_dir(paths.audio_root)).resolve()
    score_file = cli_args.score_file or (paths.score_dir / f"{cli_args.model}_la_eval_scores.txt")
    score_file = score_file.resolve()

    print("Resolved configuration:")
    print(f"- model: {cli_args.model}")
    print(f"- device: {detect_device(cli_args.device)}")
    print(f"- protocol_file: {protocol_file}")
    print(f"- audio_dir: {audio_dir}")
    print(f"- checkpoint: {cli_args.checkpoint}")
    print(f"- score_file: {score_file}")
    print(f"- xlsr_path: {paths.pretrained_xlsr_path}")

    if cli_args.dry_run:
        return 0

    if not protocol_file.exists():
        raise FileNotFoundError(f"Protocol file not found: {protocol_file}")
    if not audio_dir.exists():
        raise FileNotFoundError(f"Audio directory not found: {audio_dir}")

    import torch

    sys.path.insert(0, str(CITE_DIR))
    from data_utils import Dataset_fixed_eval  # type: ignore  # noqa: E402
    from main_fixed_len import produce_fixed_evaluation_file  # type: ignore  # noqa: E402
    from model import Fake_Mamba, XLSR_Transformer  # type: ignore  # noqa: E402
    from utils import read_metadata, reproducibility  # type: ignore  # noqa: E402

    reproducibility(cli_args.seed)
    device = detect_device(cli_args.device)
    model_args = ArgsNamespace(
        emb_size=cli_args.emb_size,
        heads=cli_args.heads,
        kernel_size=cli_args.kernel_size,
        num_encoders=cli_args.num_encoders,
        xlsr_path=str(paths.pretrained_xlsr_path) if paths.pretrained_xlsr_path else None,
    )

    model = build_model(cli_args.model, model_args, device)
    model = model.to(device)
    model.eval()

    if cli_args.checkpoint is not None:
        checkpoint = torch.load(cli_args.checkpoint, map_location=device)
        model.load_state_dict(checkpoint)
        print(f"Loaded checkpoint: {cli_args.checkpoint}")

    file_eval = read_metadata(dir_meta=str(protocol_file), is_eval=True)
    eval_set = Dataset_fixed_eval(list_IDs=file_eval, base_dir=str(audio_dir) + "/", track="LA")
    score_file.parent.mkdir(parents=True, exist_ok=True)
    score_file.write_text("")
    produce_fixed_evaluation_file(eval_set, model, device, str(score_file))
    print(f"Finished evaluation. Scores written to {score_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
