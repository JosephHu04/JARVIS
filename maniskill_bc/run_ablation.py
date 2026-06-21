from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


MODES = ["rgb", "degraded_depth", "multimodal"]


def parse_args():
    parser = argparse.ArgumentParser(description="Run the three ManiSkill BC ablation experiments in sequence.")
    parser.add_argument("--data-path", required=True, help="Converted HDF5 demonstration file.")
    parser.add_argument("--runs-dir", default="maniskill_bc/runs/ablation", help="Directory for all ablation outputs.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--python-exe",
        default=sys.executable,
        help="Python executable to use for subprocess training/evaluation calls.",
    )
    return parser.parse_args()


def _run_command(command: list[str], cwd: Path):
    print("[maniskill_bc] Running:", " ".join(command))
    completed = subprocess.run(command, cwd=str(cwd), check=True, text=True, capture_output=True)
    if completed.stdout:
        print(completed.stdout)
    if completed.stderr:
        print(completed.stderr)
    return completed


def main():
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    runs_dir = Path(args.runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)

    report = {}
    for mode in MODES:
        mode_dir = runs_dir / mode
        mode_dir.mkdir(parents=True, exist_ok=True)

        train_cmd = [
            args.python_exe,
            "-m",
            "maniskill_bc.train_bc",
            "--data-path",
            args.data_path,
            "--output-dir",
            str(mode_dir),
            "--observation-mode",
            mode,
            "--epochs",
            str(args.epochs),
            "--batch-size",
            str(args.batch_size),
            "--learning-rate",
            str(args.learning_rate),
            "--seed",
            str(args.seed),
        ]
        _run_command(train_cmd, cwd=repo_root)

        checkpoint_path = mode_dir / "best_model.pt"
        metrics_path = mode_dir / "metrics.json"
        eval_cmd = [
            args.python_exe,
            "-m",
            "maniskill_bc.evaluate_bc",
            "--data-path",
            args.data_path,
            "--checkpoint",
            str(checkpoint_path),
            "--observation-mode",
            mode,
            "--batch-size",
            str(args.batch_size),
            "--seed",
            str(args.seed),
            "--output-json",
            str(metrics_path),
        ]
        _run_command(eval_cmd, cwd=repo_root)
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        report[mode] = metrics

    report_path = runs_dir / "ablation_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"report_path": str(report_path), "modes": MODES}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
