from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from maniskill_bc.pickcube_dataset import PickCubeDatasetConfig, PickCubeTrajectoryDataset
from maniskill_bc.teacher_policy import GaussianCNNPolicy


def parse_args():
    parser = argparse.ArgumentParser(description="Teacher-style behavior cloning for ManiSkill PickCube on Colab.")
    parser.add_argument("--h5-path", required=True, help="Path to trajectory.rgbd.pd_joint_delta_pos.physx_cpu.h5")
    parser.add_argument("--output-dir", default="maniskill_bc/checkpoints/teacher_bc_pickcube")
    parser.add_argument("--observation-mode", choices=["rgb", "degraded_depth", "multimodal"], default="multimodal")
    parser.add_argument("--camera-name", default="base_camera")
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--drop-prob", type=float, default=0.30)
    parser.add_argument("--noise-std", type=float, default=0.05)
    parser.add_argument("--train-split", type=float, default=0.9)
    return parser.parse_args()


def evaluate(model, loader, device):
    model.eval()
    nll_losses = []
    maes = []
    with torch.no_grad():
        for batch in loader:
            observations = batch["observation"].to(device)
            actions = batch["action"].to(device)
            nll = -model.log_prob(observations, actions).mean()
            pred = model.act(observations, deterministic=True)
            mae = torch.mean(torch.abs(pred - actions))
            nll_losses.append(nll.item())
            maes.append(mae.item())
    return {
        "nll": sum(nll_losses) / max(len(nll_losses), 1),
        "mae": sum(maes) / max(len(maes), 1),
    }


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = PickCubeTrajectoryDataset(
        PickCubeDatasetConfig(
            h5_path=args.h5_path,
            observation_mode=args.observation_mode,
            image_size=args.image_size,
            drop_prob=args.drop_prob,
            noise_std=args.noise_std,
            seed=args.seed,
            camera_name=args.camera_name,
        )
    )

    train_size = int(len(dataset) * args.train_split)
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(
        dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(args.seed),
    )
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    sample = dataset[0]
    input_channels = sample["observation"].shape[0]
    action_dim = sample["action"].shape[0]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GaussianCNNPolicy(input_channels=input_channels, action_dim=action_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    best_val_nll = float("inf")
    history = []
    for epoch in range(args.epochs):
        model.train()
        epoch_losses = []
        epoch_maes = []
        for batch in tqdm(train_loader, desc=f"teacher-bc epoch {epoch + 1}/{args.epochs}"):
            observations = batch["observation"].to(device)
            actions = batch["action"].to(device)
            optimizer.zero_grad()
            loss = -model.log_prob(observations, actions).mean()
            pred = model.act(observations, deterministic=True)
            mae = torch.mean(torch.abs(pred - actions))
            loss.backward()
            optimizer.step()
            epoch_losses.append(loss.item())
            epoch_maes.append(mae.item())

        train_nll = sum(epoch_losses) / max(len(epoch_losses), 1)
        train_mae = sum(epoch_maes) / max(len(epoch_maes), 1)
        val_metrics = evaluate(model, val_loader, device)
        record = {
            "epoch": epoch + 1,
            "train_nll": train_nll,
            "train_mae": train_mae,
            "val_nll": val_metrics["nll"],
            "val_mae": val_metrics["mae"],
        }
        history.append(record)
        print(
            "Epoch {epoch:02d} | train_nll={train_nll:.4f} train_mae={train_mae:.4f} "
            "val_nll={val_nll:.4f} val_mae={val_mae:.4f}".format(**record)
        )

        if val_metrics["nll"] < best_val_nll:
            best_val_nll = val_metrics["nll"]
            torch.save(model.state_dict(), output_dir / "best_model.pt")

    (output_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (output_dir / "config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    print(json.dumps({"best_val_nll": best_val_nll, "output_dir": str(output_dir)}, indent=2))


if __name__ == "__main__":
    main()
