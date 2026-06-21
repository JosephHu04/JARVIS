import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from maniskill_bc.dataset import DatasetConfig, ManiSkillDemoDataset
from maniskill_bc.model import SmallBCPolicy


def parse_args():
    parser = argparse.ArgumentParser(description="Train a minimal behavior cloning policy on ManiSkill demonstrations.")
    parser.add_argument("--data-path", required=True, help="Converted HDF5 demonstration file.")
    parser.add_argument("--output-dir", default="maniskill_bc/checkpoints/default_run", help="Directory for model checkpoints.")
    parser.add_argument("--observation-mode", choices=["rgb", "degraded_depth", "multimodal"], default="multimodal")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-split", type=float, default=0.9)
    return parser.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = ManiSkillDemoDataset(
        DatasetConfig(
            data_path=args.data_path,
            observation_mode=args.observation_mode,
            seed=args.seed,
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

    model = SmallBCPolicy(input_channels=input_channels, action_dim=action_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    criterion = nn.MSELoss()

    best_val_loss = float("inf")
    history = []
    for epoch in range(args.epochs):
        model.train()
        train_losses = []
        for batch in tqdm(train_loader, desc=f"train epoch {epoch + 1}/{args.epochs}"):
            observations = batch["observation"].to(device)
            actions = batch["action"].to(device)
            predictions = model(observations)
            loss = criterion(predictions, actions)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        model.eval()
        val_losses = []
        with torch.no_grad():
            for batch in val_loader:
                observations = batch["observation"].to(device)
                actions = batch["action"].to(device)
                predictions = model(observations)
                loss = criterion(predictions, actions)
                val_losses.append(loss.item())

        train_loss = sum(train_losses) / max(len(train_losses), 1)
        val_loss = sum(val_losses) / max(len(val_losses), 1)
        history.append({"epoch": epoch + 1, "train_loss": train_loss, "val_loss": val_loss})

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), output_dir / "best_model.pt")

    with (output_dir / "history.json").open("w", encoding="utf-8") as file:
        json.dump(history, file, indent=2)
    with (output_dir / "config.json").open("w", encoding="utf-8") as file:
        json.dump(vars(args), file, indent=2)

    print(json.dumps({"best_val_loss": best_val_loss, "output_dir": str(output_dir)}, indent=2))


if __name__ == "__main__":
    main()
