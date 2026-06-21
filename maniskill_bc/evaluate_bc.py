import argparse
import json

import torch
from torch.utils.data import DataLoader

from maniskill_bc.dataset import DatasetConfig, ManiSkillDemoDataset
from maniskill_bc.model import SmallBCPolicy


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a minimal BC policy on converted ManiSkill demonstrations.")
    parser.add_argument("--data-path", required=True, help="Converted HDF5 demonstration file.")
    parser.add_argument("--checkpoint", required=True, help="Path to a trained PyTorch checkpoint.")
    parser.add_argument("--observation-mode", choices=["rgb", "degraded_depth", "multimodal"], default="multimodal")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--grasp-point-threshold",
        type=float,
        default=0.03,
        help="Distance threshold for counting grasp-point predictions as successful when labels exist.",
    )
    parser.add_argument("--output-json", default=None, help="Optional path to save metrics as JSON.")
    return parser.parse_args()


def main():
    args = parse_args()
    dataset = ManiSkillDemoDataset(
        DatasetConfig(
            data_path=args.data_path,
            observation_mode=args.observation_mode,
            seed=args.seed,
        )
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    sample = dataset[0]
    input_channels = sample["observation"].shape[0]
    action_dim = sample["action"].shape[0]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = SmallBCPolicy(input_channels=input_channels, action_dim=action_dim).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()

    abs_errors = []
    grasp_point_errors = []
    grasp_success_targets = []
    lift_success_targets = []

    with torch.no_grad():
        for batch in loader:
            observations = batch["observation"].to(device)
            actions = batch["action"].to(device)
            predictions = model(observations)
            abs_errors.append(torch.mean(torch.abs(predictions - actions), dim=1).cpu())

            if "grasp_point" in batch:
                grasp_point_target = batch["grasp_point"]
                pred_grasp_point = predictions[:, : grasp_point_target.shape[1]].cpu()
                grasp_point_errors.append(torch.norm(pred_grasp_point - grasp_point_target, dim=1))
            if "grasp_success" in batch:
                grasp_success_targets.append(batch["grasp_success"].cpu())
            if "lift_success" in batch:
                lift_success_targets.append(batch["lift_success"].cpu())

    mean_abs_error = torch.cat(abs_errors).mean().item()
    metrics = {
        "mean_action_mae": round(mean_abs_error, 6),
        "observation_mode": args.observation_mode,
        "dataset_size": len(dataset),
    }
    if grasp_point_errors:
        grasp_point_errors = torch.cat(grasp_point_errors)
        metrics["mean_grasp_point_error"] = round(grasp_point_errors.mean().item(), 6)
        metrics["grasp_point_success_rate"] = round(
            (grasp_point_errors <= args.grasp_point_threshold).float().mean().item(),
            6,
        )
    if grasp_success_targets:
        metrics["grasp_success_rate_reference"] = round(torch.cat(grasp_success_targets).float().mean().item(), 6)
    if lift_success_targets:
        metrics["lift_success_rate_reference"] = round(torch.cat(lift_success_targets).float().mean().item(), 6)

    metrics_json = json.dumps(metrics, indent=2)
    if args.output_json:
        with open(args.output_json, "w", encoding="utf-8") as file:
            file.write(metrics_json)
    print(metrics_json)


if __name__ == "__main__":
    main()
