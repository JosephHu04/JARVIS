import argparse
import json
from pathlib import Path

from coppeliasim_eval import PRESET_CONFIGS, create_runner


def parse_args():
    parser = argparse.ArgumentParser(description="Run UR5 pick-and-place demo or batch evaluation in CoppeliaSim.")
    parser.add_argument("--episodes", type=int, default=1, help="Number of episodes to run.")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed for reproducible cup placement.")
    parser.add_argument(
        "--preset",
        choices=sorted(PRESET_CONFIGS),
        default="default",
        help="Motion preset for the grasp template.",
    )
    parser.add_argument(
        "--sweep-presets",
        action="store_true",
        help="Evaluate all built-in presets sequentially.",
    )
    parser.add_argument(
        "--output-dir",
        default="results/coppeliasim",
        help="Directory where JSONL episode logs and summaries are saved.",
    )
    parser.add_argument(
        "--fixed-cup-x",
        type=float,
        default=None,
        help="Optional fixed X position for the cup.",
    )
    parser.add_argument(
        "--fixed-cup-y",
        type=float,
        default=None,
        help="Optional fixed Y position for the cup.",
    )
    parser.add_argument(
        "--skip-place",
        action="store_true",
        help="Only evaluate grasp and lift, skip the placement stage.",
    )
    parser.add_argument(
        "--model-path",
        default="machine_learning/cup_position_model.h5",
        help="Path to the Keras cup-position model.",
    )
    parser.add_argument(
        "--speedup",
        type=float,
        default=1.0,
        help="Global motion speed multiplier for CoppeliaSim evaluation. Values > 1 run faster.",
    )
    return parser.parse_args()


def run_preset(args, preset_name):
    preset_output_dir = Path(args.output_dir) / preset_name
    runner = create_runner(
        preset=preset_name,
        model_path=args.model_path,
        output_dir=preset_output_dir,
        speedup=args.speedup,
    )
    results = []
    target_xy = None
    if args.fixed_cup_x is not None and args.fixed_cup_y is not None:
        target_xy = (args.fixed_cup_x, args.fixed_cup_y)

    for episode_index in range(args.episodes):
        seed = None if target_xy is not None else args.seed + episode_index
        result = runner.run_episode(
            episode_index=episode_index,
            seed=seed,
            target_xy=target_xy,
            execute_place=not args.skip_place,
        )
        runner.append_result(result)
        results.append(result)
        print(
            "[UR5] Episode {idx}: success={success} lift={lift} place={place} "
            "pred_error_cm={pred:.2f} failure={failure}".format(
                idx=episode_index,
                success=result.success,
                lift=result.lift_success,
                place=result.place_success,
                pred=result.prediction_error_cm,
                failure=result.failure_type,
            )
        )
    summary = runner.summarize(results)
    print("[UR5] Summary for preset '{}':".format(preset_name))
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def main():
    args = parse_args()
    presets = sorted(PRESET_CONFIGS) if args.sweep_presets else [args.preset]
    combined = {}
    for preset_name in presets:
        combined[preset_name] = run_preset(args, preset_name)
    if len(combined) > 1:
        print("[UR5] Combined preset summary:")
        print(json.dumps(combined, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
