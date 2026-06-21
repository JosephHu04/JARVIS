from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert raw ManiSkill demonstration files into the simplified HDF5 format used by this repo."
    )
    parser.add_argument("--input-h5", required=True, help="Path to the raw ManiSkill trajectory/demo HDF5 file.")
    parser.add_argument("--output-h5", required=True, help="Path to the converted output HDF5 file.")
    parser.add_argument(
        "--metadata-json",
        default=None,
        help="Optional ManiSkill JSON metadata file. It is copied into the output for traceability.",
    )
    parser.add_argument(
        "--rgb-key-candidates",
        nargs="+",
        default=[
            "obs/rgb",
            "observations/rgb",
            "rgb",
            "obs_rgb",
            "sensor_data/base_camera/rgb",
            "sensor_data/hand_camera/rgb",
        ],
        help="Ordered candidate dataset paths for RGB observations.",
    )
    parser.add_argument(
        "--depth-key-candidates",
        nargs="+",
        default=[
            "obs/depth",
            "observations/depth",
            "depth",
            "obs_depth",
            "sensor_data/base_camera/depth",
            "sensor_data/hand_camera/depth",
        ],
        help="Ordered candidate dataset paths for depth observations.",
    )
    parser.add_argument(
        "--action-key-candidates",
        nargs="+",
        default=["actions", "action", "act"],
        help="Ordered candidate dataset paths for actions.",
    )
    parser.add_argument(
        "--success-key-candidates",
        nargs="+",
        default=["success", "grasp_success", "infos/success"],
        help="Ordered candidate dataset paths for success labels.",
    )
    parser.add_argument(
        "--grasp-point-key-candidates",
        nargs="+",
        default=["grasp_point", "target_point", "infos/grasp_point"],
        help="Ordered candidate dataset paths for grasp-point labels.",
    )
    return parser.parse_args()


def _resolve_dataset(group: h5py.Group, path_candidates: list[str]):
    for candidate in path_candidates:
        current = group
        found = True
        for part in candidate.split("/"):
            if not part:
                continue
            if part not in current:
                found = False
                break
            current = current[part]
        if found and isinstance(current, h5py.Dataset):
            return current[()]
    return None


def _iter_episode_groups(handle: h5py.File):
    for name, item in handle.items():
        if isinstance(item, h5py.Group):
            yield name, item


def _ensure_channel_last(array: np.ndarray):
    if array is None:
        return None
    array = np.asarray(array)
    if array.ndim == 4 and array.shape[1] in (1, 3, 4) and array.shape[-1] not in (1, 3, 4):
        array = np.transpose(array, (0, 2, 3, 1))
    if array.ndim == 3 and array.shape[0] in (1, 3, 4) and array.shape[-1] not in (1, 3, 4):
        array = np.transpose(array, (1, 2, 0))
    return array


def _broadcast_label(label: np.ndarray | None, num_steps: int):
    if label is None:
        return None
    label = np.asarray(label)
    if label.shape[0] == num_steps:
        return label
    if label.ndim == 0:
        return np.repeat(label[None], num_steps, axis=0)
    return np.repeat(label.reshape(1, *label.shape), num_steps, axis=0)


def main():
    args = parse_args()
    input_path = Path(args.input_h5)
    output_path = Path(args.output_h5)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    episode_count = 0
    sample_count = 0
    conversion_manifest = {
        "input_h5": str(input_path),
        "metadata_json": args.metadata_json,
        "episodes": [],
    }

    with h5py.File(input_path, "r") as src, h5py.File(output_path, "w") as dst:
        for episode_name, group in _iter_episode_groups(src):
            rgb = _resolve_dataset(group, args.rgb_key_candidates)
            actions = _resolve_dataset(group, args.action_key_candidates)
            if rgb is None or actions is None:
                continue

            depth = _resolve_dataset(group, args.depth_key_candidates)
            success = _resolve_dataset(group, args.success_key_candidates)
            grasp_point = _resolve_dataset(group, args.grasp_point_key_candidates)

            rgb = _ensure_channel_last(rgb)
            depth = _ensure_channel_last(depth)
            actions = np.asarray(actions)
            num_steps = min(len(rgb), len(actions))

            rgb = rgb[:num_steps]
            actions = actions[:num_steps]
            if depth is not None:
                depth = depth[:num_steps]

            success = _broadcast_label(success, num_steps)
            if success is not None:
                success = success.astype(np.float32)
            grasp_point = _broadcast_label(grasp_point, num_steps)

            episode_group = dst.create_group(episode_name)
            episode_group.create_dataset("rgb", data=rgb, compression="gzip")
            if depth is not None:
                episode_group.create_dataset("depth", data=depth, compression="gzip")
            episode_group.create_dataset("actions", data=actions, compression="gzip")
            if success is not None:
                episode_group.create_dataset("grasp_success", data=success, compression="gzip")
                episode_group.create_dataset("lift_success", data=success, compression="gzip")
            if grasp_point is not None:
                episode_group.create_dataset("grasp_point", data=grasp_point, compression="gzip")

            conversion_manifest["episodes"].append(
                {
                    "episode_name": episode_name,
                    "num_steps": int(num_steps),
                    "has_depth": depth is not None,
                    "has_success": success is not None,
                    "has_grasp_point": grasp_point is not None,
                }
            )
            episode_count += 1
            sample_count += int(num_steps)

        if args.metadata_json:
            metadata_path = Path(args.metadata_json)
            if metadata_path.exists():
                dst.attrs["metadata_json"] = metadata_path.read_text(encoding="utf-8")

        dst.attrs["conversion_manifest"] = json.dumps(conversion_manifest, ensure_ascii=False)

    summary = {
        "output_h5": str(output_path),
        "episodes_written": episode_count,
        "samples_written": sample_count,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
