import json
import math
import statistics
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from ur5 import UR5

PI = math.pi


@dataclass
class WorkspaceBounds:
    min_x: float = -0.24
    max_x: float = 0.10
    min_y: float = -0.83
    max_y: float = -0.55
    min_z: float = 0.0
    max_z: float = 0.20
    edge_margin: float = 0.02

    def validate(self, point: np.ndarray):
        point = np.asarray(point, dtype=np.float64)
        reasons = []
        if not (self.min_x <= point[0] <= self.max_x):
            reasons.append("x_out_of_workspace")
        if not (self.min_y <= point[1] <= self.max_y):
            reasons.append("y_out_of_workspace")
        if not (self.min_z <= point[2] <= self.max_z):
            reasons.append("z_out_of_workspace")
        if point[0] - self.min_x < self.edge_margin or self.max_x - point[0] < self.edge_margin:
            reasons.append("x_too_close_to_edge")
        if point[1] - self.min_y < self.edge_margin or self.max_y - point[1] < self.edge_margin:
            reasons.append("y_too_close_to_edge")
        return len(reasons) == 0, reasons


@dataclass
class GraspMotionConfig:
    camera_pose: tuple = (-0.10, -0.55, 0.40)
    camera_rot: tuple = (PI, 0.0, PI / 2)
    camera_wrist: str = "up"
    approach_offset: tuple = (0.0, 0.20, 0.020)
    grasp_offset: tuple = (0.0, 0.018, 0.017)
    lift_offset: tuple = (0.0, 0.018, 0.060)
    grasp_rot: tuple = (PI / 2, 0.0, -PI / 2)
    grasp_wrist: str = "down"
    approach_duration: float = 4.0
    descend_duration: float = 6.0
    lift_duration: float = 4.0
    place_pose: tuple = (0.40, 0.00, 0.06)
    place_pre_pose: tuple = (0.40, 0.00, 0.09)
    retreat_pose: tuple = (0.40, 0.10, 0.20)
    place_rot: tuple = (PI / 2, 0.0, -PI / 2)
    place_wrist: str = "up"
    transport_duration: float = 10.0
    open_wait_time: float = 1.5
    close_wait_time: float = 1.4
    close_primary_velocity: float = -0.01
    close_secondary_velocity: float = -0.04
    open_primary_velocity: float = 0.04
    open_secondary_velocity: float = 0.02
    post_grasp_pause: float = 0.6
    placement_pause: float = 1.0
    prediction_error_threshold_cm: float = 3.0
    approach_error_threshold_cm: float = 2.5
    lift_success_height_delta: float = 0.025
    placement_xy_threshold_cm: float = 6.0
    ee_to_cup_threshold_cm: float = 8.0


PRESET_CONFIGS = {
    "default": GraspMotionConfig(),
    "cautious": GraspMotionConfig(
        approach_offset=(0.0, 0.22, 0.03),
        grasp_offset=(0.0, 0.020, 0.018),
        lift_offset=(0.0, 0.020, 0.080),
        descend_duration=7.0,
        lift_duration=5.0,
        close_wait_time=1.6,
        post_grasp_pause=0.8,
    ),
    "tight": GraspMotionConfig(
        approach_offset=(0.0, 0.17, 0.015),
        grasp_offset=(0.0, 0.014, 0.016),
        lift_offset=(0.0, 0.014, 0.050),
        descend_duration=5.0,
        close_wait_time=1.2,
    ),
    "fast_eval": GraspMotionConfig(
        approach_offset=(0.0, 0.16, 0.018),
        grasp_offset=(0.0, 0.012, 0.014),
        lift_offset=(0.0, 0.012, 0.060),
        approach_duration=2.0,
        descend_duration=3.4,
        lift_duration=2.8,
        transport_duration=4.0,
        open_wait_time=0.6,
        close_wait_time=1.1,
        post_grasp_pause=0.35,
        placement_pause=0.2,
        prediction_error_threshold_cm=3.5,
        approach_error_threshold_cm=3.0,
        ee_to_cup_threshold_cm=9.0,
    ),
}


@dataclass
class EpisodeResult:
    episode_index: int
    seed: int | None
    preset: str
    actual_cup_position: list[float]
    predicted_cup_position: list[float]
    pixel_prediction: list[int]
    prediction_error_cm: float
    pre_grasp_valid: bool
    pre_grasp_reasons: list[str]
    end_effector_before_close: list[float]
    end_effector_after_lift: list[float]
    cup_position_after_lift: list[float]
    cup_position_after_place: list[float]
    end_effector_to_cup_cm: float
    lift_success: bool
    place_success: bool
    success: bool
    failure_type: str
    stage_durations_sec: dict = field(default_factory=dict)


class PickAndPlaceRunner:
    def __init__(
        self,
        robot: UR5,
        workspace: WorkspaceBounds | None = None,
        motion: GraspMotionConfig | None = None,
        preset_name: str = "default",
        output_dir: str | Path = "results/coppeliasim",
        speedup: float = 1.0,
    ):
        self.robot = robot
        self.workspace = workspace or WorkspaceBounds()
        self.motion = motion or PRESET_CONFIGS[preset_name]
        self.preset_name = preset_name
        if speedup <= 0:
            raise ValueError("speedup must be greater than 0.")
        self.speedup = speedup
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.episodes_path = self.output_dir / "episodes.jsonl"
        self.summary_path = self.output_dir / "summary.json"

    def _scale_time(self, duration_sec: float):
        # Keep a small floor so overly aggressive speedups do not collapse pauses to zero.
        return max(0.05, duration_sec / self.speedup)

    def _move_to_pose(self, position, rotation, wrist, duration):
        t0 = time.perf_counter()
        self.robot.move_to_pose(
            np.array(position, dtype=np.float64),
            np.array(rotation, dtype=np.float64),
            wrist=wrist,
            duration=self._scale_time(duration),
        )
        return time.perf_counter() - t0

    def _classify_failure(self, result: EpisodeResult):
        if not result.pre_grasp_valid:
            return "pre_grasp_validation_failed"
        if result.prediction_error_cm > self.motion.prediction_error_threshold_cm:
            return "localization_error"
        if not result.lift_success:
            ee_error_cm = np.linalg.norm(
                np.asarray(result.end_effector_before_close) - np.asarray(result.predicted_cup_position)
            ) * 100.0
            if ee_error_cm > self.motion.approach_error_threshold_cm:
                return "approach_pose_error"
            if result.end_effector_to_cup_cm > self.motion.ee_to_cup_threshold_cm:
                return "gripper_close_failure"
            return "lift_slip"
        if result.lift_success and not result.place_success:
            return "placement_failure"
        return "success"

    def run_episode(self, episode_index=0, seed=None, target_xy=None, execute_place=True):
        motion = self.motion
        stage_durations = {}

        stage_durations["move_to_camera_pose"] = self._move_to_pose(
            motion.camera_pose,
            motion.camera_rot,
            motion.camera_wrist,
            motion.approach_duration,
        )

        self.robot.open_gripper(
            primary_velocity=motion.open_primary_velocity,
            secondary_velocity=motion.open_secondary_velocity,
            wait_time=self._scale_time(motion.open_wait_time),
        )
        actual_cup_position = self.robot.move_cup(seed=seed, target_xy=target_xy)
        prediction_debug = self.robot.predict(return_debug=True)
        predicted_cup_position = prediction_debug["predicted_position"]
        pixel_prediction = prediction_debug["pixel_prediction"]
        prediction_error_cm = np.linalg.norm(actual_cup_position - predicted_cup_position) * 100.0

        pre_grasp_valid, pre_grasp_reasons = self.workspace.validate(predicted_cup_position)

        approach_target = predicted_cup_position + np.array(motion.approach_offset, dtype=np.float64)
        grasp_target = predicted_cup_position + np.array(motion.grasp_offset, dtype=np.float64)
        lift_target = predicted_cup_position + np.array(motion.lift_offset, dtype=np.float64)

        if pre_grasp_valid:
            stage_durations["pre_grasp"] = self._move_to_pose(
                approach_target,
                motion.grasp_rot,
                motion.grasp_wrist,
                motion.approach_duration,
            )
            stage_durations["descend"] = self._move_to_pose(
                grasp_target,
                motion.grasp_rot,
                motion.grasp_wrist,
                motion.descend_duration,
            )
            end_effector_before_close = self.robot.get_end_effector_position()
            close_t0 = time.perf_counter()
            self.robot.close_gripper(
                primary_velocity=motion.close_primary_velocity,
                secondary_velocity=motion.close_secondary_velocity,
                wait_time=self._scale_time(motion.close_wait_time),
            )
            time.sleep(self._scale_time(motion.post_grasp_pause))
            stage_durations["close_gripper"] = time.perf_counter() - close_t0
            stage_durations["lift"] = self._move_to_pose(
                lift_target,
                motion.grasp_rot,
                motion.grasp_wrist,
                motion.lift_duration,
            )
        else:
            end_effector_before_close = self.robot.get_end_effector_position()

        cup_position_after_lift = self.robot.get_cup_position()
        end_effector_after_lift = self.robot.get_end_effector_position()
        end_effector_to_cup_cm = np.linalg.norm(end_effector_after_lift - cup_position_after_lift) * 100.0
        lift_success = (
            pre_grasp_valid
            and (cup_position_after_lift[2] - actual_cup_position[2]) >= motion.lift_success_height_delta
        )

        place_success = False
        if execute_place and lift_success:
            stage_durations["pre_place"] = self._move_to_pose(
                motion.place_pre_pose,
                motion.place_rot,
                motion.place_wrist,
                motion.transport_duration,
            )
            stage_durations["place"] = self._move_to_pose(
                motion.place_pose,
                motion.place_rot,
                motion.place_wrist,
                motion.approach_duration,
            )
            open_t0 = time.perf_counter()
            self.robot.open_gripper(
                primary_velocity=motion.open_primary_velocity,
                secondary_velocity=motion.open_secondary_velocity,
                wait_time=self._scale_time(motion.open_wait_time),
            )
            time.sleep(self._scale_time(motion.placement_pause))
            stage_durations["open_gripper"] = time.perf_counter() - open_t0
            stage_durations["retreat"] = self._move_to_pose(
                motion.retreat_pose,
                motion.place_rot,
                motion.place_wrist,
                motion.approach_duration,
            )
            cup_position_after_place = self.robot.get_cup_position()
            placement_target = np.array(motion.place_pose, dtype=np.float64)
            placement_xy_error_cm = np.linalg.norm(cup_position_after_place[:2] - placement_target[:2]) * 100.0
            place_success = placement_xy_error_cm <= motion.placement_xy_threshold_cm
        else:
            cup_position_after_place = self.robot.get_cup_position()

        stage_durations["return_to_camera_pose"] = self._move_to_pose(
            motion.camera_pose,
            motion.camera_rot,
            motion.camera_wrist,
            motion.approach_duration,
        )

        result = EpisodeResult(
            episode_index=episode_index,
            seed=seed,
            preset=self.preset_name,
            actual_cup_position=actual_cup_position.tolist(),
            predicted_cup_position=predicted_cup_position.tolist(),
            pixel_prediction=pixel_prediction.tolist(),
            prediction_error_cm=prediction_error_cm,
            pre_grasp_valid=pre_grasp_valid,
            pre_grasp_reasons=pre_grasp_reasons,
            end_effector_before_close=end_effector_before_close.tolist(),
            end_effector_after_lift=end_effector_after_lift.tolist(),
            cup_position_after_lift=cup_position_after_lift.tolist(),
            cup_position_after_place=cup_position_after_place.tolist(),
            end_effector_to_cup_cm=end_effector_to_cup_cm,
            lift_success=lift_success,
            place_success=place_success,
            success=lift_success and (place_success if execute_place else True),
            failure_type="pending",
            stage_durations_sec={k: round(v, 4) for k, v in stage_durations.items()},
        )
        result.failure_type = self._classify_failure(result)
        return result

    def append_result(self, result: EpisodeResult):
        def _json_default(obj):
            if isinstance(obj, np.bool_):
                return bool(obj)
            if isinstance(obj, np.integer):
                return int(obj)
            if isinstance(obj, np.floating):
                return float(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            raise TypeError(f"Object of type {obj.__class__.__name__} is not JSON serializable")

        with self.episodes_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(asdict(result), ensure_ascii=False, default=_json_default) + "\n")

    def summarize(self, results: list[EpisodeResult]):
        success_rate = sum(1 for result in results if result.success) / max(len(results), 1)
        lift_rate = sum(1 for result in results if result.lift_success) / max(len(results), 1)
        placement_rate = sum(1 for result in results if result.place_success) / max(len(results), 1)
        by_failure_type = {}
        for result in results:
            by_failure_type[result.failure_type] = by_failure_type.get(result.failure_type, 0) + 1
        summary = {
            "preset": self.preset_name,
            "episodes": len(results),
            "success_rate": round(success_rate, 4),
            "lift_success_rate": round(lift_rate, 4),
            "placement_success_rate": round(placement_rate, 4),
            "mean_prediction_error_cm": round(
                statistics.fmean(result.prediction_error_cm for result in results), 4
            ) if results else None,
            "mean_end_effector_to_cup_cm": round(
                statistics.fmean(result.end_effector_to_cup_cm for result in results), 4
            ) if results else None,
            "failure_breakdown": by_failure_type,
        }
        with self.summary_path.open("w", encoding="utf-8") as file:
            json.dump(summary, file, indent=2, ensure_ascii=False)
        return summary


def create_runner(
    preset="default",
    model_path="machine_learning/cup_position_model.h5",
    output_dir="results/coppeliasim",
    speedup=1.0,
):
    if preset not in PRESET_CONFIGS:
        raise ValueError(f"Unknown preset '{preset}'. Available presets: {sorted(PRESET_CONFIGS)}")
    robot = UR5(model_path=model_path)
    return PickAndPlaceRunner(
        robot=robot,
        motion=PRESET_CONFIGS[preset],
        preset_name=preset,
        output_dir=output_dir,
        speedup=speedup,
    )
