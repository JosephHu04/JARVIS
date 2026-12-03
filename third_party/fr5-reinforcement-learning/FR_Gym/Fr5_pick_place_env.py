import math
import os
from pathlib import Path

import gymnasium as gym
import numpy as np
import pybullet as p
import pybullet_data
from gymnasium import spaces
from pybullet_utils import bullet_client
from scipy.spatial.transform import Rotation as R

from FR_Gym.reward_pick_place import pick_place_reward
from FR_Gym.visual_style import apply_jarvis_style

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
URDF_ROOT = PROJECT_ROOT / "fr5_description" / "urdf"
MUG_VISUAL_MESH = str(Path(pybullet_data.getDataPath()) / "urdf" / "mug.obj")


class FR5PickPlaceEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 30}

    def __init__(self, gui: bool = False, task_mode: str = "pick_place"):
        super().__init__()
        self.task_mode = task_mode
        self.max_steps = 160
        self.target_radius = 0.018
        self.target_height = 0.09
        self.target_half_extents = [0.016, 0.016, 0.045]
        self.target_grasp_z = 0.035
        self.table_top_z = -0.004
        self.goal_lift_height = 0.12
        self.place_success_radius = 0.04
        self.attach_distance = 0.03
        self.release_distance = 0.05
        self.ee_step = np.array([0.02, 0.02, 0.02], dtype=np.float32)
        self.ee_low = np.array([-0.20, 0.55, 0.03], dtype=np.float32)
        self.ee_high = np.array([0.20, 0.85, 0.32], dtype=np.float32)
        self.ee_pick_place_high = np.array([0.20, 0.85, 0.16], dtype=np.float32)
        self.place_center = np.array([0.0, 0.72, self.target_grasp_z], dtype=np.float32)
        self.hover_place_center = np.array([0.0, 0.72, 0.11], dtype=np.float32)
        self.gripper_open_width = 0.08
        self.gripper_closed_width = 0.02
        self.gripper_width = self.gripper_open_width
        self.constraint_id = None
        self.object_attached = False
        self.has_lifted = False
        self.step_num = 0
        self.reward = 0.0
        self.terminated = False
        self.truncated = False
        self.success = False
        self.last_pick_distance = 0.0
        self.last_place_distance = 0.0
        self.last_hover_distance = 0.0
        self.episode_count = 0
        self.ee_target_center = np.zeros(3, dtype=np.float32)
        self.has_reached_hover = False
        self.left_finger_link = 8
        self.right_finger_link = 9

        low_action = np.array([-1.0] * 4, dtype=np.float32)
        high_action = np.array([1.0] * 4, dtype=np.float32)
        self.action_space = spaces.Box(low=low_action, high=high_action, dtype=np.float32)

        obs_low = np.zeros(19, dtype=np.float32)
        obs_high = np.ones(19, dtype=np.float32)
        self.observation_space = spaces.Box(low=obs_low, high=obs_high, dtype=np.float32)

        if gui:
            self.p = bullet_client.BulletClient(connection_mode=p.GUI)
        else:
            self.p = bullet_client.BulletClient(connection_mode=p.DIRECT)
        self.p.setGravity(0, 0, -9.81)
        self.p.setAdditionalSearchPath(pybullet_data.getDataPath())
        self.init_env()

    def init_env(self) -> None:
        self.fr5 = self.p.loadURDF(
            str(URDF_ROOT / "fr5v6.urdf"),
            useFixedBase=True,
            basePosition=[0, 0, 0],
            baseOrientation=self.p.getQuaternionFromEuler([0, 0, np.pi]),
            flags=p.URDF_USE_SELF_COLLISION,
        )
        apply_jarvis_style(self.p, self.fr5)
        self.table = self.p.loadURDF(
            "table/table.urdf",
            basePosition=[0, 0.5, -0.63],
            baseOrientation=self.p.getQuaternionFromEuler([0, 0, np.pi / 2]),
        )

        self.target_collision = self.p.createCollisionShape(
            shapeType=p.GEOM_BOX,
            halfExtents=self.target_half_extents,
        )
        self.target_visual_shape = self.p.createVisualShape(
            shapeType=p.GEOM_MESH,
            fileName=MUG_VISUAL_MESH,
            meshScale=[0.45, 0.45, 0.45],
            rgbaColor=[0.86, 0.94, 1.0, 0.35],
            specularColor=[0.95, 0.95, 1.0],
        )
        self.target = self.p.createMultiBody(
            baseMass=0.05,
            baseCollisionShapeIndex=self.target_collision,
            baseVisualShapeIndex=self.target_visual_shape,
            basePosition=[0.0, 0.7, self.target_grasp_z],
        )
        self.p.changeDynamics(
            self.target,
            -1,
            lateralFriction=1.2,
            rollingFriction=0.001,
            spinningFriction=0.001,
            linearDamping=0.04,
            angularDamping=0.04,
        )

        self.place_marker = self._create_place_marker()
        self.drop_zone_parts = self._create_drop_zone()

    def _create_place_marker(self) -> int:
        visual = self.p.createVisualShape(
            shapeType=p.GEOM_CYLINDER,
            radius=self.place_success_radius,
            length=0.01,
            rgbaColor=[0.2, 0.9, 0.3, 0.6],
            specularColor=[0.2, 0.9, 0.3],
        )
        return self.p.createMultiBody(
            baseMass=0,
            baseVisualShapeIndex=visual,
            basePosition=[self.place_center[0], self.place_center[1], self.table_top_z + 0.005],
        )

    def _create_drop_zone(self) -> list[int]:
        color = [0.2, 0.9, 0.3, 0.25]
        parts = []

        def add_box(half_extents: list[float], position: list[float]) -> None:
            collision = self.p.createCollisionShape(self.p.GEOM_BOX, halfExtents=half_extents)
            visual = self.p.createVisualShape(self.p.GEOM_BOX, halfExtents=half_extents, rgbaColor=color)
            body = self.p.createMultiBody(
                baseMass=0,
                baseCollisionShapeIndex=collision,
                baseVisualShapeIndex=visual,
                basePosition=position,
            )
            parts.append(body)

        add_box([0.06, 0.06, 0.003], [self.place_center[0], self.place_center[1], self.table_top_z + 0.003])
        add_box([0.06, 0.004, 0.02], [self.place_center[0], self.place_center[1] + 0.06, self.table_top_z + 0.02])
        add_box([0.06, 0.004, 0.02], [self.place_center[0], self.place_center[1] - 0.06, self.table_top_z + 0.02])
        add_box([0.004, 0.06, 0.02], [self.place_center[0] + 0.06, self.place_center[1], self.table_top_z + 0.02])
        add_box([0.004, 0.06, 0.02], [self.place_center[0] - 0.06, self.place_center[1], self.table_top_z + 0.02])
        return parts

    def _sample_target_pose(self) -> list[float]:
        if self.task_mode == "pick":
            x = float(np.random.uniform(-0.08, 0.08))
            y = float(np.random.uniform(0.66, 0.74))
        else:
            x = float(np.random.uniform(-0.18, 0.18))
            y = float(np.random.uniform(0.62, 0.78))
        return [x, y, self.target_grasp_z]

    def _get_joint_angles(self) -> np.ndarray:
        joint_angles = []
        for i in [1, 2, 3, 4, 5, 6]:
            joint_info = self.p.getJointState(self.fr5, i)
            joint_angles.append(joint_info[0])
        return np.array(joint_angles, dtype=np.float32)

    def _set_gripper_width(self, width: float, force: float = 80.0) -> None:
        self.gripper_width = float(np.clip(width, 0.0, self.gripper_open_width))
        finger_target = self.gripper_width / 2.0
        self.p.setJointMotorControlArray(
            self.fr5,
            [8, 9],
            p.POSITION_CONTROL,
            targetPositions=[finger_target, finger_target],
            forces=[force, force],
        )

    def _get_gripper_center(self) -> np.ndarray:
        link6_state = self.p.getLinkState(self.fr5, 6)
        link7_state = self.p.getLinkState(self.fr5, 7)
        link6_pos = np.array(link6_state[0], dtype=np.float32)
        gripper_rot = R.from_quat(link7_state[1])
        return link6_pos + gripper_rot.apply([0.0, 0.0, 0.15]).astype(np.float32)

    def _get_pick_distance(self) -> float:
        target_pos = np.array(self.p.getBasePositionAndOrientation(self.target)[0], dtype=np.float32)
        return float(np.linalg.norm(self._get_gripper_center() - target_pos))

    def _get_place_distance(self) -> float:
        target_pos = np.array(self.p.getBasePositionAndOrientation(self.target)[0], dtype=np.float32)
        return float(np.linalg.norm(target_pos - self.place_center))

    def _get_hover_distance(self) -> float:
        target_pos = np.array(self.p.getBasePositionAndOrientation(self.target)[0], dtype=np.float32)
        return float(np.linalg.norm(target_pos - self.hover_place_center))

    def _is_target_on_table(self) -> bool:
        target_pos = np.array(self.p.getBasePositionAndOrientation(self.target)[0], dtype=np.float32)
        return target_pos[2] <= self.target_grasp_z + 0.01

    def _target_height(self) -> float:
        return float(self.p.getBasePositionAndOrientation(self.target)[0][2])

    def _get_gripper_height(self) -> float:
        return float(self._get_gripper_center()[2])

    def _attach_target_if_possible(self) -> None:
        attach_threshold = 0.055 if self.task_mode in ("pick", "pick_place") else self.attach_distance
        close_threshold = 0.05 if self.task_mode in ("pick", "pick_place") else 0.03
        if self.object_attached or self.gripper_width > close_threshold:
            return
        if self._get_pick_distance() > attach_threshold:
            return
        if not self._has_valid_grasp_contacts():
            return
        target_pos, target_orn = self.p.getBasePositionAndOrientation(self.target)
        link_state = self.p.getLinkState(self.fr5, 7)
        inv_pos, inv_orn = self.p.invertTransform(link_state[0], link_state[1])
        local_pos, local_orn = self.p.multiplyTransforms(inv_pos, inv_orn, target_pos, target_orn)
        self.constraint_id = self.p.createConstraint(
            self.fr5,
            7,
            self.target,
            -1,
            self.p.JOINT_FIXED,
            [0, 0, 0],
            local_pos,
            [0, 0, 0],
            parentFrameOrientation=local_orn,
            childFrameOrientation=[0, 0, 0, 1],
        )
        self.object_attached = True

    def _has_valid_grasp_contacts(self) -> bool:
        contact_points = self.p.getContactPoints(bodyA=self.fr5, bodyB=self.target)
        left_contact = False
        right_contact = False
        for contact_point in contact_points:
            link_index = contact_point[3]
            normal_force = contact_point[9]
            if link_index == self.left_finger_link:
                left_contact = left_contact or normal_force > 1.0
            elif link_index == self.right_finger_link:
                right_contact = right_contact or normal_force > 1.0
        return left_contact and right_contact

    def _get_grasp_contact_state(self) -> tuple[bool, bool]:
        contact_points = self.p.getContactPoints(bodyA=self.fr5, bodyB=self.target)
        left_contact = False
        right_contact = False
        for contact_point in contact_points:
            link_index = contact_point[3]
            normal_force = contact_point[9]
            if link_index == self.left_finger_link:
                left_contact = left_contact or normal_force > 1.0
            elif link_index == self.right_finger_link:
                right_contact = right_contact or normal_force > 1.0
        return left_contact, right_contact

    def _release_target_if_needed(self) -> None:
        if not self.object_attached or self.constraint_id is None:
            return
        place_distance = self._get_place_distance()
        release_threshold = 0.08 if self.task_mode == "pick_place" else self.release_distance
        if self.task_mode == "pick_place" and not self.has_reached_hover:
            return
        if self.gripper_width >= 0.05 and place_distance <= release_threshold:
            self.p.removeConstraint(self.constraint_id)
            self.constraint_id = None
            self.object_attached = False
            self.p.resetBaseVelocity(self.target, linearVelocity=[0, 0, 0], angularVelocity=[0, 0, 0])

    def _apply_action(self, action: np.ndarray) -> None:
        self.ee_target_center = np.clip(
            self.ee_target_center + np.array(action[:3], dtype=np.float32) * self.ee_step,
            self.ee_low,
            self.ee_pick_place_high if self.task_mode == "pick_place" else self.ee_high,
        )
        link7_state = self.p.getLinkState(self.fr5, 7)
        gripper_rot = R.from_quat(link7_state[1])
        wrist_target = self.ee_target_center - gripper_rot.apply([0.0, 0.0, 0.15]).astype(np.float32)
        ik_result = self.p.calculateInverseKinematics(
            self.fr5,
            6,
            wrist_target.tolist(),
        )
        self.p.setJointMotorControlArray(
            self.fr5,
            [1, 2, 3, 4, 5, 6],
            p.POSITION_CONTROL,
            targetPositions=list(ik_result[:6]),
        )

        gripper_delta = float(action[3]) * 0.004
        self._set_gripper_width(self.gripper_width + gripper_delta)

    def step(self, action):
        self._apply_action(np.asarray(action, dtype=np.float32))

        for _ in range(20):
            self._attach_target_if_possible()
            if self.object_attached:
                self._set_gripper_width(min(self.gripper_width, 0.032), force=160.0)
            if self.object_attached and self._get_hover_distance() <= 0.06:
                self.has_reached_hover = True
            self._release_target_if_needed()
            self.p.stepSimulation()

        self.step_num += 1
        if self.object_attached and self._target_height() >= self.goal_lift_height:
            self.has_lifted = True

        self.reward, info = pick_place_reward(self)
        self.get_observation()
        return self.observation, self.reward, self.terminated, self.truncated, info

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.episode_count += 1
        self.goal_lift_height = 0.07 if self.task_mode == "pick" else 0.12
        self.step_num = 0
        self.reward = 0.0
        self.terminated = False
        self.truncated = False
        self.success = False
        self.object_attached = False
        self.has_lifted = False
        self.has_reached_hover = False
        if self.constraint_id is not None:
            self.p.removeConstraint(self.constraint_id)
            self.constraint_id = None

        neutral_angle = [-49.45849125928217, -57.601209583849, -138.394013961943, -164.0052115563118, -49.45849125928217, 0, 0, 0]
        neutral_angle = [x * math.pi / 180 for x in neutral_angle]
        self.p.setJointMotorControlArray(
            self.fr5,
            [1, 2, 3, 4, 5, 6, 8, 9],
            p.POSITION_CONTROL,
            targetPositions=neutral_angle,
        )
        self._set_gripper_width(self.gripper_open_width)

        self.target_position = self._sample_target_pose()
        self.p.resetBasePositionAndOrientation(self.target, self.target_position, [0, 0, 0, 1])
        self.p.resetBaseVelocity(self.target, linearVelocity=[0, 0, 0], angularVelocity=[0, 0, 0])

        for _ in range(100):
            self.p.stepSimulation()

        self.ee_target_center = self._get_gripper_center().copy()
        self.last_pick_distance = self._get_pick_distance()
        self.last_place_distance = self._get_place_distance()
        self.last_hover_distance = self._get_hover_distance()
        self.get_observation()

        infos = {
            "is_success": False,
            "reward": 0.0,
            "step_num": 0,
            "is_picked": False,
            "is_placed": False,
            "has_reached_hover": False,
            "task_mode": self.task_mode,
        }
        return self.observation, infos

    def get_observation(self):
        gripper_center = self._get_gripper_center()
        joint_angles = self._get_joint_angles() * 180 / np.pi
        obs_joint_angles = ((joint_angles / 180.0) + 1.0) / 2.0

        obs_gripper_center = np.array(
            [
                (gripper_center[0] + 0.922) / 1.844,
                (gripper_center[1] + 0.922) / 1.844,
                (gripper_center[2] + 0.5) / 1.0,
            ],
            dtype=np.float32,
        )

        target_position = np.array(self.p.getBasePositionAndOrientation(self.target)[0], dtype=np.float32)
        target_delta = target_position - gripper_center
        place_delta = (self.hover_place_center if (self.task_mode == "pick_place" and not self.has_reached_hover) else self.place_center) - target_position
        obs_target_position = np.array(
            [
                (target_delta[0] + 0.25) / 0.5,
                (target_delta[1] + 0.25) / 0.5,
                (target_delta[2] + 0.15) / 0.5,
            ],
            dtype=np.float32,
        )
        obs_place_position = np.array(
            [
                (place_delta[0] + 0.25) / 0.5,
                (place_delta[1] + 0.25) / 0.5,
                (place_delta[2] + 0.15) / 0.5,
            ],
            dtype=np.float32,
        )
        obs_gripper_width = np.array([self.gripper_width / self.gripper_open_width], dtype=np.float32)
        obs_flags = np.array(
            [
                1.0 if self.object_attached else 0.0,
                1.0 if self.has_lifted else 0.0,
                1.0 if self.has_reached_hover else 0.0,
            ],
            dtype=np.float32,
        )
        self.observation = np.concatenate(
            [
                obs_gripper_center,
                obs_joint_angles.astype(np.float32),
                obs_target_position,
                obs_place_position,
                obs_gripper_width,
                obs_flags,
            ],
            dtype=np.float32,
        )

    def render(self):
        self.p.resetDebugVisualizerCamera(
            cameraDistance=1.0,
            cameraYaw=90,
            cameraPitch=-7.6,
            cameraTargetPosition=[0.39, 0.45, 0.25],
        )

    def close(self):
        self.p.disconnect()
