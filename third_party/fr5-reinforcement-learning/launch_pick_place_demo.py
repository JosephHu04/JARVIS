from pathlib import Path
import argparse
import time

import numpy as np
from scipy.spatial.transform import Rotation as R
from stable_baselines3 import PPO

from FR_Gym.Fr5_env import FR5_Env, MUG_VISUAL_MESH


def step_simulation(env: FR5_Env, steps: int, delay: float = 0.01) -> None:
    for _ in range(steps):
        env.p.stepSimulation()
        time.sleep(delay)


def get_gripper_center(env: FR5_Env) -> np.ndarray:
    link6_state = env.p.getLinkState(env.fr5, 6)
    link7_state = env.p.getLinkState(env.fr5, 7)
    link6_pos = np.array(link6_state[0], dtype=float)
    gripper_rot = R.from_quat(link7_state[1])
    return link6_pos + gripper_rot.apply([0.0, 0.0, 0.15])


def set_gripper_width(env: FR5_Env, width: float) -> None:
    finger_target = float(np.clip(width / 2.0, 0.0, 0.04))
    env.p.setJointMotorControlArray(
        env.fr5,
        [8, 9],
        env.p.POSITION_CONTROL,
        targetPositions=[finger_target, finger_target],
        forces=[80, 80],
    )


def move_gripper_center(env: FR5_Env, target_center: np.ndarray, steps: int) -> None:
    start_center = get_gripper_center(env)
    for step in range(steps):
        alpha = (step + 1) / steps
        desired_center = start_center * (1.0 - alpha) + target_center * alpha

        link7_state = env.p.getLinkState(env.fr5, 7)
        gripper_rot = R.from_quat(link7_state[1])
        wrist_target = desired_center - gripper_rot.apply([0.0, 0.0, 0.15])

        ik_result = env.p.calculateInverseKinematics(env.fr5, 6, wrist_target.tolist())
        env.p.setJointMotorControlArray(
            env.fr5,
            [1, 2, 3, 4, 5, 6],
            env.p.POSITION_CONTROL,
            targetPositions=ik_result[0:6],
        )
        step_simulation(env, steps=10)


def world_to_link_frame(
    env: FR5_Env,
    link_index: int,
    world_pos: np.ndarray,
    world_orn: np.ndarray,
) -> tuple[list[float], list[float]]:
    link_state = env.p.getLinkState(env.fr5, link_index)
    inv_pos, inv_orn = env.p.invertTransform(link_state[0], link_state[1])
    local_pos, local_orn = env.p.multiplyTransforms(
        inv_pos,
        inv_orn,
        world_pos.tolist(),
        world_orn.tolist(),
    )
    return list(local_pos), list(local_orn)


def create_dynamic_glass_cup(env: FR5_Env, start_position: np.ndarray) -> int:
    collision_shape = env.p.createCollisionShape(
        shapeType=env.p.GEOM_CYLINDER,
        radius=env.target_radius,
        height=env.target_height,
    )
    visual_shape = env.p.createVisualShape(
        shapeType=env.p.GEOM_MESH,
        fileName=MUG_VISUAL_MESH,
        meshScale=[0.45, 0.45, 0.45],
        rgbaColor=[0.86, 0.94, 1.0, 0.35],
        specularColor=[0.95, 0.95, 1.0],
    )
    cup_id = env.p.createMultiBody(
        baseMass=0.08,
        baseCollisionShapeIndex=collision_shape,
        baseVisualShapeIndex=visual_shape,
        basePosition=start_position.tolist(),
    )
    env.p.changeDynamics(
        cup_id,
        -1,
        lateralFriction=0.8,
        rollingFriction=0.001,
        spinningFriction=0.001,
        linearDamping=0.04,
        angularDamping=0.04,
    )
    return cup_id


def create_drop_zone(env: FR5_Env, center: np.ndarray) -> None:
    base_half = [0.055, 0.055, 0.003]
    wall_thickness = 0.004
    wall_height = 0.03
    color = [0.2, 0.9, 0.3, 0.45]

    def add_box(half_extents: list[float], position: list[float]) -> None:
        collision = env.p.createCollisionShape(env.p.GEOM_BOX, halfExtents=half_extents)
        visual = env.p.createVisualShape(env.p.GEOM_BOX, halfExtents=half_extents, rgbaColor=color)
        env.p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=collision,
            baseVisualShapeIndex=visual,
            basePosition=position,
        )

    add_box(
        base_half,
        [center[0], center[1], env.table_top_z + base_half[2]],
    )
    add_box(
        [base_half[0], wall_thickness, wall_height / 2],
        [center[0], center[1] + base_half[1], env.table_top_z + wall_height / 2],
    )
    add_box(
        [base_half[0], wall_thickness, wall_height / 2],
        [center[0], center[1] - base_half[1], env.table_top_z + wall_height / 2],
    )
    add_box(
        [wall_thickness, base_half[1], wall_height / 2],
        [center[0] + base_half[0], center[1], env.table_top_z + wall_height / 2],
    )
    add_box(
        [wall_thickness, base_half[1], wall_height / 2],
        [center[0] - base_half[0], center[1], env.table_top_z + wall_height / 2],
    )


def set_cup_robot_collision(env: FR5_Env, cup_id: int, enabled: bool) -> None:
    flag = 1 if enabled else 0
    for link_index in range(-1, env.p.getNumJoints(env.fr5)):
        env.p.setCollisionFilterPair(cup_id, env.fr5, -1, link_index, flag)


def attach_cup_to_gripper(env: FR5_Env, cup_id: int) -> int:
    cup_pos, cup_orn = env.p.getBasePositionAndOrientation(cup_id)
    local_pos, local_orn = world_to_link_frame(
        env,
        link_index=6,
        world_pos=np.array(cup_pos, dtype=float),
        world_orn=np.array(cup_orn, dtype=float),
    )
    constraint_id = env.p.createConstraint(
        parentBodyUniqueId=env.fr5,
        parentLinkIndex=6,
        childBodyUniqueId=cup_id,
        childLinkIndex=-1,
        jointType=env.p.JOINT_FIXED,
        jointAxis=[0, 0, 0],
        parentFramePosition=local_pos,
        childFramePosition=[0, 0, 0],
        parentFrameOrientation=local_orn,
        childFrameOrientation=[0, 0, 0, 1],
    )
    return constraint_id


def hide_training_targets(env: FR5_Env) -> None:
    hidden_pos = [0.0, 0.0, -5.0]
    env.p.resetBasePositionAndOrientation(env.target, hidden_pos, [0, 0, 0, 1])
    env.p.resetBasePositionAndOrientation(env.target_visual, hidden_pos, [0, 0, 0, 1])


def get_body_xy_distance(env: FR5_Env, body_id: int, target_xy: np.ndarray) -> float:
    body_pos = np.array(env.p.getBasePositionAndOrientation(body_id)[0], dtype=float)
    return float(np.linalg.norm(body_pos[:2] - target_xy[:2]))


def run_pick_and_place_demo(
    gui: bool = True,
    max_attempts: int = 20,
    place_center: np.ndarray | None = None,
    hold_seconds: float = 20.0,
    model_path: str | None = None,
) -> bool:
    root = Path(__file__).resolve().parent
    if model_path is None:
        model_path = str(root / "models" / "PPO" / "best_model.zip")
    if place_center is None:
        place_center = np.array([0.0, 0.72, 0.035], dtype=float)

    env = FR5_Env(gui=gui)
    env.render()
    model = PPO.load(str(model_path))
    create_drop_zone(env, place_center)

    print("Pick-and-place demo started.")
    print(f"Model: {model_path}")
    print(f"Place target: {place_center.tolist()}")

    try:
        info = {"is_success": False}
        for attempt in range(1, max_attempts + 1):
            print(f"Grasp attempt {attempt}/{max_attempts}")
            state, _ = env.reset()
            set_gripper_width(env, width=0.075)
            step_simulation(env, steps=30)
            done = False

            while not done:
                action, _ = model.predict(observation=state, deterministic=True)
                state, reward, done, _, info = env.step(action=action)
                time.sleep(0.02)

            if info.get("is_success"):
                print(f"RL grasp succeeded at step {info.get('step_num')}.")
                break

        if not info.get("is_success"):
            print("RL grasp stage did not succeed within the retry budget.")
            time.sleep(min(hold_seconds, 10.0))
            return False

        cup_id = create_dynamic_glass_cup(env, np.array(env.target_position, dtype=float))
        hide_training_targets(env)
        set_gripper_width(env, width=0.03)
        step_simulation(env, steps=40)

        attach_center = get_gripper_center(env)
        env.p.resetBasePositionAndOrientation(cup_id, attach_center.tolist(), [0, 0, 0, 1])
        env.p.resetBaseVelocity(cup_id, linearVelocity=[0, 0, 0], angularVelocity=[0, 0, 0])
        step_simulation(env, steps=10)

        set_cup_robot_collision(env, cup_id, enabled=False)
        constraint_id = attach_cup_to_gripper(env, cup_id)
        print("Attached dynamic glass cup to gripper with a fixed constraint.")

        lift_center = get_gripper_center(env) + np.array([0.0, 0.0, 0.18], dtype=float)
        above_place_center = place_center + np.array([0.0, 0.0, 0.18], dtype=float)
        release_center = place_center + np.array([0.0, 0.0, 0.028], dtype=float)
        retreat_center = place_center + np.array([0.0, 0.0, 0.22], dtype=float)

        move_gripper_center(env, lift_center, steps=70)
        move_gripper_center(env, above_place_center, steps=110)
        move_gripper_center(env, release_center, steps=120)
        step_simulation(env, steps=40)

        env.p.removeConstraint(constraint_id)
        env.p.resetBaseVelocity(cup_id, linearVelocity=[0, 0, 0], angularVelocity=[0, 0, 0])
        set_gripper_width(env, width=0.08)
        print("Released cup over the fixed place target.")

        step_simulation(env, steps=20)
        move_gripper_center(env, retreat_center, steps=60)
        step_simulation(env, steps=80)
        set_cup_robot_collision(env, cup_id, enabled=True)
        step_simulation(env, steps=60)
        final_pos = np.array(env.p.getBasePositionAndOrientation(cup_id)[0], dtype=float)
        xy_error = get_body_xy_distance(env, cup_id, place_center)
        print(f"Final cup position: {final_pos.tolist()}")
        print(f"Placement XY error: {xy_error:.4f} m")

        print(f"Demo finished. Keeping the window open for {hold_seconds:.1f} seconds.")
        time.sleep(max(0.0, hold_seconds))
        return True
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--max-attempts", type=int, default=20)
    parser.add_argument("--hold-seconds", type=float, default=20.0)
    parser.add_argument("--place-x", type=float, default=0.0)
    parser.add_argument("--place-y", type=float, default=0.72)
    parser.add_argument("--place-z", type=float, default=0.035)
    parser.add_argument("--model-path", type=str, default="")
    args = parser.parse_args()

    place_center = np.array([args.place_x, args.place_y, args.place_z], dtype=float)
    run_pick_and_place_demo(
        gui=args.gui,
        max_attempts=args.max_attempts,
        place_center=place_center,
        hold_seconds=args.hold_seconds,
        model_path=args.model_path or None,
    )


if __name__ == "__main__":
    main()
