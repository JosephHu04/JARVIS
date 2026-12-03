import math

import numpy as np


def pick_place_reward(self):
    info = {}
    pick_distance = self._get_pick_distance()
    place_distance = self._get_place_distance()
    hover_distance = self._get_hover_distance()
    target_height = self._target_height()
    gripper_height = self._get_gripper_height()
    left_contact, right_contact = self._get_grasp_contact_state()
    height_above_target = max(gripper_height - target_height, 0.0)
    is_pick_task = self.task_mode == "pick"

    approach_scale = 220.0 if is_pick_task else 120.0
    place_scale = 0.0 if is_pick_task else 240.0

    approach_reward = approach_scale * (self.last_pick_distance - pick_distance)
    distance_penalty = (-8.0 if is_pick_task else -3.0) * pick_distance
    if self.has_lifted and not is_pick_task:
        if self.has_reached_hover:
            place_reward = place_scale * (self.last_place_distance - place_distance)
        else:
            place_reward = (place_scale * 0.9) * (self.last_hover_distance - hover_distance)
    else:
        place_reward = 0.0
    lift_reward = (80.0 if is_pick_task else 45.0) * max(target_height - self.target_grasp_z, 0.0)
    grasp_bonus = (40.0 if is_pick_task else 20.0) if self.object_attached else 0.0
    lifted_bonus = (120.0 if is_pick_task else 40.0) if self.has_lifted else 0.0
    hover_reward = 18.0 * max(gripper_height - self.target_grasp_z, 0.0) if self.object_attached else 0.0
    premature_lift_penalty = (-25.0 if is_pick_task else -10.0) * max(height_above_target - 0.10, 0.0) if not self.object_attached else 0.0
    close_to_grasp_bonus = 0.0
    if is_pick_task and pick_distance <= 0.08:
        close_to_grasp_bonus = 25.0 * max((0.08 - pick_distance) / 0.08, 0.0) * max((0.06 - self.gripper_width) / 0.06, 0.0)
    contact_bonus = 0.0
    if left_contact:
        contact_bonus += 8.0
    if right_contact:
        contact_bonus += 8.0
    if left_contact and right_contact:
        contact_bonus += 30.0 if is_pick_task else 20.0
    carry_bonus = 0.0
    far_place_penalty = 0.0
    excess_height_penalty = 0.0
    if (not is_pick_task) and self.object_attached:
        if self.has_reached_hover:
            carry_bonus = 120.0 * max(self.last_place_distance - place_distance, 0.0)
            far_place_penalty = -30.0 * place_distance
        else:
            carry_bonus = 120.0 * max(self.last_hover_distance - hover_distance, 0.0)
            far_place_penalty = -25.0 * hover_distance
        excess_height_penalty = -25.0 * max(target_height - 0.16, 0.0)
    step_penalty = -0.2
    collision_penalty = 0.0
    success_bonus = 0.0
    release_bonus = 0.0

    table_contact_points = self.p.getContactPoints(bodyA=self.fr5, bodyB=self.table)
    for contact_point in table_contact_points:
        link_index = contact_point[3]
        if link_index not in (0, 1):
            collision_penalty = -80.0
            self.terminated = True
            break

    if target_height < 0.0:
        collision_penalty = -80.0
        self.terminated = True

    picked = self.has_lifted and target_height >= self.goal_lift_height
    placed = (
        (not self.object_attached)
        and self.has_lifted
        and place_distance <= self.place_success_radius
        and self._is_target_on_table()
    )

    if is_pick_task and picked:
        success_bonus = 1200.0
        self.success = True
        self.terminated = True
    elif placed:
        success_bonus = 1400.0
        self.success = True
        self.terminated = True
    elif (not is_pick_task) and (not self.object_attached) and self.has_lifted and self.has_reached_hover and place_distance <= self.place_success_radius * 1.8:
        release_bonus = 40.0

    if self.step_num >= self.max_steps:
        self.truncated = True
        self.terminated = True

    total_reward = (
        approach_reward
        + distance_penalty
        + place_reward
        + lift_reward
        + grasp_bonus
        + lifted_bonus
        + hover_reward
        + premature_lift_penalty
        + close_to_grasp_bonus
        + contact_bonus
        + carry_bonus
        + far_place_penalty
        + excess_height_penalty
        + release_bonus
        + step_penalty
        + collision_penalty
        + success_bonus
    )

    self.last_pick_distance = pick_distance
    self.last_place_distance = place_distance
    self.last_hover_distance = hover_distance
    self.reward = total_reward

    info["reward"] = total_reward
    info["is_success"] = self.success
    info["is_picked"] = picked or self.object_attached or self.has_lifted
    info["is_placed"] = placed
    info["has_reached_hover"] = self.has_reached_hover
    info["step_num"] = self.step_num
    info["task_mode"] = self.task_mode
    info["pick_distance"] = pick_distance
    info["place_distance"] = place_distance
    info["hover_distance"] = hover_distance
    info["target_height"] = target_height
    info["left_contact"] = left_contact
    info["right_contact"] = right_contact
    info["success_reward"] = 1 if placed else 0
    info["distance_reward"] = approach_reward + place_reward + distance_penalty + carry_bonus + far_place_penalty
    info["pose_reward"] = lift_reward + hover_reward + premature_lift_penalty + close_to_grasp_bonus + contact_bonus + excess_height_penalty
    return total_reward, info
