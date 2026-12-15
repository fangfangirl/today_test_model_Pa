"""State machine for the Franka toy-blocks-collection task."""

from __future__ import annotations

import math
import os
import random

import torch
from isaaclab.utils.math import (
    axis_angle_from_quat,
    matrix_from_quat,
    quat_apply,
    quat_from_euler_xyz,
    quat_inv,
    quat_mul,
)

from leisaac.datagen.state_machine.base import StateMachineBase

# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------
# Picking order: blue, red, green (a failed pick of the first block ends the episode for a policy).
_OBJECT_NAMES = ("blue_block", "red_block", "green_block")
_STORAGE_BOX_NAME = "storage_box"
_EE_BODY_NAME = "panda_hand"
_FRANKA_ARM_JOINT_NAMES = (
    "panda_joint1",
    "panda_joint2",
    "panda_joint3",
    "panda_joint4",
    "panda_joint5",
    "panda_joint6",
    "panda_joint7",
)

_GRIPPER_OPEN = 1.0
_GRIPPER_CLOSE = -1.0

_MAX_CARTESIAN_DELTA = 0.018
_MAX_ROT_DELTA = 0.08
_IK_DLS_LAMBDA = 0.01

_HOVER_Z_OFFSET = 0.3
_LIFT_Z_OFFSET = 0.4
_CARRY_LIFT_HEIGHT = 0.13  # hand rises this much straight up before moving sideways
_CARRY_HOLD_STEPS = 20  # extra steps at the top so the arm catches up
_RELEASE_Z_OFFSET = 0.15
_GRIPPER_DOWN_ROLL_W = math.pi
_GRIPPER_DOWN_PITCH_W = 0.0
_GRIPPER_DOWN_YAW_OFFSET_RANGE = (-0.15, 0.15)
# Grasp yaw bias (rad) on top of the object's world yaw, before the random
# jitter. π/2 because the gripper's fingers open along the EE local Y axis,
# 90° from the detected object +x heading. Per-USD orientation correction
# lives in env_cfg's ``per_object_yaw_offset``.
#_GRASP_YAW_OFFSET: float = math.pi / 2.0
_GRASP_YAW_OFFSET_PER_OBJECT: dict[str, float] = {
    # The bridge sits yawed 18.5 deg in its USD: close square onto two opposite faces (notch is filled by the convexHull collider).
    "green_block": math.radians(18.5),
    "blue_block": math.pi / 2.0,
    "red_block": 0.0,
}
# Horizontal retreat (m) toward the robot base applied to approach + grasp
# targets. Stops the EE from overshooting the object when the IK budget is tight
# at the edge of the workspace. Per-object because thin / hollow USDs (Bridge,
# Triangle) can miss the grip if the fingers land off-centre.
_GRASP_RETREAT_PER_OBJECT: dict[str, float] = {
    "green_block": 0.0,
    "blue_block": 0.0,
    "red_block": 0.0,
}
# Height of the controlled hand body above the block origin when it stops to grasp
# (approach and close). The finger pads sit about 10.3 cm below that body. A lower
# target is unreachable: the arm keeps pushing, tilts and slides a few cm sideways.
# Fingertip pads end up about 1.2 cm above the table (green 3.6 cm, so the palm
# clears the 6.4 cm tall bridge).
_GRASP_Z_PER_OBJECT: dict[str, float] = {
    "green_block": 0.109,
    "blue_block": 0.095,
    "red_block": 0.115,
}
# Per-object world-frame xy nudge added to the grasp anchor. Use this when a
# specific USD's centre-of-mesh is offset from the tag-detected pose.
_GRASP_XY_OFFSET_PER_OBJECT: dict[str, tuple[float, float]] = {
    "green_block": (-0.006, 0.0155),
    "blue_block": (-0.036, 0.0),
    "red_block": (0.0105, 0.0),
}
# Per-object world-frame xy offset added to the storage box position when placing each object.
# The box is long along y, so the blocks are spread along y (blue low, green middle, red high).
# Close drops made the red block hit the blue one and tip the light box over (extreme-position test).
_DROP_XY_OFFSET_PER_OBJECT: dict[str, tuple[float, float]] = {
    "green_block": (-0.05, 0.0),
    "blue_block": (0.02, -0.04),
    "red_block": (0.03, 0.08),
}

# Same region as the task's toys_in_box, written as world offsets (the box is yawed 90 degrees).
_SUCCESS_X_RANGE = (-0.0932, 0.0959)
_SUCCESS_Y_RANGE = (-0.1425, 0.1332)
_SUCCESS_Z_RANGE = (0.0, 0.11)

_FRANKA_REST_JOINT_POS = {
    "panda_joint1": 0.0,
    "panda_joint2": -math.pi / 4.0,
    "panda_joint3": 0.0,
    "panda_joint4": -3.0 * math.pi / 4.0,
    "panda_joint5": 0.0,
    "panda_joint6": math.pi / 2.0,
    "panda_joint7": math.pi / 4.0,
    "panda_finger_joint1": 0.04,
    "panda_finger_joint2": 0.04,
}

# Per-object phase durations: hover, approach, grasp, lift, move_above_box, lower, release/retreat
_PHASE_DURATIONS_PER_OBJECT = (250, 150, 30, 100, 350, 50, 30)
_PHASES_PER_OBJECT = len(_PHASE_DURATIONS_PER_OBJECT)
# The 2nd and 3rd object are reached from the storage box, up to ~75 cm away, and the hand only moves
# about 13 cm/s, so they need a longer hover phase to be on the grasp point before descending.
_HOVER_STEPS_AFTER_FIRST = 360


def _constant_gripper(num_envs: int, device: torch.device, value: float) -> torch.Tensor:
    return torch.full((num_envs, 1), value, device=device)


def _clamp_delta(delta: torch.Tensor, max_norm: float = _MAX_CARTESIAN_DELTA) -> torch.Tensor:
    norm = torch.linalg.norm(delta, dim=-1, keepdim=True).clamp_min(1e-6)
    scale = torch.clamp(max_norm / norm, max=1.0)
    return delta * scale


def _shortest_quat(quat: torch.Tensor) -> torch.Tensor:
    return torch.where(quat[:, 0:1] < 0.0, -quat, quat)


def _retreat_xy_toward(
    target_pos_w: torch.Tensor,
    anchor_pos_w: torch.Tensor,
    distance: float,
) -> torch.Tensor:
    """Pull ``target_pos_w`` xy toward ``anchor_pos_w`` by ``distance`` metres."""
    out = target_pos_w.clone()
    delta_xy = out[:, :2] - anchor_pos_w[:, :2]
    norm = torch.linalg.norm(delta_xy, dim=-1, keepdim=True).clamp_min(1e-6)
    out[:, :2] -= distance * (delta_xy / norm)
    return out


def _yaw_from_quat_wxyz(quat_wxyz: torch.Tensor) -> torch.Tensor:
    """Yaw (rotation about world z) from a (w, x, y, z) quaternion."""
    w, x, y, z = quat_wxyz[:, 0], quat_wxyz[:, 1], quat_wxyz[:, 2], quat_wxyz[:, 3]
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return torch.atan2(siny_cosp, cosy_cosp)


def _find_body_index(robot, body_name: str) -> int:
    if hasattr(robot, "find_bodies"):
        body_ids, _ = robot.find_bodies(body_name)
        if len(body_ids) > 0:
            return int(body_ids[0])

    body_names = getattr(robot.data, "body_names", None)
    if body_names is not None and body_name in body_names:
        return body_names.index(body_name)

    return -1


# ---------------------------------------------------------------------------
# State machine
# ---------------------------------------------------------------------------


class ToyBlocksCollectionStateMachine(StateMachineBase):
    """Scripted Franka policy for collecting toy blocks into a storage box.

    Picks up blue_block, red_block, and green_block sequentially and places
    each into the storage_box.  Each object goes through 7 phases:

    0. Move above object
    1. Approach down to object
    2. Close gripper to grasp
    3. Lift object upward
    4. Move above storage box
    5. Lower and release
    6. Retreat upward

    The action vector is ``[panda_joint1, ..., panda_joint7, gripper]``.
    """

    MAX_STEPS: int = len(_OBJECT_NAMES) * sum(_PHASE_DURATIONS_PER_OBJECT) + (len(_OBJECT_NAMES) - 1) * (_HOVER_STEPS_AFTER_FIRST - _PHASE_DURATIONS_PER_OBJECT[0]) + 100

    def __init__(self) -> None:
        self._step_count: int = 0
        self._episode_done: bool = False
        self._ee_body_idx: int = -1
        self._jacobi_body_idx: int = -1
        self._arm_joint_ids: list[int] = []
        self._jacobi_joint_ids: list[int] = []
        self._rest_joint_pos: torch.Tensor | None = None
        self._rest_ee_pos_w: torch.Tensor | None = None
        self._initial_ee_pos_w: torch.Tensor | None = None
        self._gripper_down_yaw_w: torch.Tensor | None = None
        self._gripper_down_yaw_offset_w: torch.Tensor | None = None
        self._current_object_idx: int = 0
        self._event: int = 0
        self._events_dt: list[int] = list(_PHASE_DURATIONS_PER_OBJECT) * len(_OBJECT_NAMES)
        for k in range(1, len(_OBJECT_NAMES)):
            self._events_dt[k * _PHASES_PER_OBJECT] = _HOVER_STEPS_AFTER_FIRST
        # TOYBLOCKS_NODWELL=1：手臂到懸停點穩住就下抓(不原地等到固定步數)、下降時間隨機、
        # 懸停點加幾公分偏移(下降時修正回來)。沒設定時行為和 wide_v2 完全相同。
        self._nodwell = os.environ.get("TOYBLOCKS_NODWELL") == "1"
        self._base_events_dt = list(self._events_dt)
        self._new_object_randoms()

    def _new_object_randoms(self) -> None:
        self._settled = 0
        self._prev_q = None
        self._settle_need = random.randint(5, 15)
        self._hover_offset = (random.uniform(-0.03, 0.03), random.uniform(-0.03, 0.03))

    # ------------------------------------------------------------------
    # StateMachineBase interface
    # ------------------------------------------------------------------

    def setup(self, env) -> None:
        robot = env.scene["robot"]
        self._ee_body_idx = _find_body_index(robot, _EE_BODY_NAME)
        joint_names = list(robot.data.joint_names)
        missing = [j for j in _FRANKA_ARM_JOINT_NAMES if j not in joint_names]
        if missing:
            raise ValueError(f"Missing Franka joints {missing} in {joint_names}")
        self._arm_joint_ids = [joint_names.index(j) for j in _FRANKA_ARM_JOINT_NAMES]

        if self._ee_body_idx < 0:
            raise ValueError(f"Could not find body '{_EE_BODY_NAME}' in Franka.")
        if robot.is_fixed_base:
            self._jacobi_body_idx = self._ee_body_idx - 1
            self._jacobi_joint_ids = self._arm_joint_ids
        else:
            self._jacobi_body_idx = self._ee_body_idx
            self._jacobi_joint_ids = [jid + 6 for jid in self._arm_joint_ids]

        self._rest_joint_pos = torch.zeros(env.num_envs, len(joint_names), device=env.device)
        for idx, name in enumerate(joint_names):
            if name in _FRANKA_REST_JOINT_POS:
                self._rest_joint_pos[:, idx] = _FRANKA_REST_JOINT_POS[name]

        robot.write_joint_state_to_sim(
            position=self._rest_joint_pos,
            velocity=torch.zeros_like(self._rest_joint_pos),
        )
        env.sim.step(render=False)
        env.scene.update(dt=env.physics_dt)
        self._rest_ee_pos_w = self._ee_pos_w(robot).clone()

    def success_mask(self, env) -> torch.Tensor:
        """(num_envs,) bool: which envs completed the task."""
        storage_pos = env.scene[_STORAGE_BOX_NAME].data.root_pos_w - env.scene.env_origins
        done = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        for obj_name in _OBJECT_NAMES:
            obj_pos = env.scene[obj_name].data.root_pos_w - env.scene.env_origins
            done = torch.logical_and(done, obj_pos[:, 0] < storage_pos[:, 0] + _SUCCESS_X_RANGE[1])
            done = torch.logical_and(done, obj_pos[:, 0] > storage_pos[:, 0] + _SUCCESS_X_RANGE[0])
            done = torch.logical_and(done, obj_pos[:, 1] < storage_pos[:, 1] + _SUCCESS_Y_RANGE[1])
            done = torch.logical_and(done, obj_pos[:, 1] > storage_pos[:, 1] + _SUCCESS_Y_RANGE[0])
            done = torch.logical_and(done, obj_pos[:, 2] < storage_pos[:, 2] + _SUCCESS_Z_RANGE[1])
            done = torch.logical_and(done, obj_pos[:, 2] > storage_pos[:, 2] + _SUCCESS_Z_RANGE[0])
        return done

    def check_success(self, env) -> bool:
        """True when every env completed the task."""
        return bool(self.success_mask(env).all().item())

    def check_early_failure(self, env) -> bool:
        """True if any already-placed block is outside the box → episode must fail.

        Only objects the arm has fully finished (index < current) are tested, so
        a block still mid-air/settling is never falsely flagged. The last block
        is left to ``check_success`` at episode end.
        """
        n_placed = self._current_object_idx
        if n_placed == 0:
            return False
        storage = env.scene[_STORAGE_BOX_NAME].data.root_pos_w - env.scene.env_origins
        for obj_name in _OBJECT_NAMES[:n_placed]:
            p = env.scene[obj_name].data.root_pos_w - env.scene.env_origins
            inside = (
                (p[:, 0] < storage[:, 0] + _SUCCESS_X_RANGE[1])
                & (p[:, 0] > storage[:, 0] + _SUCCESS_X_RANGE[0])
                & (p[:, 1] < storage[:, 1] + _SUCCESS_Y_RANGE[1])
                & (p[:, 1] > storage[:, 1] + _SUCCESS_Y_RANGE[0])
                & (p[:, 2] < storage[:, 2] + _SUCCESS_Z_RANGE[1])
                & (p[:, 2] > storage[:, 2] + _SUCCESS_Z_RANGE[0])
            )
            if not bool(inside.all().item()):
                return True
        return False

    def pre_step(self, env) -> None:
        pass

    def get_action(self, env) -> torch.Tensor:
        robot = env.scene["robot"]

        device = env.device
        num_envs = env.num_envs

        obj_name = _OBJECT_NAMES[self._current_object_idx]
        obj_pos_w = env.scene[obj_name].data.root_pos_w.clone()
        obj_quat_w = env.scene[obj_name].data.root_quat_w.clone()
        box_pos_w = env.scene[_STORAGE_BOX_NAME].data.root_pos_w.clone()
        robot_root_pos_w = robot.data.root_pos_w.clone()

        if self._step_count == 0 and self._event == 0:
            self._initial_ee_pos_w = self._ee_pos_w(robot).clone()

        phase_in_cycle = self._event % _PHASES_PER_OBJECT

        target_quat_w = self._gripper_down_quat_w(
            obj_quat_w,
            num_envs,
            device,
            obj_quat_w.dtype,
            #yaw_offset=_GRASP_YAW_OFFSET,
            yaw_offset=_GRASP_YAW_OFFSET_PER_OBJECT.get(obj_name, 0.0)
        )

        grasp_anchor_w = _retreat_xy_toward(
            obj_pos_w,
            robot_root_pos_w,
            _GRASP_RETREAT_PER_OBJECT.get(obj_name, 0.0),
        )
        grasp_dx, grasp_dy = _GRASP_XY_OFFSET_PER_OBJECT.get(obj_name, (0.0, 0.0))
        grasp_anchor_w[:, 0] += grasp_dx
        grasp_anchor_w[:, 1] += grasp_dy

        drop_dx, drop_dy = _DROP_XY_OFFSET_PER_OBJECT.get(obj_name, (0.0, 0.0))
        drop_pos_w = box_pos_w.clone()
        drop_pos_w[:, 0] += drop_dx
        drop_pos_w[:, 1] += drop_dy

        if phase_in_cycle == 0:
            hover_anchor_w = grasp_anchor_w
            if self._nodwell:
                hover_anchor_w = grasp_anchor_w.clone()
                hover_anchor_w[:, 0] += self._hover_offset[0]
                hover_anchor_w[:, 1] += self._hover_offset[1]
                self._update_settled(robot, hover_anchor_w, _HOVER_Z_OFFSET)
            target_pos_w, gripper_cmd = self._phase_move_above_object(hover_anchor_w, num_envs, device)
        elif phase_in_cycle == 1:
            if self._nodwell:
                self._update_settled(robot, grasp_anchor_w, _GRASP_Z_PER_OBJECT[obj_name])
            target_pos_w, gripper_cmd = self._phase_approach_object(
                grasp_anchor_w, num_envs, device, self._ee_pos_w(robot), _GRASP_Z_PER_OBJECT[obj_name]
            )
        elif phase_in_cycle == 2:
            target_pos_w, gripper_cmd = self._phase_grasp(
                grasp_anchor_w,
                num_envs,
                device,
                z_offset=_GRASP_Z_PER_OBJECT[obj_name],
            )
        elif phase_in_cycle == 3:
            target_pos_w, gripper_cmd = self._phase_lift(self._ee_pos_w(robot), num_envs, device)
        elif phase_in_cycle == 4:
            target_pos_w, gripper_cmd = self._phase_move_above_box(drop_pos_w, num_envs, device)
        elif phase_in_cycle == 5:
            target_pos_w, gripper_cmd = self._phase_lower_to_release(drop_pos_w, num_envs, device)
        else:
            target_pos_w, gripper_cmd = self._phase_retreat(drop_pos_w, num_envs, device)

        return self._joint_position_franka_action(env, target_pos_w, target_quat_w, gripper_cmd)

    # ------------------------------------------------------------------
    # Phase helpers
    # ------------------------------------------------------------------

    def _phase_move_above_object(self, obj_pos_w, num_envs, device):
        target = obj_pos_w.clone()
        target[:, 2] += _HOVER_Z_OFFSET
        if self._initial_ee_pos_w is not None:
            # arrive 60 steps early and wait there, so the arm has settled before descending
            denom = max(self._events_dt[self._event] - 1 - 60, 1)
            alpha = min(self._step_count / denom, 1.0)
            target = (1.0 - alpha) * self._initial_ee_pos_w + alpha * target
        return target, _constant_gripper(num_envs, device, _GRIPPER_OPEN)

    def _update_settled(self, robot, anchor_w, z_offset: float) -> None:
        """手臂在目標 2 cm 內、且 7 個關節幾乎不動(< 0.0005 rad/步)的連續步數。"""
        goal = anchor_w.clone()
        goal[:, 2] += z_offset
        q = robot.data.joint_pos[:, self._arm_joint_ids]
        still = self._prev_q is not None and bool(
            ((self._ee_pos_w(robot) - goal).norm(dim=-1) < 0.02).all() and ((q - self._prev_q).abs() < 0.0005).all()
        )
        self._settled = self._settled + 1 if still else 0
        self._prev_q = q.clone()

    def _phase_approach_object(self, anchor_pos_w, num_envs, device, ee_pos_w, z_offset: float):
        # xy stays on the grasp point; only the height is lowered, a little each step
        if self._step_count == 0:
            self._approach_start_z = ee_pos_w[:, 2].clone()
        alpha = min(self._step_count / (self._events_dt[self._event] - 1 - 30), 1.0)
        target = anchor_pos_w.clone()
        end_z = target[:, 2] + z_offset
        target[:, 2] = (1.0 - alpha) * self._approach_start_z + alpha * end_z
        return target, _constant_gripper(num_envs, device, _GRIPPER_OPEN)

    def _phase_grasp(self, obj_pos_w, num_envs, device, z_offset: float):
        target = obj_pos_w.clone()
        target[:, 2] += z_offset
        return target, _constant_gripper(num_envs, device, _GRIPPER_CLOSE)

    def _phase_lift(self, ee_pos_w, num_envs, device):
        # Straight up: x, y frozen at where the hand closed, so the carried block
        # clears everything on the table before any sideways motion starts.
        if self._step_count == 0:
            self._carry_pos_w = ee_pos_w.clone()
            self._carry_pos_w[:, 2] += _CARRY_LIFT_HEIGHT
        return self._carry_pos_w.clone(), _constant_gripper(num_envs, device, _GRIPPER_CLOSE)

    def _phase_move_above_box(self, box_pos_w, num_envs, device):
        # Hold the lifted pose for a moment, then glide sideways over the box.
        target = box_pos_w.clone()
        target[:, 2] += _LIFT_Z_OFFSET
        n = max(self._events_dt[self._event] - 1 - _CARRY_HOLD_STEPS - 20, 1)
        alpha = min(max(self._step_count - _CARRY_HOLD_STEPS, 0) / n, 1.0)
        target = (1.0 - alpha) * self._carry_pos_w + alpha * target
        return target, _constant_gripper(num_envs, device, _GRIPPER_CLOSE)

    def _phase_lower_to_release(self, box_pos_w, num_envs, device):
        target = box_pos_w.clone()
        target[:, 2] += _RELEASE_Z_OFFSET
        return target, _constant_gripper(num_envs, device, _GRIPPER_CLOSE)

    def _phase_retreat(self, box_pos_w, num_envs, device):
        target = box_pos_w.clone()
        target[:, 2] += _LIFT_Z_OFFSET
        return target, _constant_gripper(num_envs, device, _GRIPPER_OPEN)

    # ------------------------------------------------------------------
    # Timeline
    # ------------------------------------------------------------------

    def advance(self) -> None:
        if self._episode_done:
            return

        self._step_count += 1
        dt = self._events_dt[self._event]
        phase = self._event % _PHASES_PER_OBJECT
        done = self._step_count >= dt
        if self._nodwell and phase == 0:  # 懸停：穩住就提早下降
            done = done or self._settled >= self._settle_need
        elif self._nodwell and phase == 1:  # 下降：到達指定高度(alpha=1)且穩住才合爪；最多多等 120 步
            done = (self._step_count >= dt - 30 and self._settled >= self._settle_need) or self._step_count >= dt + 120
        if not done:
            return

        self._event += 1
        self._step_count = 0
        self._settled, self._prev_q = 0, None

        if self._event >= len(self._events_dt):
            self._episode_done = True
            return

        new_obj_idx = self._event // _PHASES_PER_OBJECT
        if new_obj_idx != self._current_object_idx:
            self._current_object_idx = new_obj_idx
            self._initial_ee_pos_w = None
            self._new_object_randoms()
            self._gripper_down_yaw_w = None
            self._gripper_down_yaw_offset_w = None

    def reset(self) -> None:
        self._new_object_randoms()
        self._events_dt = list(self._base_events_dt)
        if self._nodwell:  # 下降階段 ±20%
            for k in range(1, len(self._events_dt), _PHASES_PER_OBJECT):
                self._events_dt[k] = int(self._events_dt[k] * random.uniform(0.8, 1.2))
        self._step_count = 0
        self._episode_done = False
        self._event = 0
        self._current_object_idx = 0
        self._initial_ee_pos_w = None
        self._gripper_down_yaw_w = None
        self._gripper_down_yaw_offset_w = None

    # ------------------------------------------------------------------
    # IK / control helpers (same as CupStackingStateMachine)
    # ------------------------------------------------------------------

    def _ee_pos_w(self, robot) -> torch.Tensor:
        body_idx = self._ee_body_idx if self._ee_body_idx >= 0 else -1
        return robot.data.body_pos_w[:, body_idx, :]

    def _ee_quat_w(self, robot) -> torch.Tensor:
        body_idx = self._ee_body_idx if self._ee_body_idx >= 0 else -1
        return robot.data.body_quat_w[:, body_idx, :]

    def _joint_position_franka_action(
        self,
        env,
        target_pos_w: torch.Tensor,
        target_quat_w: torch.Tensor,
        gripper_cmd: torch.Tensor,
    ) -> torch.Tensor:
        robot = env.scene["robot"]
        root_pos_w = robot.data.root_pos_w
        root_quat_w = robot.data.root_quat_w
        root_quat_inv = quat_inv(root_quat_w)

        target_pos_root = quat_apply(root_quat_inv, target_pos_w - root_pos_w)
        ee_pos_root = quat_apply(root_quat_inv, self._ee_pos_w(robot) - root_pos_w)
        delta_pos_root = _clamp_delta(target_pos_root - ee_pos_root)

        delta_quat_w = _shortest_quat(quat_mul(target_quat_w, quat_inv(self._ee_quat_w(robot))))
        delta_rot_w = axis_angle_from_quat(delta_quat_w)
        delta_rot_root = _clamp_delta(quat_apply(root_quat_inv, delta_rot_w), _MAX_ROT_DELTA)

        pose_delta_root = torch.cat([delta_pos_root, delta_rot_root], dim=-1)
        joint_pos_target = self._arm_joint_pos(robot) + self._compute_delta_joint_pos(
            pose_delta_root, self._ee_jacobian_root(robot)
        )
        joint_pos_target = self._clamp_arm_joint_pos(robot, joint_pos_target)
        return torch.cat([joint_pos_target, gripper_cmd], dim=-1)

    def _arm_joint_pos(self, robot) -> torch.Tensor:
        if not self._arm_joint_ids:
            raise RuntimeError("setup() must run before requesting actions.")
        return robot.data.joint_pos[:, self._arm_joint_ids]

    def _ee_jacobian_root(self, robot) -> torch.Tensor:
        if self._jacobi_body_idx < 0 or not self._jacobi_joint_ids:
            raise RuntimeError("setup() must run before requesting actions.")

        jacobian = robot.root_physx_view.get_jacobians()[
            :, self._jacobi_body_idx, :, self._jacobi_joint_ids
        ].clone()
        root_rot_matrix = matrix_from_quat(quat_inv(robot.data.root_quat_w))
        jacobian[:, :3, :] = torch.bmm(root_rot_matrix, jacobian[:, :3, :])
        jacobian[:, 3:, :] = torch.bmm(root_rot_matrix, jacobian[:, 3:, :])
        return jacobian

    def _compute_delta_joint_pos(self, pose_delta: torch.Tensor, jacobian: torch.Tensor) -> torch.Tensor:
        jacobian_t = torch.transpose(jacobian, dim0=1, dim1=2)
        lambda_matrix = (_IK_DLS_LAMBDA**2) * torch.eye(
            jacobian.shape[1], device=jacobian.device, dtype=jacobian.dtype
        )
        delta_joint_pos = (
            jacobian_t @ torch.inverse(jacobian @ jacobian_t + lambda_matrix) @ pose_delta.unsqueeze(-1)
        )
        return delta_joint_pos.squeeze(-1)

    def _clamp_arm_joint_pos(self, robot, joint_pos: torch.Tensor) -> torch.Tensor:
        joint_pos_limits = getattr(robot.data, "soft_joint_pos_limits", None)
        if joint_pos_limits is None:
            joint_pos_limits = getattr(robot.data, "joint_pos_limits", None)
        if joint_pos_limits is None:
            return joint_pos
        arm_joint_pos_limits = joint_pos_limits[:, self._arm_joint_ids, :]
        return torch.clamp(joint_pos, arm_joint_pos_limits[..., 0], arm_joint_pos_limits[..., 1])

    def _gripper_down_quat_w(
        self,
        obj_quat_w: torch.Tensor,
        num_envs: int,
        device: torch.device,
        dtype: torch.dtype,
        yaw_offset: float = 0.0,
    ) -> torch.Tensor:
        if self._gripper_down_yaw_w is None or self._gripper_down_yaw_w.shape[0] != num_envs:
            base_yaw = _yaw_from_quat_wxyz(obj_quat_w).to(device=device, dtype=dtype)
            self._gripper_down_yaw_offset_w = torch.empty(num_envs, device=device, dtype=dtype).uniform_(
                _GRIPPER_DOWN_YAW_OFFSET_RANGE[0],
                _GRIPPER_DOWN_YAW_OFFSET_RANGE[1],
            )
            self._gripper_down_yaw_w = (
                base_yaw + yaw_offset + self._gripper_down_yaw_offset_w
            ).clone()

        roll = torch.full((num_envs,), _GRIPPER_DOWN_ROLL_W, device=device, dtype=dtype)
        pitch = torch.full((num_envs,), _GRIPPER_DOWN_PITCH_W, device=device, dtype=dtype)
        yaw = self._gripper_down_yaw_w.to(device=device, dtype=dtype)
        return quat_from_euler_xyz(roll, pitch, yaw)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def is_episode_done(self) -> bool:
        return self._episode_done

    @property
    def step_count(self) -> int:
        return self._step_count

    @property
    def task_object_names(self) -> tuple[str, ...]:
        return _OBJECT_NAMES + (_STORAGE_BOX_NAME,)
