"""Videos and per-object failure stages for rollout.py --video_dir. Reads the scene only; never changes the rollout.

For every tracked object of an episode the furthest stage reached:
    never_reached      the fingertips never came within REACH_M of it
    reached_not_lifted the fingertips got there, but it never rose by LIFT_M
    lifted_not_in_box  it was picked up, but did not end inside the box
    in_box             it ended inside the box

close_x / close_y / close_time_s: fingertip position the first time the policy commands the gripper to close
(one value per episode, repeated on each object's row; empty if it never closes).
"""

from __future__ import annotations

import csv
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from isaaclab.utils.math import quat_apply, quat_apply_inverse

REACH_M = 0.08
LIFT_M = 0.04
SETTLE_STEPS = 60  # objects drop onto the table first
VIDEO_EVERY = 4  # env steps run at 60 Hz, so the video is 15 fps in real time
FINGERTIP_IN_HAND = (0.0, 0.0, 0.103)


class RolloutAnalysis:
    def __init__(self, out_dir: str, env, env_cfg):
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.env = env
        self.names = list(env_cfg.tracked_object_names)
        self.box = env_cfg.terminations.success.params  # same box region as the success check
        self.hand = env.scene["robot"].body_names.index("panda_hand")
        self.csv_file = open(self.dir / "analysis.csv", "w", newline="")
        self.csv = csv.writer(self.csv_file)
        self.csv.writerow(
            ["episode", "status", "object", "stage", "start_x", "start_y", "end_x", "end_y",
             "closest_cm", "max_lift_cm", "lift_time_s", "video", "close_x", "close_y", "close_time_s"]
        )

    def start(self, first_episode: int, batch: int) -> None:
        self.first, self.batch, self.steps = first_episode, batch, 0
        self.writers = [
            imageio.get_writer(self.dir / f"ep{first_episode + e + 1:02d}.mp4", fps=15, macro_block_size=8)
            for e in range(batch)
        ]
        self.state = [{} for _ in range(batch)]
        self.close = [None] * batch
        self.was_open = [False] * batch

    def step(self, obs: dict, done: torch.Tensor, actions: torch.Tensor) -> None:
        """Call before env.step(): a finished env is reset inside step, so this is its last real state."""
        scene = self.env.scene
        robot = scene["robot"]
        origins = scene.env_origins
        offset = torch.tensor(FINGERTIP_IN_HAND, device=origins.device).expand(len(origins), 3)
        tip = robot.data.body_pos_w[:, self.hand] + quat_apply(robot.data.body_quat_w[:, self.hand], offset)
        box = scene[self.box["storage_box_cfg"].name].data
        record_frame = self.steps % VIDEO_EVERY == 0
        for e in range(self.batch):
            if done[e] or self.steps < SETTLE_STEPS:
                continue
            closing = actions[e, 7].item() < 0  # gripper command: < 0 closes
            if closing and self.was_open[e] and self.close[e] is None:
                x, y = (tip[e] - origins[e])[:2].tolist()
                self.close[e] = (x, y, self.steps / 60.0)
            self.was_open[e] = self.was_open[e] or not closing
        for name in self.names:
            pos = scene[name].data.root_pos_w
            dist = (tip - pos).norm(dim=1)
            in_frame = quat_apply_inverse(box.root_quat_w, pos - box.root_pos_w)
            inside = torch.ones_like(done)
            for axis, key in enumerate(("x_range", "y_range", "z_range")):
                low, high = self.box[key]
                inside &= (in_frame[:, axis] > low) & (in_frame[:, axis] < high)
            local = pos - origins
            for e in range(self.batch):
                if done[e] or self.steps < SETTLE_STEPS:
                    continue
                s = self.state[e].setdefault(
                    name,
                    {"start": local[e].tolist(), "closest": 9.0, "lift": 0.0, "lift_time": None},
                )
                rise = local[e, 2].item() - s["start"][2]
                s["closest"] = min(s["closest"], dist[e].item())
                s["lift"] = max(s["lift"], rise)
                if s["lift_time"] is None and rise > LIFT_M:
                    s["lift_time"] = self.steps / 60.0
                s["end"], s["inside"] = local[e].tolist(), bool(inside[e])
        if record_frame:
            for e in range(self.batch):
                if not done[e]:
                    frames = [obs[k][e].cpu().numpy() for k in ("front", "wrist")]
                    self.writers[e].append_data(np.concatenate(frames, axis=1))
        self.steps += 1

    def finish(self, statuses: list[str]) -> None:
        for e, status in enumerate(statuses):
            self.writers[e].close()
            episode = self.first + e + 1
            video = f"ep{episode:02d}_{status}.mp4"
            (self.dir / f"ep{episode:02d}.mp4").rename(self.dir / video)
            close = ["", "", ""] if self.close[e] is None else [f"{v:.3f}" for v in self.close[e]]
            for name, s in self.state[e].items():
                if status == "succeeded" or s["inside"]:
                    stage = "in_box"
                elif s["lift"] > LIFT_M:
                    stage = "lifted_not_in_box"
                elif s["closest"] < REACH_M:
                    stage = "reached_not_lifted"
                else:
                    stage = "never_reached"
                self.csv.writerow(
                    [episode, status, name, stage,
                     f"{s['start'][0]:.3f}", f"{s['start'][1]:.3f}", f"{s['end'][0]:.3f}", f"{s['end'][1]:.3f}",
                     f"{s['closest'] * 100:.1f}", f"{s['lift'] * 100:.1f}",
                     "" if s["lift_time"] is None else f"{s['lift_time']:.1f}", video, *close]
                )
                print(f"[analysis] ep{episode} {name}: {stage}", flush=True)
        self.csv_file.flush()
