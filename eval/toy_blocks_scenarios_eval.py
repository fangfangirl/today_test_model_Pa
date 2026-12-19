import math
import os

import gymnasium as gym
import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
import torch
from isaaclab.assets import AssetBaseCfg, RigidObject, RigidObjectCfg
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sim.schemas import MassPropertiesCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply_inverse
from isaaclab.utils.seed import configure_seed

from leisaac.utils.domain_randomization import domain_randomization
from leisaac.utils.general_assets import parse_usd_and_create_subassets
from simulator import ASSETS_ROOT
from simulator.assets.scenes.living_room import LIVING_ROOM_CFG, LIVING_ROOM_USD_PATH
from simulator.utils.domain_randomization import (
    randomize_light_conditions,
    choose_object_reference_forms,
    randomize_objects_apart,
    _episode_torch_sample,
    _is_explicit_rollout_reset,
    _rollout_episode_id,
)
from simulator.tasks.template.single_arm_franka_cfg import (
    SingleArmFrankaObservationsCfg,
    SingleArmFrankaTaskEnvCfg,
    SingleArmFrankaTaskSceneCfg,
    SingleArmFrankaTerminationsCfg,
)

LIVING_OBJECTS_ROOT = ASSETS_ROOT / "scenes" / "living_room" / "objects"

TABLE_USD = str(ASSETS_ROOT / "scenes" / "table_0000" / "table_0000.usd")
TABLE_WORLD_POS: tuple[float, float, float] = (3.3, 1.1, 0.183)


configure_seed(42)

# 自訂評估情境（用環境變數 SCENARIO 選）。pos = 積木 x/y 偏移的半寬(m)；yaw = 偏航抖動(rad)；
# intensity = 亮度範圍；ct = 色溫範圍(K)，上下限相同就是固定色溫。public = 老師公開情境。
SCENARIOS = {
    "public":       dict(pos=0.03, yaw=0.0, min_dist=0.08, intensity=(2500.0, 8000.0), ct=(3000.0, 6500.0)),
    "wide_pos":     dict(pos=0.12, yaw=0.15, min_dist=0.10, intensity=(2500.0, 8000.0), ct=(3000.0, 6500.0)),
    "yaw_big":      dict(pos=0.03, yaw=0.5, min_dist=0.08, intensity=(2500.0, 8000.0), ct=(3000.0, 6500.0)),
    "ct_3000":      dict(pos=0.03, yaw=0.0, min_dist=0.08, intensity=(2500.0, 8000.0), ct=(3000.0, 3000.0)),
    "ct_6500":      dict(pos=0.03, yaw=0.0, min_dist=0.08, intensity=(2500.0, 8000.0), ct=(6500.0, 6500.0)),
    "ct_warm_ood":  dict(pos=0.03, yaw=0.0, min_dist=0.08, intensity=(2500.0, 8000.0), ct=(2000.0, 2500.0)),
    "ct_cool_ood":  dict(pos=0.03, yaw=0.0, min_dist=0.08, intensity=(2500.0, 8000.0), ct=(8000.0, 10000.0)),
    "dark_ood":     dict(pos=0.03, yaw=0.0, min_dist=0.08, intensity=(1000.0, 2500.0), ct=(3000.0, 6500.0)),
    "bright_ood":   dict(pos=0.03, yaw=0.0, min_dist=0.08, intensity=(8000.0, 12000.0), ct=(3000.0, 6500.0)),
    # 老師的光線與距離設定，但積木在整個工作區(訓練資料範圍)隨機擺放
    "full_space":   dict(box=((3.21, 3.60), (0.64, 1.05)), yaw=0.0, min_dist=0.08, intensity=(2500.0, 8000.0), ct=(3000.0, 6500.0)),
    # 對照組：老師的位置與光線，只差積木最近間距
    "near_8_10":    dict(pos=0.03, yaw=0.0, min_dist=0.08, max_dist=0.10, intensity=(2500.0, 8000.0), ct=(3000.0, 6500.0)),
    # 最近兩積木間距落在 6~8 公分
    "near_6_8":     dict(pos=0.03, yaw=0.0, min_dist=0.06, max_dist=0.08, intensity=(2500.0, 8000.0), ct=(3000.0, 6500.0)),
    "far_10":       dict(pos=0.03, yaw=0.0, min_dist=0.10, intensity=(2500.0, 8000.0), ct=(3000.0, 6500.0)),
    "hard_combo":   dict(pos=0.12, yaw=0.15, min_dist=0.10, intensity=(1500.0, 2500.0), ct=(2000.0, 3000.0)),
    # --- 極端 / 超出訓練範圍 ---
    "ext_dark":     dict(pos=0.03, yaw=0.0, min_dist=0.08, intensity=(200.0, 800.0), ct=(3000.0, 6500.0)),
    "ext_bright":   dict(pos=0.03, yaw=0.0, min_dist=0.08, intensity=(15000.0, 30000.0), ct=(3000.0, 6500.0)),
    "ct_1500":      dict(pos=0.03, yaw=0.0, min_dist=0.08, intensity=(2500.0, 8000.0), ct=(1500.0, 1800.0)),
    "ct_15000":     dict(pos=0.03, yaw=0.0, min_dist=0.08, intensity=(2500.0, 8000.0), ct=(12000.0, 15000.0)),
    "color_light":  dict(pos=0.03, yaw=0.0, min_dist=0.08, intensity=(2500.0, 8000.0), ct=None, color_var=1.0),
    "pos_out":      dict(pos=0.17, yaw=0.15, min_dist=0.10, intensity=(2500.0, 8000.0), ct=(3000.0, 6500.0)),
    "yaw_ext":      dict(pos=0.03, yaw=1.5, min_dist=0.08, intensity=(2500.0, 8000.0), ct=(3000.0, 6500.0)),
}



def reset_objects_near(env, env_ids, pose_ranges, min_distance, max_distance, max_retries):
    """逐 env 拒絕取樣，直到三個積木的最近間距落在 [min_distance, max_distance)。max_retries = 最多嘗試次數。"""
    names = list(pose_ranges)
    device = env.device
    ranges = {n: torch.tensor([pose_ranges[n].get(k, (0.0, 0.0)) for k in ("x", "y", "z", "roll", "pitch", "yaw")], device=device) for n in names}
    defaults = {n: env.scene[n].data.default_root_state[env_ids].clone() for n in names}
    rollout_ids = [_rollout_episode_id(env, int(i)) for i in env_ids.tolist()]
    stored = getattr(env, "_rollout_object_offsets", {})
    replay = rollout_ids and rollout_ids[0] is not None and not _is_explicit_rollout_reset(env)

    if replay:
        offsets = {n: stored[n][env_ids] for n in names}
    else:
        rows = []
        for row, episode_id in enumerate(rollout_ids):
            for k in range(max_retries):
                off = {}
                for n in names:
                    lo, hi = ranges[n][:, 0], ranges[n][:, 1]
                    off[n] = (math_utils.sample_uniform(lo, hi, (1, 6), device=device)[0] if episode_id is None
                              else _episode_torch_sample(env, f"object:{n}:near:{k}", episode_id, lo, hi))
                xy = torch.stack([defaults[n][row, :2] + off[n][:2] for n in names])
                d = torch.cdist(xy, xy) + torch.eye(len(names), device=device) * 10
                if min_distance <= d.min() < max_distance:
                    break
            else:
                print("[near] 抽不到符合間距的擺法，使用最後一次", flush=True)
            rows.append(off)
        offsets = {n: torch.stack([r[n] for r in rows]) for n in names}

    for n in names:
        asset, root, o = env.scene[n], defaults[n], offsets[n]
        pos = root[:, 0:3] + env.scene.env_origins[env_ids] + o[:, 0:3]
        quat = math_utils.quat_mul(root[:, 3:7], math_utils.quat_from_euler_xyz(o[:, 3], o[:, 4], o[:, 5]))
        asset.write_root_pose_to_sim(torch.cat([pos, quat], dim=-1), env_ids=env_ids)
        asset.write_root_velocity_to_sim(root[:, 7:13], env_ids=env_ids)
    if rollout_ids and rollout_ids[0] is not None and not replay:
        if not stored:
            stored = {n: torch.zeros((env.num_envs, 6), device=device) for n in names}
        for n in names:
            stored[n][env_ids] = offsets[n]
        env._rollout_object_offsets = stored


@configclass
class ToyBlocksCollectionEvalSceneCfg(SingleArmFrankaTaskSceneCfg):
    scene: AssetBaseCfg = LIVING_ROOM_CFG.replace(prim_path="{ENV_REGEX_NS}/Scene")
    # RectLight baked into nycu_light_collider_wooden.usd (/root/RectLight); wrap the existing prim.
    rect_light: AssetBaseCfg = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Scene/RectLight")

    table: AssetBaseCfg = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Scene/table",
        init_state=AssetBaseCfg.InitialStateCfg(pos=TABLE_WORLD_POS),
        spawn=sim_utils.UsdFileCfg(usd_path=TABLE_USD),
    )

    green_block: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Scene/green_block",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(LIVING_OBJECTS_ROOT / "Bridge" / "Bridge.usd"),
            mass_props=MassPropertiesCfg(mass=0.1),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(3.45, 0.82, 0.45),
            rot=(0.707, 0.0, 0.0, 0.707),
        ),
    )

    blue_block: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Scene/blue_block",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(LIVING_OBJECTS_ROOT / "Cylinder" / "Cylinder.usd"),
            mass_props=MassPropertiesCfg(mass=0.1),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(3.33, 0.82, 0.45),
            rot=(0.707, 0.0, 0.0, 0.707),
        ),
    )

    red_block: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Scene/red_block",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(LIVING_OBJECTS_ROOT / "Triangle" / "Triangle.usd"),
            mass_props=MassPropertiesCfg(mass=0.1),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(3.39, 0.72, 0.45),
            rot=(0.26788, -0.2733, 0.65215, 0.65441),
        ),
    )

    storage_box: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Scene/storage_box",
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(3.0, 0.8, 0.36348),
            rot=(0.707, 0.0, 0.0, 0.707),
        ),
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(LIVING_OBJECTS_ROOT / "Storage_Box" / "storage_box.usd"),
            mass_props=MassPropertiesCfg(mass=0.1),
        ),
    )


# Success when all three blocks lie within (x,y,z)_range of storage_box, in the box frame.
def toys_in_box(
    env,
    green_block_cfg: SceneEntityCfg,
    blue_block_cfg: SceneEntityCfg,
    red_block_cfg: SceneEntityCfg,
    storage_box_cfg: SceneEntityCfg,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    z_range: tuple[float, float],
) -> torch.Tensor:
    """Success: every block root within (x, y, z)_range of the storage box root, in the box's own frame.

    The block offset from the box root is rotated into the box frame, so the ranges follow the box
    when it is rotated (for example yawed by 90 degrees).
    """
    storage_box: RigidObject = env.scene[storage_box_cfg.name]
    box_pos = storage_box.data.root_pos_w
    box_quat = storage_box.data.root_quat_w

    done = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)

    for block_cfg in (green_block_cfg, blue_block_cfg, red_block_cfg):
        block: RigidObject = env.scene[block_cfg.name]
        offset = quat_apply_inverse(box_quat, block.data.root_pos_w - box_pos)
        for axis, (low, high) in enumerate((x_range, y_range, z_range)):
            done = torch.logical_and(done, offset[:, axis] > low)
            done = torch.logical_and(done, offset[:, axis] < high)

    return done


@configclass
class EvalTerminationsCfg(SingleArmFrankaTerminationsCfg):
    success = DoneTerm(
        func=toys_in_box,
        params={
            "green_block_cfg": SceneEntityCfg("green_block"),
            "blue_block_cfg": SceneEntityCfg("blue_block"),
            "red_block_cfg": SceneEntityCfg("red_block"),
            "storage_box_cfg": SceneEntityCfg("storage_box"),
            # Ranges in the storage box's own frame. Footprint relative to its root (measured: x -0.1525..0.1432,
            # y -0.1059..0.1032, i.e. 0.296 m x 0.209 m), shrunk by 1 cm on every side so a block must be
            # inside the walls. z: above the box root (box bottom) and below it + 11 cm (box is 0.109 m tall).
            "x_range": (-0.1425, 0.1332),
            "y_range": (-0.0959, 0.0932),
            "z_range": (0.0, 0.11),
        },
    )


@configclass
class ToyBlocksCollectionEvalEnvCfg(SingleArmFrankaTaskEnvCfg):
    scene: ToyBlocksCollectionEvalSceneCfg = ToyBlocksCollectionEvalSceneCfg(env_spacing=15.0)  # kitchen is 12.1 m x 7.0 m; envs must not overlap
    observations: SingleArmFrankaObservationsCfg = SingleArmFrankaObservationsCfg()
    terminations: EvalTerminationsCfg = EvalTerminationsCfg()
    task_description: str = "pick up the bridge, the cylinder and the triangle and place them into the storage box."  # set from the template
    tracked_object_names: list[str] = ["green_block", "blue_block", "red_block"]
    fixed_object_names: list[str] = ["storage_box"]
    recorded_light_names: list[str] = ["rect_light"]
    # Object Properties axis (STAR-Gen S-PROP): phrases as in the task configuration; evaluation uses
    # the name form and the color form equally often. The objects never change.
    object_references: dict[str, dict[str, str]] = {
        "green_block": {"name": "bridge", "color": "green object"},
        "blue_block": {"name": "cylinder", "color": "blue object"},
        "red_block": {"name": "triangle", "color": "red object"},
    }
    reference_weights: dict[str, float] = {"name": 0.5, "color": 0.5}
    task_description_template: str = "pick up the {green_block}, the {blue_block} and the {red_block} and place them into the storage box."

    def __post_init__(self) -> None:
        super().__post_init__()
        self.episode_length_s = 60  # graded episode length for this task

        self.viewer.eye = (0.8, 0.87, 0.67)
        self.viewer.lookat = (0.4, -1.3, -0.2)
        self.dynamic_reset_gripper_effort_limit = False

        self.scene.robot.init_state.pos = (3.3, 0.35, 0.28)
        self.scene.robot.init_state.rot = (0.707, 0.0, 0.0, 0.707)

        self.scene.front.offset.pos = (3.3, 2.55, 1.1)
        self.scene.front.offset.rot = (0.0, 0.0, -0.58292, -0.81253)
        self.scene.front.offset.convention = "opengl"
        self.scene.front.spawn.focal_length = 55

        self.scene.robot.init_state.joint_pos = {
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

        parse_usd_and_create_subassets(LIVING_ROOM_USD_PATH, self)

        sc = SCENARIOS[os.environ.get("SCENARIO", "public")]
        yaw = sc["yaw"]

        def rng(name):
            if "box" in sc:  # 絕對範圍 -> 換算成相對各積木 init 位置的偏移
                x0, y0, _ = getattr(self.scene, name).init_state.pos
                (x1, x2), (y1, y2) = sc["box"]
                r = {"x": (x1 - x0, x2 - x0), "y": (y1 - y0, y2 - y0), "z": (0.0, 0.0)}
            else:
                half = sc["pos"]
                r = {"x": (-half, half), "y": (-half, half), "z": (0.0, 0.0)}
            if yaw:
                r["yaw"] = (-yaw, yaw)
            return r

        ranges = {n: rng(n) for n in ("green_block", "blue_block", "red_block")}
        if "max_dist" in sc:
            placement = EventTerm(func=reset_objects_near, mode="reset", params=dict(
                pose_ranges=ranges, min_distance=sc["min_dist"], max_distance=sc["max_dist"], max_retries=2000))
        else:
            placement = randomize_objects_apart(pose_ranges=ranges, min_distance=sc["min_dist"])
        domain_randomization(
            self,
            random_options=[
                placement,
                randomize_light_conditions(
                    "rect_light",
                    intensity_range=sc["intensity"],
                    color_variation=sc.get("color_var", 0.0),
                    textures=[],
                    color_temperature_range=sc["ct"],
                ),
                choose_object_reference_forms(self.reference_weights),
            ],
        )


TASK_ID = "Custom-ToyBlocksCollection-Scenarios-v0"

gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}:ToyBlocksCollectionEvalEnvCfg"},
)
