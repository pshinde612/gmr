# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.17.3
#   kernelspec:
#     display_name: default
#     language: python
#     name: python3
# ---

# %% [markdown]
# # **SEW-MIMIC Performance Benchmarking**

# %% [markdown]
# ## Setup

# %%
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import mujoco

from benchmark_info import IK_SOLVERS, BONE_MAPPING
from inspect_ import BVH_TO_FULL_BODY, compute_cosine_similarity, matrix_to_quat_xyzw
from mjfk import MJFK
from projects.shared_devices.offline_lafan_bvh_reader import LafanBVHReader

# %%
# _REPO_ROOT = Path.cwd().parents[1]
# _REPO_ROOT = Path.cwd().parents[0]
_REPO_ROOT = Path.cwd()

LOG_ROOTS: list[Path] = [
    # Path(".").resolve(),
    Path("~/GitHub/lafan_dataset_upper").expanduser(),
]
LOG_PATTERN = "*.csv"  # tweak if you keep logs under a custom naming scheme
LOG_LIMIT = 5  # set to None to scan all matching logs
SNAKEVIZ_PROFILE_PATH = Path("cosine_similarity.prof")

G1_XML = _REPO_ROOT / "projects" / "g1_upper_body_teleop" / "g1" / "g1_29dof_position_ctrl.xml"

# %% [markdown]
# ## Helpers

# %%
BVH_TO_OXR_FULL_BODY: dict[str, int] = {name: int(bone) for name, bone in BVH_TO_FULL_BODY.items()}

_ROBOT_BONE_MAPPING = BONE_MAPPING["Unitree_G1"]

# %% [markdown]
# ## Load data
#
# A log is considered valid if it ends with `_{SOLVER}.csv` (matching `benchmark_info.IK_SOLVERS`)
# and contains `wall_clock_time` and `ik_time` columns written by `BenchmarkLogger`.

# %%
def _is_benchmark_csv(path: Path) -> bool:
    try:
        df = pd.read_csv(path, nrows=1)
    except Exception:
        return False
    return len(df) > 0 and {"wall_clock_time", "ik_time"} <= set(df.columns)


def _solver_from_path(path: Path) -> str | None:
    for key in IK_SOLVERS:
        if path.name.endswith(f"_{key}.csv"):
            return key
    return None


def find_logs(
    roots: Iterable[Path], pattern: str = LOG_PATTERN
) -> list[tuple[Path, str]]:
    logs: list[tuple[Path, str]] = []
    for root in roots:
        if not root.exists():
            continue
        for csv_path in root.rglob(pattern):
            solver_key = _solver_from_path(csv_path)
            if not solver_key or not _is_benchmark_csv(csv_path):
                continue
            logs.append((csv_path, solver_key))
    # Deduplicate by path while preserving order
    seen: set[Path] = set()
    unique_logs: list[tuple[Path, str]] = []
    for csv_path, solver_key in logs:
        if csv_path in seen:
            continue
        unique_logs.append((csv_path, solver_key))
        seen.add(csv_path)
    unique_logs = sorted(unique_logs)
    if LOG_LIMIT:
        unique_logs = unique_logs[:LOG_LIMIT]
    return unique_logs


logs = find_logs(LOG_ROOTS)

# %% [markdown]
# ### Prepare data
#
# - Speed metric is IK time (converted to ms).
# - Accuracy metric is cosine similarity against the source BVH (vector strategy).



# %% [markdown]
# ## Calculate

# %% [markdown]
# ### Cosine similarity
#
# For each log, pair it with the corresponding BVH (same directory, same stem minus `_{SOLVER}`),
# run FK through the G1 model, and compute cosine similarity using the `inspect_.py` vector strategy.

# %%
def _match_bvh(csv_path: Path, solver_key: str) -> Path | None:
    stem = csv_path.stem
    base = stem.rsplit(f"_{solver_key}", 1)[0]
    if not base:
        return None
    direct = csv_path.with_name(f"{base}.bvh")
    if direct.exists():
        return direct
    # Fallback: nearest BVH sharing the base prefix
    matches = sorted(csv_path.parent.glob(f"{base}*.bvh"))
    return matches[0] if matches else None


def _load_qpos_columns(df: pd.DataFrame) -> list[str]:
    qcols = [c for c in df.columns if c.startswith("qpos_")]
    return sorted(qcols, key=lambda x: int(x.split("_")[1])) if qcols else []


def compute_min_singular_value(
    qpos: np.ndarray,
    fk: MJFK, # Use the existing FK solver which holds model/data
    right_dof_indices: list[int],
    left_dof_indices: list[int],
    right_ee_id: int,
    left_ee_id: int,
) -> float:
    """Compute the minimum singular value of the arm Jacobians using MuJoCo."""
    # Set robot state to compute Jacobian
    fk.data.qpos[:] = qpos
    mujoco.mj_kinematics(fk.model, fk.data) 
    mujoco.mj_comPos(fk.model, fk.data) # Needed? mj_kinematics updates xpos/xquat. mj_jacBody needs those.
    
    # Right arm Jacobian
    jacp = np.zeros((3, fk.model.nv))
    jacr = np.zeros((3, fk.model.nv))
    mujoco.mj_jacBody(fk.model, fk.data, jacp, jacr, right_ee_id)
    
    # Slice columns for arm joints
    # Stack [jacp; jacr] -> 6xN matrix
    J_right = np.vstack([jacp, jacr])[:, right_dof_indices]
    
    # Left arm Jacobian
    mujoco.mj_jacBody(fk.model, fk.data, jacp, jacr, left_ee_id)
    J_left = np.vstack([jacp, jacr])[:, left_dof_indices]
    
    # Compute SVD
    # J is 6x7 usually.
    sv_right = np.linalg.svd(J_right, compute_uv=False)
    min_sv_right = sv_right[-1] if len(sv_right) > 0 else 0.0
    
    sv_left = np.linalg.svd(J_left, compute_uv=False)
    min_sv_left = sv_left[-1] if len(sv_left) > 0 else 0.0

    return min(min_sv_right, min_sv_left)


def compute_cosine_from_log(
    csv_path: Path,
    solver_key: str,
    fk: MJFK,
    right_dof_indices: list[int],
    left_dof_indices: list[int],
    right_ee_id: int,
    left_ee_id: int,
    strategy: str = "vector",
) -> tuple[str, str, list[float], list[float], list[float]] | None:
    df = pd.read_csv(csv_path)
    if "wall_clock_time" not in df or "ik_time" not in df:
        return None

    qpos_cols = _load_qpos_columns(df)
    if not qpos_cols:
        return None

    qpos_array = df[qpos_cols].to_numpy(dtype=float, copy=False)
    if qpos_array.shape[1] != fk.model.nq:
        return None
    wall_times = df["wall_clock_time"].to_numpy(dtype=float, copy=False)
    ik_times = df["ik_time"].to_numpy(dtype=float, copy=False)

    bvh_path = _match_bvh(csv_path, solver_key)
    if not bvh_path or not bvh_path.exists():
        print(f"Warning: No matching BVH found for {csv_path.name}")
        return None

    bvh_reader = LafanBVHReader(bvh_path, playback_speed=1.0, loop_mode="once", unit_scale=0.01)
    frame_time = bvh_reader.bvh.frame_time
    n_frames = bvh_reader.bvh.num_frames
    frame_indices = np.clip((wall_times / frame_time).astype(int), 0, n_frames - 1)
    required_frames = np.unique(frame_indices)

    # Cache BVH FK once per frame instead of recomputing for every log row.
    human_cache: dict[int, tuple[dict[int, np.ndarray], dict[int, np.ndarray]]] = {}
    for frame_idx in required_frames:
        transforms = bvh_reader.bvh.global_transforms(int(frame_idx))
        human_positions: dict[int, np.ndarray] = {}
        human_rotations: dict[int, np.ndarray] = {}
        for joint_name, transform in transforms.items():
            bone_id = BVH_TO_OXR_FULL_BODY.get(joint_name)
            if bone_id is None:
                continue
            human_positions[bone_id] = (transform[:3, 3] * bvh_reader.unit_scale).astype(np.float32)
            human_rotations[bone_id] = matrix_to_quat_xyzw(transform[:3, :3]).astype(np.float32)
        human_cache[int(frame_idx)] = (human_positions, human_rotations)

    if not human_cache:
        return None

    solver_label = IK_SOLVERS[solver_key]["name"]
    human_mapping = BONE_MAPPING["OpenXR"]
    robot_bodies = list(zip(fk.body_ids, fk.body_names))

    cosines: list[float] = []
    singularities: list[float] = []
    times_ms: list[float] = []

    for frame_idx, qpos, ik_t in zip(frame_indices, qpos_array, ik_times):
        human_positions, human_rotations = human_cache.get(int(frame_idx), (None, None))
        if human_positions is None:
            continue

        # Compute Singularity
        min_sv = compute_min_singular_value(
            qpos, fk, right_dof_indices, left_dof_indices, right_ee_id, left_ee_id
        )
        singularities.append(min_sv)
        times_ms.append(ik_t * 1000.0) # Convert to ms

        # Compute FK for accuracy check
        robot_pose = fk.forward(qpos)
        robot_positions: dict[int, np.ndarray] = {}
        robot_rotations: dict[int, np.ndarray] = {}
        for body_id, body_name in robot_bodies:
            pos, quat = robot_pose[body_name]
            robot_positions[body_id] = pos.astype(np.float32, copy=False)
            robot_rotations[body_id] = quat.astype(np.float32, copy=False)

        frame_cosines = compute_cosine_similarity(
            strategy,
            human_positions,
            human_rotations,
            robot_positions,
            robot_rotations,
            human_mapping,
            _ROBOT_BONE_MAPPING,
        )
        if not frame_cosines:
            cosines.append(np.nan) # Keep alignment
        else:
            cosines.append(float(np.mean(list(frame_cosines.values()))))

    # Filter out NaNs if any
    valid_indices = [i for i, v in enumerate(cosines) if not np.isnan(v)]
    if not valid_indices:
        return None

    final_cosines = [cosines[i] for i in valid_indices]
    final_singularities = [singularities[i] for i in valid_indices]
    final_times = [times_ms[i] for i in valid_indices]

    return solver_label, csv_path.name, final_cosines, final_singularities, final_times


def compute_accuracy_df(logs: list[tuple[Path, str]], fk_solver: MJFK, strategy: str = "vector") -> pd.DataFrame:
    """Compute cosine similarity DataFrame for provided logs using preallocated arrays."""
    # Get joint indices (DOF indices) from MuJoCo model
    # Right arm
    right_joint_names = [
        "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
        "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint"
    ]
    right_dof_indices = []
    for name in right_joint_names:
        idx = mujoco.mj_name2id(fk_solver.model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if idx >= 0:
            dof_adr = fk_solver.model.jnt_dofadr[idx]
            right_dof_indices.append(dof_adr)

    # Left arm
    left_joint_names = [
        "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
        "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint"
    ]
    left_dof_indices = []
    for name in left_joint_names:
        idx = mujoco.mj_name2id(fk_solver.model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if idx >= 0:
            dof_adr = fk_solver.model.jnt_dofadr[idx]
            left_dof_indices.append(dof_adr)

    # End effector IDs
    right_ee_id = mujoco.mj_name2id(fk_solver.model, mujoco.mjtObj.mjOBJ_BODY, "right_hand_palm_link")
    left_ee_id = mujoco.mj_name2id(fk_solver.model, mujoco.mjtObj.mjOBJ_BODY, "left_hand_palm_link")
    
    # Fallback if palm link not found (try hand link, then wrist link)
    if right_ee_id < 0:
        # print("Warning: right_hand_palm_link not found, trying right_hand_index_1_link")
        right_ee_id = mujoco.mj_name2id(fk_solver.model, mujoco.mjtObj.mjOBJ_BODY, "right_hand_index_1_link")
    if right_ee_id < 0:
        print("Warning: right_hand bodies not found, falling back to right_wrist_yaw_link")
        right_ee_id = mujoco.mj_name2id(fk_solver.model, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link")

    if left_ee_id < 0:
        # print("Warning: left_hand_palm_link not found, trying left_hand_index_1_link")
        left_ee_id = mujoco.mj_name2id(fk_solver.model, mujoco.mjtObj.mjOBJ_BODY, "left_hand_index_1_link")
    if left_ee_id < 0:
        print("Warning: left_hand bodies not found, falling back to left_wrist_yaw_link")
        left_ee_id = mujoco.mj_name2id(fk_solver.model, mujoco.mjtObj.mjOBJ_BODY, "left_wrist_yaw_link")

    results: list[tuple[str, str, list[float], list[float], list[float]]] = []
    total = 0
    for csv_path, solver_key in logs:
        try:
            res = compute_cosine_from_log(
                csv_path, 
                solver_key, 
                fk_solver, 
                right_dof_indices,
                left_dof_indices,
                right_ee_id,
                left_ee_id,
                strategy=strategy
            )
        except Exception as exc:  # noqa: BLE001
            print(f"Warning: failed to compute cosine for {csv_path.name}: {exc}")
            import traceback
            traceback.print_exc()
            continue
        if res is None:
            continue
        solver_label, source_name, cosines, singularities, times = res
        if not cosines:
            continue
        results.append((solver_label, source_name, cosines, singularities, times))
        total += len(cosines)

    if not results or total == 0:
        return pd.DataFrame(columns=["solver", "cosine", "source_file", "min_sv", "ik_time_ms"])

    cosines_arr = np.empty(total, dtype=np.float32)
    singularities_arr = np.empty(total, dtype=np.float32)
    times_arr = np.empty(total, dtype=np.float32)
    solvers_arr = np.empty(total, dtype=object)
    sources_arr = np.empty(total, dtype=object)

    idx = 0
    for solver_label, source_name, cos_vals, sing_vals, time_vals in results:
        n = len(cos_vals)
        cosines_arr[idx : idx + n] = cos_vals
        singularities_arr[idx : idx + n] = sing_vals
        times_arr[idx : idx + n] = time_vals
        solvers_arr[idx : idx + n] = solver_label
        sources_arr[idx : idx + n] = source_name
        idx += n

    return pd.DataFrame(
        {
            "solver": solvers_arr,
            "cosine": cosines_arr,
            "source_file": sources_arr,
            "min_sv": singularities_arr,
            "ik_time_ms": times_arr,
        }
    )


# %%
import cProfile
fk_solver = MJFK(G1_XML)
SNAKEVIZ_PROFILE_PATH.unlink(missing_ok=True)
profiler = cProfile.Profile()
profiler.enable()
accuracy_df = compute_accuracy_df(logs, fk_solver, strategy="vector")
profiler.disable()
profiler.dump_stats(SNAKEVIZ_PROFILE_PATH)
print(f"cProfile stats saved for snakeviz: {SNAKEVIZ_PROFILE_PATH.resolve()}")
accuracy_df.head()

# %%
# To visualize in snakeviz (requires `pip install snakeviz`), run:
# !snakeviz {SNAKEVIZ_PROFILE_PATH}

# %% [markdown]
# #### Near-singularity
#
# Duplicate each metric into two "scenarios" so the boxplots render two columns per solver.
# Adjust `scenario_noise` or replace this helper once you have true near-singularity samples.

# %%
def split_by_singularity(
    df: pd.DataFrame,
    value_col: str,
    threshold: float = 0.015,
) -> pd.DataFrame:
    if df.empty or "min_sv" not in df:
        return pd.DataFrame(columns=["solver", "scenario", "value"])
    
    # Nominal: All data (per user request)
    # Near-singularity: min_sv < threshold
    
    near_mask = df["min_sv"] < threshold
    
    nominal_df = df.copy()
    nominal_df["scenario"] = "Nominal"
    nominal_df["value"] = nominal_df[value_col]
    
    near_df = df[near_mask].copy()
    near_df["scenario"] = "Near-singularity"
    near_df["value"] = near_df[value_col]
    
    print(f"Data Split Report (Threshold {threshold}):")
    print(f"  Nominal: {len(nominal_df)} samples")
    print(f"  Near-singularity: {len(near_df)} samples")


    return pd.concat([nominal_df, near_df], ignore_index=True)


accuracy_plot = split_by_singularity(
    accuracy_df,
    value_col="cosine",
    threshold=0.015,
)


speed_plot = split_by_singularity(
    accuracy_df,  # Using accuracy_df because it contains ik_time_ms
    value_col="ik_time_ms",
    threshold=0.015,
)

# %% [markdown]
# ## Plot
#
# Two side-by-side seaborn boxplots mirroring the provided mockup.

# %%
# %%
sns.set_theme(style="whitegrid", context="talk", font_scale=1.1)
plt.rcParams["figure.dpi"] = 140
# Prefer Inter, fall back to sans-serif
plt.rcParams["font.family"] = ["Inter", "sans-serif"]
plt.rcParams["axes.titleweight"] = "bold"
plt.rcParams["axes.titlesize"] = 16
plt.rcParams["axes.labelweight"] = "semibold"

# Define a premium color palette
# Using distinct colors for the scenarios
custom_palette = {
    "Nominal": "#4C72B0",  # Muted Blue
    "Near-singularity": "#C44E52",  # Muted Red
}

fig, axes = plt.subplots(1, 2, figsize=(16, 7), tight_layout=True)
ax_acc, ax_speed = axes

# Accuracy Plot
sns.boxplot(
    data=accuracy_plot,
    x="solver",
    y="value",
    hue="scenario",
    palette=custom_palette,
    ax=ax_acc,
    linewidth=1.5,
    width=0.4,  # Narrower bars
    fliersize=3,
    saturation=0.85,
)
ax_acc.set_title("Orientation Accuracy")
ax_acc.set_ylabel("Cosine Similarity")
ax_acc.set_xlabel("")
# Optional: Add a reference line for perfect accuracy
ax_acc.axhline(1.0, color="gray", linestyle="--", linewidth=1, alpha=0.6, zorder=0)

# Move legend to bottom center
sns.move_legend(
    ax_acc, "lower center",
    bbox_to_anchor=(0.5, -0.25),
    ncol=2,
    title=None,
    frameon=False,
)

# Speed Plot
sns.boxplot(
    data=speed_plot,
    x="solver",
    y="value",
    hue="scenario",
    palette=custom_palette,
    ax=ax_speed,
    linewidth=1.5,
    width=0.4,  # Narrower bars
    fliersize=3,
    saturation=0.85,
)
ax_speed.set_title("Solver Latency")
ax_speed.set_yscale("log")
ax_speed.set_ylim(0.1, 100)
ax_speed.set_ylabel("IK Time (ms)")
ax_speed.set_xlabel("")

# Remove duplicate legend
if ax_speed.legend_:
    ax_speed.legend_.remove()

# Common Stying
for ax in axes:
    # Clean up spines
    sns.despine(ax=ax, trim=True, offset=5)
    
    # Improve grid
    # Major grid
    ax.grid(axis='y', color='gray', linestyle='-', linewidth=0.5, alpha=0.2, which='major')
    # Minor grid (helpful for log scale)
    ax.grid(axis='y', color='gray', linestyle=':', linewidth=0.5, alpha=0.15, which='minor')
    
    ax.grid(axis='x', visible=False)
    
    # Remove tick marks for cleaner look
    ax.tick_params(axis='both', which='both', length=0)

fig.suptitle("Human-Robot Pose Retargeting Benchmarks", fontsize=20, weight="bold", y=1.02)

out_file = Path("benchmark_plot.png")
plt.savefig(out_file, dpi=300, bbox_inches="tight")
print(f"Plot saved to {out_file.resolve()}")
plt.show()