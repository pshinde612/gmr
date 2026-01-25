#!/usr/bin/env python3
"""
Convert GMR/retargeter outputs (qpos_list etc.) to a TWIST-compatible motion .pkl

Usage example:
    python convert_gmr_to_twist_pkl.py \
        --save_path /path/to/motion.pkl \
        --fps 60 \
        --qpos_np input_qpos.npy \
        --body_world_np body_world_pos.npy \
        --body_names body_names.txt

If you only have qpos_list (as in your snippet), call the save_twist_pkl(...) function
from your script directly with qpos_list and (optionally) body_world_pos_list and body_names.
"""
import argparse
import pickle
import numpy as np
from typing import Optional, Sequence

def quat_conjugate(q: np.ndarray) -> np.ndarray:
    qc = q.copy()
    qc[..., 0:3] = -qc[..., 0:3]
    return qc

def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    x1, y1, z1, w1 = q1[...,0], q1[...,1], q1[...,2], q1[...,3]
    x2, y2, z2, w2 = q2[...,0], q2[...,1], q2[...,2], q2[...,3]
    w = w1*w2 - x1*x2 - y1*y2 - z1*z2
    x = w1*x2 + x1*w2 + y1*z2 - z1*y2
    y = w1*y2 - x1*z2 + y1*w2 + z1*x2
    z = w1*z2 + x1*y2 - y1*x2 + z1*w2
    return np.stack([x,y,z,w], axis=-1)

def quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    v_quat = np.concatenate([v[..., :3], np.zeros_like(v[..., :1])], axis=-1)
    q_conj = quat_conjugate(q)
    tmp = quat_mul(q, v_quat)
    rotated = quat_mul(tmp, q_conj)
    return rotated[..., :3]

def world_to_local_body_pos(root_pos: np.ndarray, root_rot: np.ndarray, body_world_pos: np.ndarray) -> np.ndarray:
    T = root_pos.shape[0]
    root_pos_exp = root_pos[:, None, :]            # (T,1,3)
    root_rot_exp = root_rot[:, None, :]            # (T,1,4)
    v = body_world_pos - root_pos_exp              # (T,num_bodies,3)
    root_rot_flat = root_rot_exp.reshape(-1, 4)
    v_flat = v.reshape(-1, 3)
    q_conj = quat_conjugate(root_rot_flat)
    local_flat = quat_rotate(q_conj, v_flat)
    local = local_flat.reshape(T, body_world_pos.shape[1], 3)
    return local

def save_twist_pkl(save_path: str,
                   motion_fps: float,
                   qpos_list: Sequence[np.ndarray],
                   local_body_pos_list: Optional[np.ndarray] = None,
                   body_world_pos_list: Optional[np.ndarray] = None,
                   body_names: Optional[Sequence[str]] = None):
    qpos_arr = np.asarray(qpos_list)
    T = qpos_arr.shape[0]
    root_pos = np.asarray([qp[:3] for qp in qpos_arr], dtype=np.float32)
    root_rot = np.asarray([qp[3:7] for qp in qpos_arr], dtype=np.float32)  # expects [x,y,z,w]
    dof_pos = np.asarray([qp[7:] for qp in qpos_arr], dtype=np.float32)

    if local_body_pos_list is None and body_world_pos_list is not None:
        body_world_pos = np.asarray(body_world_pos_list, dtype=np.float32)
        assert body_world_pos.shape[0] == T, "body_world_pos_list length must match qpos_list length"
        local_body_pos = world_to_local_body_pos(root_pos, root_rot, body_world_pos)
    elif local_body_pos_list is not None:
        local_body_pos = np.asarray(local_body_pos_list, dtype=np.float32)
        assert local_body_pos.shape[0] == T, "local_body_pos_list length must match qpos_list length"
    else:
        # create a minimal dummy entry if none provided (not ideal)
        print("Warning: no local_body_pos or body_world_pos provided. Creating dummy single-body local_body_pos.")
        local_body_pos = np.zeros((T, 1, 3), dtype=np.float32)
        if body_names is None:
            body_names = ["body_0"]

    if body_names is None:
        num_bodies = local_body_pos.shape[1]
        body_names = [f"body_{i}" for i in range(num_bodies)]

    motion_data = {
        "fps": float(motion_fps),
        "root_pos": root_pos,             # (T,3)
        "root_rot": root_rot,             # (T,4) [x,y,z,w]
        "dof_pos": dof_pos,               # (T, num_dof)
        "local_body_pos": local_body_pos, # (T, num_bodies, 3)
        "link_body_list": list(body_names)  # list of strings
    }

    with open(save_path, "wb") as f:
        pickle.dump(motion_data, f)
    print(f"Saved TWIST-compatible motion .pkl to {save_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--save_path", required=True)
    parser.add_argument("--fps", type=float, required=True)
    parser.add_argument("--qpos_np", type=str, required=True,
                        help="npy file with qpos_list (T, qpos_dim) or a .npz containing 'qpos'")
    parser.add_argument("--body_world_np", type=str, default=None,
                        help="optional npy file (T, num_bodies, 3) of world-space body positions")
    parser.add_argument("--body_names", type=str, default=None,
                        help="optional newline-separated text file listing body names")
    args = parser.parse_args()

    qpos_arr = np.load(args.qpos_np)
    body_world_pos = None
    body_names = None
    if args.body_world_np:
        body_world_pos = np.load(args.body_world_np)
    if args.body_names:
        with open(args.body_names, "r") as f:
            body_names = [ln.strip() for ln in f if ln.strip()]

    save_twist_pkl(args.save_path, args.fps, qpos_arr,
                   local_body_pos_list=None,
                   body_world_pos_list=body_world_pos,
                   body_names=body_names)

if __name__ == "__main__":
    main()