import argparse
import pathlib
import time
import sys
import mujoco as mj
import mujoco.viewer as mjv
from general_motion_retargeting import GeneralMotionRetargeting as GMR
from general_motion_retargeting import RobotMotionViewer
from general_motion_retargeting.utils.lafan1 import load_lafan1_file
from general_motion_retargeting import ROBOT_XML_DICT, ROBOT_BASE_DICT, VIEWER_CAM_DISTANCE_DICT
from rich import print
from tqdm import tqdm
import os
import numpy as np
from benchmark_logger_gmr import BenchmarkLogger
from rich.console import Console
from rich.table import Table


def _print_joint_mapping(model: mj.MjModel) -> None:
    console = Console()
    table = Table(title="MuJoCo Joint Index-Name Mapping")
    table.add_column("Index", justify="right")
    table.add_column("Joint Name")
    for joint_index in range(model.njnt):
        joint_name = mj.mj_id2name(model, mj.mjtObj.mjOBJ_JOINT, joint_index)
        table.add_row(str(joint_index), joint_name or "<unnamed>")
    console.print(table)

if __name__ == "__main__":

    HERE = pathlib.Path(__file__).parent

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--bvh_file",
        help="BVH motion file to load.",
        required=True,
        type=str,
    )

    parser.add_argument(
        "--robot",
        choices=["unitree_g1", "unitree_g1_with_hands", "booster_t1", "stanford_toddy", "fourier_n1", "engineai_pm01"],
        default="unitree_g1",
    )

    parser.add_argument(
        "--record_video",
        action="store_true",
        default=False,
    )
    parser.add_argument(
        "--no_viewer",
        action="store_true",
        help="Run headless without launching the MuJoCo viewer (disables video recording).",
    )

    parser.add_argument(
        "--video_path",
        type=str,
        default="videos/example.mp4",
    )

    parser.add_argument(
        "--rate_limit",
        action="store_true",
        default=False,
        help=(
            "Synchronize playback to wall-clock time. Source BVH frames are selected "
            "from elapsed time at 30 Hz instead of advancing one frame per loop."
        ),
    )
    parser.add_argument(
        "--max_fr",
        type=int,
        default=60,
        help="Maximum control/render loop rate used with --rate_limit.",
    )
    parser.add_argument(
        "--playback_speed",
        type=float,
        default=1.0,
        help="Playback speed multiplier used with --rate_limit.",
    )

    parser.add_argument(
        "--save_path",
        default=None,
        help="Path to save the robot motion.",
    )

    parser.add_argument(
        "--log_file",
        default=None,
        help="Path to save the benchmark log file csv.",
    )
    parser.add_argument(
        "--ik_config",
        default=None,
        help="Optional IK config JSON path. Defaults to the robot/source mapping.",
    )
    parser.add_argument(
        "--diagnostics",
        action="store_true",
        help="Print MuJoCo joint index-name mapping and exit",
    )


    args = parser.parse_args()

    if args.no_viewer and args.record_video:
        print("Disabling --record_video because --no_viewer is set.")
        args.record_video = False
    if args.max_fr <= 0:
        print("--max_fr must be greater than 0.")
        sys.exit(1)
    if args.playback_speed <= 0:
        print("--playback_speed must be greater than 0.")
        sys.exit(1)

    if args.save_path is not None:
        save_dir = os.path.dirname(args.save_path)
        if save_dir:  # Only create directory if it's not empty
            os.makedirs(save_dir, exist_ok=True)
        qpos_list = []


    # Load SMPLX trajectory
    lafan1_data_frames, actual_human_height = load_lafan1_file(args.bvh_file)


    # Initialize the retargeting system
    retargeter = GMR(
        src_human="bvh",
        tgt_robot=args.robot,
        actual_human_height=actual_human_height,
        ik_config_path=args.ik_config,
    )

    logger = None
    if args.log_file:
        try:
            model = mj.MjModel.from_xml_path(str(ROBOT_XML_DICT[args.robot]))
            data = mj.MjData(model)
            logger = BenchmarkLogger(model, data, args.log_file)
            G1_BODY_NAMES = [
                "pelvis",
                "left_hip_pitch_link", "left_hip_roll_link", "left_hip_yaw_link",
                "left_knee_link", "left_ankle_pitch_link", "left_ankle_roll_link", "left_toe_link",
                "pelvis_contour_link",
                "right_hip_pitch_link", "right_hip_roll_link", "right_hip_yaw_link",
                "right_knee_link", "right_ankle_pitch_link", "right_ankle_roll_link", "right_toe_link",
                "waist_yaw_link", "waist_roll_link", "torso_link", "head_link",
                "head_mocap", "imu_in_torso",
                "left_shoulder_pitch_link", "left_shoulder_roll_link", "left_shoulder_yaw_link",
                "left_elbow_link", "left_wrist_roll_link", "left_wrist_pitch_link",
                "left_wrist_yaw_link", "left_rubber_hand",
                "right_shoulder_pitch_link", "right_shoulder_roll_link", "right_shoulder_yaw_link",
                "right_elbow_link", "right_wrist_roll_link", "right_wrist_pitch_link",
                "right_wrist_yaw_link", "right_rubber_hand",
            ]
            body_ids = [mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, n) for n in G1_BODY_NAMES]
            pelvis_id = body_ids[0]
            print(f"Logging benchmark data to {args.log_file}")
        except Exception as e:
            print(f"Error initializing logger: {e}")
            sys.exit(1)

    if args.diagnostics:
        model = mj.MjModel.from_xml_path(str(ROBOT_XML_DICT[args.robot]))
        _print_joint_mapping(model)
        sys.exit(0)

    motion_fps = 30

    robot_motion_viewer = None
    if not args.no_viewer:
        robot_motion_viewer = RobotMotionViewer(robot_type=args.robot,
                                                motion_fps=motion_fps,
                                                transparent_robot=0,
                                                record_video=args.record_video,
                                                video_path=args.video_path,
                                                # video_width=2080,
                                                # video_height=1170
                                                )

    # FPS measurement variables
    fps_counter = 0
    fps_start_time = time.time()
    fps_display_interval = 2.0  # Display FPS every 2 seconds

    print(f"mocap_frame_rate: {motion_fps}")

    # Create tqdm progress bar for the total number of frames
    pbar = tqdm(total=len(lafan1_data_frames), desc="Retargeting")

    # Start playback. Without --rate_limit, preserve the original frame-driven mode.
    i = 0
    last_progress_frame = -1
    sim_start_time = time.time()

    root_pos_list, root_rot_list = [], []
    dof_pos_list, local_body_pos_list = [], []
    while i < len(lafan1_data_frames):
        loop_start_time = time.time()
        elapsed_time = loop_start_time - sim_start_time

        if args.rate_limit:
            frame_index = int(elapsed_time * args.playback_speed * motion_fps)
            if frame_index >= len(lafan1_data_frames):
                break
            i = frame_index
        else:
            frame_index = i

        # FPS measurement
        fps_counter += 1
        if loop_start_time - fps_start_time >= fps_display_interval:
            actual_fps = fps_counter / (loop_start_time - fps_start_time)
            print(f"Actual rendering FPS: {actual_fps:.2f}")
            fps_counter = 0
            fps_start_time = loop_start_time

        # Update progress bar
        if args.rate_limit:
            progress_delta = frame_index - last_progress_frame
            if progress_delta > 0:
                pbar.update(progress_delta)
                last_progress_frame = frame_index
        else:
            pbar.update(1)

        # Update task targets.
        smplx_data = lafan1_data_frames[frame_index]

        start_time = time.time()
        # retarget
        qpos = retargeter.retarget(smplx_data)

        ik_time = time.time() - start_time


        q = qpos.copy()

        # Root position and quaternion (convert wxyz -> xyzw)
        root_pos_list.append(q[:3].astype(np.float32))
        root_rot_list.append(np.array([q[4], q[5], q[6], q[3]], dtype=np.float32))

        # Select the 23 actuated joints used by TWIST (no wrist pitch/yaw)
        G1_DOF_INDICES = [
            7, 8, 9, 10, 11, 12,          # left leg
            13, 14, 15, 16, 17, 18,       # right leg
            19, 20, 21,                   # waist yaw/roll/pitch
            22, 23, 24, 25,               # left shoulder/elbow
            29, 30, 31, 32,               # right shoulder/elbow
        ]
        dof_pos_list.append(q[G1_DOF_INDICES].astype(np.float32))
        # print("")
        # console = Console()
        # table = Table(title="MuJoCo Joint Index-Name Mapping - for TWIST-relevant joints")
        # table.add_column("Index", justify="right")
        # table.add_column("Joint Name")
        # for joint_index in G1_DOF_INDICES:
        #     joint_name = mj.mj_id2name(model, mj.mjtObj.mjOBJ_JOINT, joint_index)
        #     table.add_row(str(joint_index), joint_name or "<unnamed>")
        # console.print(table)

        # Forward kinematics for local body positions
        data.qpos[:] = q
        mj.mj_forward(model, data)

        pelvis_pos = data.xpos[pelvis_id]
        pelvis_quat = data.xquat[pelvis_id]        # wxyz
        rot_mat = np.empty(9, dtype=np.float64)
        mj.mju_quat2Mat(rot_mat, pelvis_quat)
        R = rot_mat.reshape(3, 3)

        frame_local = []
        for bid in body_ids:
            world = data.xpos[bid]
            local = R.T @ (world - pelvis_pos)      # body position in pelvis frame
            frame_local.append(local.astype(np.float32))
        local_body_pos_list.append(frame_local)
        if logger:
            logger.log(elapsed_time, ik_time, qpos)
        # visualize
        if robot_motion_viewer is not None:
            robot_motion_viewer.step(
                root_pos=qpos[:3],
                root_rot=qpos[3:7],
                dof_pos=qpos[7:],
                human_motion_data=retargeter.scaled_human_data,
                # Wall-clock sync is handled by the outer loop when --rate_limit is set.
                rate_limit=False,
                # human_pos_offset=np.array([0.0, 0.0, 0.0])
            )

        if args.rate_limit:
            elapsed = time.time() - loop_start_time
            target_dt = 1 / args.max_fr
            if elapsed < target_dt:
                time.sleep(target_dt - elapsed)
        else:
            i += 1

        if args.save_path is not None:
            qpos_list.append(qpos)
    if args.save_path is not None:
        import pickle
        root_pos = np.array([qpos[:3] for qpos in qpos_list])
        # save from wxyz to xyzw
        root_rot = np.array([qpos[3:7][[1,2,3,0]] for qpos in qpos_list])
        dof_pos = np.array([qpos[7:] for qpos in qpos_list])
        local_body_pos = None
        body_names = None

        output_fps = args.max_fr if args.rate_limit else motion_fps
        motion_data = {
            "fps": output_fps,
            "root_pos": np.array(root_pos_list, dtype=np.float32),
            "root_rot": np.array(root_rot_list, dtype=np.float32),
            "dof_pos": np.array(dof_pos_list, dtype=np.float32),
            "local_body_pos": np.array(local_body_pos_list, dtype=np.float32),
            "link_body_list": G1_BODY_NAMES,
        }
        with open(args.save_path, "wb") as f:
            pickle.dump(motion_data, f)
        print(f"Saved to {args.save_path}")

    # Close progress bar
    pbar.close()
    if logger:
        logger.close()

    if robot_motion_viewer is not None:
        robot_motion_viewer.close()
