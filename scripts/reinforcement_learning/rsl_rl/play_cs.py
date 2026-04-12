# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

# Copyright (c) 2024-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Script to play a checkpoint if an RL agent from RSL-RL."""

"""Launch Isaac Sim Simulator first."""

import argparse
import os
import sys

from isaaclab.app import AppLauncher

# local imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=20000000, help="Length of the recorded video (in steps).")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--agent", type=str, default="rsl_rl_cfg_entry_point", help="Name of the RL agent configuration entry point."
)
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument(
    "--use_pretrained_checkpoint",
    action="store_true",
    help="Use the pre-trained checkpoint from Nucleus.",
)
parser.add_argument("--real-time", action="store_true", default=False, help="Run in real-time, if possible.")
parser.add_argument("--keyboard", action="store_true", default=False, help="Whether to use keyboard.")
parser.add_argument("--map", type=str, default=None, help="Dir of the map.")
# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli, hydra_args = parser.parse_known_args()
# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

# import rl_utils after SimulationApp is instantiated
from rl_utils import camera_follow

import carb
import gymnasium as gym
import isaaclab.sim as sim_utils
import time
import torch

from rsl_rl.runners import OnPolicyRunner

try:
    from rsl_rl.runners import DistillationRunner
except ImportError:
    DistillationRunner = None

from isaaclab.devices import Se2Keyboard
from isaaclab.devices.keyboard.se2_keyboard import Se2KeyboardCfg
from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.dict import print_dict
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper, export_policy_as_jit, export_policy_as_onnx

# optional import for pretrained checkpoints
try:
    from isaaclab.utils.pretrained_checkpoint import get_published_pretrained_checkpoint
except ImportError:
    get_published_pretrained_checkpoint = None
from isaaclab_tasks.utils import get_checkpoint_path

import robot_lab.tasks  # noqa: F401

from robot_lab.tasks.manager_based.locomotion.velocity.config.quadruped.go2_x5.train_route_env_cfg import Go2X5ArmUnlockFlatEnvCfg
from robot_lab.tasks.manager_based.locomotion.velocity.config.quadruped.go2_x5.agents.rsl_rl_ppo_cfg import Go2X5ArmUnlockFlatPPORunnerCfg


def main():
    """Play with RSL-RL agent."""
    env_cfg = Go2X5ArmUnlockFlatEnvCfg()
    agent_cfg = Go2X5ArmUnlockFlatPPORunnerCfg()

    # Camera: inside the 3.7x3.0m office room, looking at the desk area
    env_cfg.viewer.eye = (1.5, 0.5, 1.5)
    env_cfg.viewer.lookat = (1.5, 2.5, 0.5)

    # grab task name for checkpoint path
    task_name = args_cli.task.split(":")[-1]

    # override configurations with non-hydra CLI arguments
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else 64

    # set the environment seed
    # note: certain randomizations occur in the environment initialization so we set the seed here
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    # Load SAGE scene: use flat plane terrain, then add scene geometry directly on stage
    if args_cli.map:
        # If --map is a USD, we'll read the JSON from the original ZIP instead
        # If --map is a ZIP, extract and load directly
        pass  # Scene will be loaded AFTER gym.make() using pxr API
    env_cfg.scene.terrain.terrain_type = "plane"
    env_cfg.scene.terrain.terrain_generator = None
    env_cfg.curriculum.terrain_levels = None
    # Keep sky_light for illumination

    # Robot spawn: inside the 3.7x3.0m office room, facing the desk (y≈2.64)
    env_cfg.events.randomize_reset_base.params = {
        "pose_range": {
            "x": (1.5, 1.5),
            "y": (1.0, 1.0),
            "z": (0.0, 0.0),
            "roll": (0.0, 0.0),
            "pitch": (0.0, 0.0),
            "yaw": (0.0, 0.0),
        },
        "velocity_range": {
            "x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0),
            "roll": (0.0, 0.0), "pitch": (0.0, 0.0), "yaw": (0.0, 0.0),
        },
    }
    env_cfg.events.randomize_rigid_body_material.params["static_friction_range"] = (1.0, 1.0)
    env_cfg.events.randomize_rigid_body_material.params["dynamic_friction_range"] = (1.0, 1.0)
    env_cfg.events.randomize_rigid_body_material.params["restitution_range"] = (0.5, 0.5)
    env_cfg.commands.base_velocity.ranges.lin_vel_x = (-2.0, 2.0)
    env_cfg.commands.base_velocity.ranges.lin_vel_y = (-2.0, 2.0)
    env_cfg.commands.base_velocity.ranges.ang_vel_z = (-1.5, 1.5)
    env_cfg.curriculum.command_levels_lin_vel = None
    env_cfg.curriculum.command_levels_ang_vel = None
    env_cfg.terminations.illegal_contact = None
    env_cfg.terminations.terrain_out_of_bounds = None

    # disable randomization for play
    env_cfg.observations.policy.enable_corruption = False
    # remove random pushing
    env_cfg.events.randomize_apply_external_force_torque = None
    env_cfg.events.push_robot = None
    env_cfg.curriculum.command_levels_lin_vel = None
    env_cfg.curriculum.command_levels_ang_vel = None

    if args_cli.keyboard:
        env_cfg.scene.num_envs = 1
        env_cfg.terminations.time_out = None
        env_cfg.commands.base_velocity.debug_vis = False
        controller = Se2Keyboard(
            cfg=Se2KeyboardCfg(
                v_x_sensitivity=env_cfg.commands.base_velocity.ranges.lin_vel_x[1],
                v_y_sensitivity=env_cfg.commands.base_velocity.ranges.lin_vel_y[1],
                omega_z_sensitivity=env_cfg.commands.base_velocity.ranges.ang_vel_z[1],
            )
        )
        env_cfg.observations.policy.velocity_commands = ObsTerm(
            func=lambda env: torch.tensor(controller.advance(), dtype=torch.float32).unsqueeze(0).to(env.device),
        )

    # Arm + Gripper keyboard control
    # Arm: 6 joints, default at init pose (all zeros = folded)
    # Keys: I/K = joint1 (yaw), J/L = joint2 (pitch), U/O = joint3 (pitch)
    #        Y/P = joint4, T/[ = joint5, R/] = joint6
    # Gripper: G=open, H=close
    ARM_STEP = 0.15  # radians per keypress
    arm_cmd = {"joints": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}  # offset from default pose
    gripper_state = {"pos": 0.0}
    GRIPPER_STEP = 0.005
    GRIPPER_MAX = 0.044

    def _arm_gripper_key_handler(event, *args, **kwargs):
        if event.type == carb.input.KeyboardEventType.KEY_PRESS:
            j = arm_cmd["joints"]
            # Arm joint control
            if event.input == carb.input.KeyboardInput.I:
                j[0] += ARM_STEP
            elif event.input == carb.input.KeyboardInput.K:
                j[0] -= ARM_STEP
            elif event.input == carb.input.KeyboardInput.J:
                j[1] += ARM_STEP
            elif event.input == carb.input.KeyboardInput.L:
                j[1] -= ARM_STEP
            elif event.input == carb.input.KeyboardInput.U:
                j[2] += ARM_STEP
            elif event.input == carb.input.KeyboardInput.O:
                j[2] -= ARM_STEP
            elif event.input == carb.input.KeyboardInput.Y:
                j[3] += ARM_STEP
            elif event.input == carb.input.KeyboardInput.P:
                j[3] -= ARM_STEP
            elif event.input == carb.input.KeyboardInput.T:
                j[4] += ARM_STEP
            elif event.input == carb.input.KeyboardInput.LEFT_BRACKET:
                j[4] -= ARM_STEP
            elif event.input == carb.input.KeyboardInput.R:
                j[5] += ARM_STEP
            elif event.input == carb.input.KeyboardInput.RIGHT_BRACKET:
                j[5] -= ARM_STEP
            # Gripper
            elif event.input == carb.input.KeyboardInput.G:
                gripper_state["pos"] = min(gripper_state["pos"] + GRIPPER_STEP, GRIPPER_MAX)
                print(f"[Gripper] open: {gripper_state['pos']:.3f}")
            elif event.input == carb.input.KeyboardInput.H:
                gripper_state["pos"] = max(gripper_state["pos"] - GRIPPER_STEP, 0.0)
                print(f"[Gripper] close: {gripper_state['pos']:.3f}")
            # Reset arm to default
            elif event.input == carb.input.KeyboardInput.B:
                arm_cmd["joints"] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
                print("[Arm] reset to default")
        return True

    if args_cli.keyboard:
        import omni.appwindow
        input_iface = carb.input.acquire_input_interface()
        app_window = omni.appwindow.get_default_app_window()
        keyboard = app_window.get_keyboard()
        input_iface.subscribe_to_keyboard_events(keyboard, _arm_gripper_key_handler)

    # Override arm command observation with manual keyboard control (fixed, not random)
    # Keep arm_joint_pos command alive but override the observation to use keyboard input
    env_cfg.observations.policy.arm_joint_command = ObsTerm(
        func=lambda env: torch.tensor([arm_cmd["joints"]], dtype=torch.float32).to(env.device),
        clip=(-100.0, 100.0),
        scale=1.0,
    )

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Loading experiment from directory: {log_root_path}")
    if args_cli.use_pretrained_checkpoint:
        if get_published_pretrained_checkpoint is None:
            raise ImportError(
                "The 'isaaclab.utils.pretrained_checkpoint' module is not available. "
                "Please use --checkpoint instead of --use_pretrained_checkpoint."
            )
        resume_path = get_published_pretrained_checkpoint("rsl_rl", task_name)
        if not resume_path:
            print("[INFO] Unfortunately a pre-trained checkpoint is currently unavailable for this task.")
            return
    elif args_cli.checkpoint:
        resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    log_dir = os.path.dirname(resume_path)

    # set the log directory for the environment (works for all environment types)
    env_cfg.log_dir = log_dir

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # Load SAGE scene geometry directly onto stage using pxr API.
    # This does NOT break the physics tensors view because we're only adding
    # visual/render prims, not modifying simulation topology (no sublayer, no reference).
    if args_cli.map:
        import omni.usd
        import json as _json
        import zipfile
        import tempfile
        import numpy as _np
        from pxr import Usd as _Usd, UsdGeom as _UsdGeom, Gf as _Gf, Sdf as _Sdf, Vt as _Vt, UsdShade as _UsdShade, UsdPhysics as _UsdPhysics
        import trimesh as _trimesh

        stage = omni.usd.get_context().get_stage()

        # Resolve scene path (ZIP or directory)
        _scene_path = args_cli.map
        _tmp_dir = None
        if _scene_path.endswith(".zip"):
            _tmp_dir = tempfile.mkdtemp(prefix="sage_play_")
            with zipfile.ZipFile(_scene_path) as zf:
                zf.extractall(_tmp_dir)
            _json_at_root = any(f.endswith(".json") for f in os.listdir(_tmp_dir))
            _scene_path = _tmp_dir if _json_at_root else os.path.join(_tmp_dir, os.listdir(_tmp_dir)[0])
        elif _scene_path.endswith(".usd"):
            # If a pre-converted USD is given, skip direct loading
            # (USD terrain approach doesn't work well; user should pass ZIP/dir)
            print("[WARN] USD map loading not supported in this mode. Pass a SAGE scene ZIP or directory.")
            _scene_path = None

        if _scene_path and os.path.isdir(_scene_path):
            _json_files = [f for f in os.listdir(_scene_path) if f.endswith(".json")]
            if _json_files:
                with open(os.path.join(_scene_path, _json_files[0])) as _jf:
                    _scene_data = _json.load(_jf)
                _objects_dir = os.path.join(_scene_path, "objects")

                for _ri, _room in enumerate(_scene_data.get("rooms", [])):
                    _dims = _room.get("dimensions", {})
                    _rp = f"/World/SageScene/room_{_ri}"
                    _UsdGeom.Xform.Define(stage, f"/World/SageScene")
                    _UsdGeom.Xform.Define(stage, _rp)

                    # Floor
                    _w, _l = _dims.get("width", 5), _dims.get("length", 5)
                    _floor = _UsdGeom.Mesh.Define(stage, f"{_rp}/floor")
                    _floor.GetPointsAttr().Set(_Vt.Vec3fArray([
                        _Gf.Vec3f(0, 0, 0), _Gf.Vec3f(float(_w), 0, 0),
                        _Gf.Vec3f(float(_w), float(_l), 0), _Gf.Vec3f(0, float(_l), 0)
                    ]))
                    _floor.GetFaceVertexCountsAttr().Set([4])
                    _floor.GetFaceVertexIndicesAttr().Set([0, 1, 2, 3])
                    _floor.GetNormalsAttr().Set(_Vt.Vec3fArray([_Gf.Vec3f(0, 0, 1)] * 4))
                    _floor.SetNormalsInterpolation("vertex")
                    _UsdPhysics.CollisionAPI.Apply(stage.GetPrimAtPath(f"{_rp}/floor"))

                    # Walls
                    for _wi, _wall in enumerate(_room.get("walls", [])):
                        _s, _e = _wall["start_point"], _wall["end_point"]
                        _dx, _dy = _e["x"] - _s["x"], _e["y"] - _s["y"]
                        _wlen = (_dx**2 + _dy**2) ** 0.5
                        if _wlen < 0.01:
                            continue
                        _angle = _np.degrees(_np.arctan2(_dy, _dx))
                        _h = _wall["height"]
                        _wp = f"{_rp}/wall_{_wi}"
                        _wc = _UsdGeom.Cube.Define(stage, _wp)
                        _wc.GetSizeAttr().Set(1.0)
                        _xf = _UsdGeom.Xformable(_wc)
                        _xf.ClearXformOpOrder()
                        _xf.AddTranslateOp().Set(_Gf.Vec3d((_s["x"]+_e["x"])/2, (_s["y"]+_e["y"])/2, _h/2))
                        _xf.AddRotateZOp().Set(_angle)
                        _xf.AddScaleOp().Set(_Gf.Vec3d(_wlen, 0.1, _h))
                        _UsdPhysics.CollisionAPI.Apply(stage.GetPrimAtPath(_wp))

                    # Objects (PLY meshes with vertex colors + physics)
                    for _oi, _obj in enumerate(_room.get("objects", [])):
                        _pos = _obj.get("position", {"x":0,"y":0,"z":0})
                        _rot = _obj.get("rotation", {"x":0,"y":0,"z":0})
                        _dim = _obj.get("dimensions", {"width":0.5,"length":0.5,"height":0.5})
                        _sid = _obj.get("source_id", "")
                        _op = f"{_rp}/obj_{_oi}"
                        _ply = os.path.join(_objects_dir, f"{_sid}.ply") if _sid else ""

                        if _ply and os.path.exists(_ply):
                            try:
                                _mesh = _trimesh.load(_ply, process=False)
                                # Decimate if too many faces
                                if len(_mesh.faces) > 3000:
                                    try:
                                        _mesh = _mesh.simplify_quadric_decimation(3000)
                                    except:
                                        pass
                                _xfp = _UsdGeom.Xform.Define(stage, _op)
                                _xf = _UsdGeom.Xformable(_xfp)
                                _xf.ClearXformOpOrder()
                                _xf.AddTranslateOp().Set(_Gf.Vec3d(_pos["x"], _pos["y"], _pos["z"]))
                                _xf.AddRotateXYZOp().Set(_Gf.Vec3d(_rot.get("x",0), _rot.get("y",0), _rot.get("z",0)))
                                _mp = f"{_op}/mesh"
                                _um = _UsdGeom.Mesh.Define(stage, _mp)
                                _verts = _mesh.vertices
                                _um.GetPointsAttr().Set(_Vt.Vec3fArray([_Gf.Vec3f(float(v[0]),float(v[1]),float(v[2])) for v in _verts]))
                                _um.GetFaceVertexCountsAttr().Set([3]*len(_mesh.faces))
                                _um.GetFaceVertexIndicesAttr().Set(_mesh.faces.flatten().tolist())
                                if hasattr(_mesh.visual, 'vertex_colors') and _mesh.visual.vertex_colors is not None:
                                    _cols = _mesh.visual.vertex_colors[:,:3].astype(float) / 255.0
                                    _cp = _UsdGeom.PrimvarsAPI(_um).CreatePrimvar("displayColor", _Sdf.ValueTypeNames.Color3fArray, _UsdGeom.Tokens.vertex)
                                    _cp.Set(_Vt.Vec3fArray([_Gf.Vec3f(float(c[0]),float(c[1]),float(c[2])) for c in _cols]))
                                # Add collision + rigid body for physics interaction
                                _UsdPhysics.CollisionAPI.Apply(stage.GetPrimAtPath(_mp))
                                _UsdPhysics.RigidBodyAPI.Apply(stage.GetPrimAtPath(_op))
                                _mass_api = _UsdPhysics.MassAPI.Apply(stage.GetPrimAtPath(_op))
                                # Estimate mass from dimensions (density ~500 kg/m3)
                                _vol = _dim.get("width",0.1) * _dim.get("length",0.1) * _dim.get("height",0.1)
                                _mass_api.GetMassAttr().Set(max(0.05, min(_vol * 500, 5.0)))
                            except Exception as _e:
                                print(f"  [WARN] Failed to load PLY {_sid}: {_e}")
                        else:
                            # Fallback: simple box with collision
                            _cube = _UsdGeom.Cube.Define(stage, _op)
                            _cube.GetSizeAttr().Set(1.0)
                            _xf = _UsdGeom.Xformable(_cube)
                            _xf.ClearXformOpOrder()
                            _xf.AddTranslateOp().Set(_Gf.Vec3d(_pos["x"], _pos["y"], _pos["z"]+_dim["height"]/2))
                            _xf.AddScaleOp().Set(_Gf.Vec3d(_dim["width"], _dim["length"], _dim["height"]))
                            _UsdPhysics.CollisionAPI.Apply(stage.GetPrimAtPath(_op))
                            _UsdPhysics.RigidBodyAPI.Apply(stage.GetPrimAtPath(_op))
                            _mass_api = _UsdPhysics.MassAPI.Apply(stage.GetPrimAtPath(_op))
                            _vol = _dim.get("width",0.1) * _dim.get("length",0.1) * _dim.get("height",0.1)
                            _mass_api.GetMassAttr().Set(max(0.05, min(_vol * 500, 5.0)))

                print(f"[INFO] SAGE scene loaded directly onto stage from: {args_cli.map}")

                # Cleanup temp dir
                if _tmp_dir:
                    import shutil
                    shutil.rmtree(_tmp_dir, ignore_errors=True)

    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "play"),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # wrap around environment for rsl-rl
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    print(f"[INFO]: Loading model checkpoint from: {resume_path}")
    # load previously trained model
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(resume_path)
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    # extract the neural network module
    # we do this in a try-except to maintain backwards compatibility.
    try:
        # version 2.3 onwards
        policy_nn = runner.alg.policy
    except AttributeError:
        # version 2.2 and below
        policy_nn = runner.alg.actor_critic

    # extract the normalizer
    if hasattr(policy_nn, "actor_obs_normalizer"):
        normalizer = policy_nn.actor_obs_normalizer
    elif hasattr(policy_nn, "student_obs_normalizer"):
        normalizer = policy_nn.student_obs_normalizer
    else:
        normalizer = None

    # export policy to onnx/jit
    export_model_dir = os.path.join(os.path.dirname(resume_path), "exported")
    export_policy_as_jit(policy_nn, normalizer=normalizer, path=export_model_dir, filename="policy.pt")
    export_policy_as_onnx(policy_nn, normalizer=normalizer, path=export_model_dir, filename="policy.onnx")

    dt = env.unwrapped.step_dt

    # Pre-resolve gripper joint indices
    robot = env.unwrapped.scene["robot"]
    gripper_idx_7 = robot.find_joints("arm_joint7")[0]
    gripper_idx_8 = robot.find_joints("arm_joint8")[0]

    # reset environment
    obs = env.get_observations()
    timestep = 0
    # simulate environment
    while simulation_app.is_running():
        start_time = time.time()
        # run everything in inference mode
        with torch.inference_mode():
            # agent stepping
            actions = policy(obs)
            # actions = torch.zeros_like(actions)
            # env stepping
            obs, _, _, _ = env.step(actions)
            if isinstance(obs, tuple):
                obs = obs[0]

            # Apply gripper position target
            grip_target = torch.full((env.unwrapped.num_envs, 1), gripper_state["pos"],
                                     device=env.unwrapped.device)
            robot.set_joint_position_target(grip_target, joint_ids=gripper_idx_7)
            robot.set_joint_position_target(grip_target, joint_ids=gripper_idx_8)
        if args_cli.video:
            timestep += 1
            # Exit the play loop after recording one video
            if timestep == args_cli.video_length:
                break

        if args_cli.keyboard:
            camera_follow(env)

        # time delay for real-time evaluation
        sleep_time = dt - (time.time() - start_time)
        if args_cli.real_time and sleep_time > 0:
            time.sleep(sleep_time)

    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
