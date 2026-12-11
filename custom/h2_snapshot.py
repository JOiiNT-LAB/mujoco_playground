"""Static picture of the H2 in a keyframe pose (default: knees_bent, the default pose of the joystick task).

No physics is stepped: the model is set to the keyframe and rendered offscreen, so the pose is exact.
Same scene and lighting as training/h2_play; camera as in h2_video.py (tracking camera around the pelvis).

  MUJOCO_GL=egl python h2_snapshot.py --out results/figures/h2_default_pose.png
  options: --camera DIST AZIMUTH ELEVATION (default 3.2 135 -12), --size W H (default 900 1200),
           --keyframe home|knees_bent, --lookat_dz (vertical offset of the camera target from the pelvis [m])
  Interactive alternative (rotate the camera yourself, then take a screenshot with the OS):
           python h2_snapshot.py --interactive
"""
import argparse
import os

import imageio
import mujoco
import mujoco.viewer

XML = os.path.join(os.path.dirname(__file__), "..", "mujoco_playground", "_src", "locomotion", "h2", "xmls",
                   "scene_mjx_feetonly_flat_terrain.xml")


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--out", default="results/figures/h2_default_pose.png")
  p.add_argument("--keyframe", default="knees_bent")
  p.add_argument("--camera", type=float, nargs=3, default=[3.2, 135.0, -12.0], metavar=("DIST", "AZIMUTH", "ELEVATION"))
  p.add_argument("--lookat_dz", type=float, default=-0.1)
  p.add_argument("--size", type=int, nargs=2, default=[900, 1200], metavar=("WIDTH", "HEIGHT"))
  p.add_argument("--interactive", action="store_true", help="open the MuJoCo viewer on the static pose instead")
  args = p.parse_args()

  m = mujoco.MjModel.from_xml_path(XML)
  m.vis.global_.offwidth = max(m.vis.global_.offwidth, args.size[0])
  m.vis.global_.offheight = max(m.vis.global_.offheight, args.size[1])
  d = mujoco.MjData(m)
  mujoco.mj_resetDataKeyframe(m, d, m.key(args.keyframe).id)
  mujoco.mj_forward(m, d)

  if args.interactive:  # static: the viewer only redraws, it never steps the physics
    with mujoco.viewer.launch_passive(m, d) as v:
      while v.is_running():
        v.sync()
    return

  cam = mujoco.MjvCamera()
  cam.type = mujoco.mjtCamera.mjCAMERA_FREE
  cam.lookat[:] = d.body("pelvis").xpos + [0.0, 0.0, args.lookat_dz]
  cam.distance, cam.azimuth, cam.elevation = args.camera
  r = mujoco.Renderer(m, args.size[1], args.size[0])
  r.update_scene(d, camera=cam)
  os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
  imageio.imwrite(args.out, r.render())
  print(f"written: {os.path.abspath(args.out)}")


if __name__ == "__main__":
  main()
