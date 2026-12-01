"""Render a pose_est_v6.h5 file's keypoints overlaid on its source video, for visual
QA of Experiment 1's converted pose files (does upstream pose accuracy change
downstream behavior classification) -- a much stronger sanity check than min/max pixel
ranges, since it directly shows whether a keypoint lands on the body part it claims to.

Draws each of the 12 JABS keypoints as a colored dot (consistent color per keypoint
across frames, with a legend printed to stdout) plus the skeleton lines JABS itself
uses (jabs.pose_estimation.PoseEstimation.CONNECTED_SEGMENTS):
  - left front paw -- center spine -- right front paw
  - left rear paw -- base tail -- right rear paw
  - nose -- base neck -- center spine -- base tail -- mid tail -- tip tail

Usage:
    python render_keypoints_video.py \
        --video /path/to/video.avi \
        --pose-file /path/to/video_pose_est_v6.h5 \
        --out-file /path/to/preview.mp4 \
        --max-frames 900   # ~30s at 30fps, for a quick preview instead of the whole video
"""

import argparse
from pathlib import Path

import cv2
import h5py
import numpy as np

# Matches jabs.pose_estimation.PoseEstimation.KeypointIndex order exactly.
KEYPOINT_NAMES = [
    "NOSE", "LEFT_EAR", "RIGHT_EAR", "BASE_NECK", "LEFT_FRONT_PAW",
    "RIGHT_FRONT_PAW", "CENTER_SPINE", "LEFT_REAR_PAW", "RIGHT_REAR_PAW",
    "BASE_TAIL", "MID_TAIL", "TIP_TAIL",
]

# Matches jabs.pose_estimation.PoseEstimation.CONNECTED_SEGMENTS exactly (by index).
CONNECTED_SEGMENTS = [
    [4, 6, 5],       # LEFT_FRONT_PAW -- CENTER_SPINE -- RIGHT_FRONT_PAW
    [7, 9, 8],       # LEFT_REAR_PAW -- BASE_TAIL -- RIGHT_REAR_PAW
    [0, 3, 6, 9, 10, 11],  # NOSE -- BASE_NECK -- CENTER_SPINE -- BASE_TAIL -- MID_TAIL -- TIP_TAIL
]

# One fixed, distinct BGR color per keypoint (OpenCV uses BGR, not RGB).
KEYPOINT_COLORS_BGR = [
    (0, 0, 255), (0, 128, 255), (0, 200, 200), (0, 255, 0), (255, 128, 0),
    (255, 0, 0), (255, 0, 255), (128, 0, 255), (180, 105, 255),
    (0, 255, 255), (203, 192, 255), (128, 128, 128),
]

SKELETON_COLOR_BGR = (60, 220, 60)
DEFAULT_MIN_CONFIDENCE = 0.3


def render(video_path: Path, pose_path: Path, out_path: Path,
          min_confidence: float, max_frames: int | None,
          start_frame: int, point_radius: int, line_thickness: int):
    with h5py.File(pose_path, "r") as pf:
        points_yx = pf["poseest/points"][:]          # (frames, 1, 12, 2), stored (y, x)
        confidence = pf["poseest/confidence"][:]      # (frames, 1, 12)
        id_mask = pf["poseest/id_mask"][:]            # (frames, 1)

    num_pose_frames = points_yx.shape[0]

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    num_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if num_video_frames != num_pose_frames:
        print(
            f"WARNING: video has {num_video_frames} frames but pose file has "
            f"{num_pose_frames} -- these may not be the same recording. Rendering "
            f"min(both) frames.",
            file=__import__("sys").stderr,
        )

    end_frame = min(num_video_frames, num_pose_frames)
    if max_frames is not None:
        end_frame = min(end_frame, start_frame + max_frames)

    if start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))

    print("Keypoint color legend:")
    for name, color in zip(KEYPOINT_NAMES, KEYPOINT_COLORS_BGR):
        print(f"  {name}: BGR{color}")

    frame_idx = start_frame
    while frame_idx < end_frame:
        success, frame = cap.read()
        if not success:
            break

        if id_mask[frame_idx, 0]:
            kpts_xy = np.flip(points_yx[frame_idx, 0], axis=-1)  # (12, 2) -> (x, y)
            conf = confidence[frame_idx, 0]
            valid = conf > min_confidence

            for seg in CONNECTED_SEGMENTS:
                for a, b in zip(seg[:-1], seg[1:]):
                    if valid[a] and valid[b]:
                        pt_a = tuple(int(c) for c in kpts_xy[a])
                        pt_b = tuple(int(c) for c in kpts_xy[b])
                        cv2.line(frame, pt_a, pt_b, SKELETON_COLOR_BGR, line_thickness)

            for j in range(len(KEYPOINT_NAMES)):
                if valid[j]:
                    pt = tuple(int(c) for c in kpts_xy[j])
                    cv2.circle(frame, pt, point_radius, KEYPOINT_COLORS_BGR[j], -1)

        cv2.putText(frame, f"frame {frame_idx}", (10, 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

        writer.write(frame)
        frame_idx += 1

    cap.release()
    writer.release()
    print(f"Wrote {out_path} ({frame_idx - start_frame} frames)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--pose-file", required=True, type=Path)
    parser.add_argument("--out-file", required=True, type=Path)
    parser.add_argument("--min-confidence", type=float, default=DEFAULT_MIN_CONFIDENCE,
                       help="keypoints below this confidence are not drawn (default 0.3)")
    parser.add_argument("--max-frames", type=int, default=None,
                       help="render only this many frames starting at --start-frame (default: whole video)")
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--point-radius", type=int, default=4)
    parser.add_argument("--line-thickness", type=int, default=2)
    args = parser.parse_args()

    render(args.video, args.pose_file, args.out_file, args.min_confidence,
          args.max_frames, args.start_frame, args.point_radius, args.line_thickness)


if __name__ == "__main__":
    main()
