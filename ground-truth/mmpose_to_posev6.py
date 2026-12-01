"""Convert a topdown_demo_with_mmdet.py / bottomup_demo.py prediction JSON into a
JABS pose_est_v6.h5 file, for Experiment 1 (does upstream pose-model accuracy change
downstream behavior classification).

STRATEGY (rewritten after inspecting a real production pose file): rather than
constructing a pose file from scratch and upgrading its format version (which needs
mouse_tracking_runtime's adjust_pose_version, a submodule that's still uninitialized,
and whose exact behavior on a from-scratch file we haven't confirmed), this script
COPIES an existing production pose_est_v6.h5 for the same video and overwrites only
poseest/points, poseest/confidence, and poseest/id_mask with the new architecture's
predictions. Everything else -- cm_per_pixel, static_objects/corners,
dynamic_objects/fecal_boli, segmentation contours, identity/tracking fields -- is
arena calibration or production-model metadata that doesn't depend on which pose
architecture produced the keypoints, and is preserved byte-for-byte from the template.

This also sidesteps the version-tag question entirely: the output file stays a valid,
already-correctly-tagged pose file throughout, since we never touch its format version.

Confirmed from inspecting a real file (LL1-B6+2021-06-01_SPD+AgedB6-0312_1500_pose_est_v6.h5):
  poseest/points:     shape (num_frames, 1, 12, 2), dtype uint16  (note the size-1
                       "instance" axis -- single mouse, but stored in the multi-animal
                       schema -- and integer pixel coordinates, not floats)
  poseest/confidence: shape (num_frames, 1, 12), dtype float32
  poseest/id_mask:    shape (num_frames, 1), dtype bool
  points on disk are (y, x) order (same as the older v2 schema)

Usage:
    python mmpose_to_posev6.py \
        --prediction-json results_myvideo.json \
        --template-pose /path/to/production/myvideo_pose_est_v6.h5 \
        --out-file /path/to/output/myvideo_pose_est_v6.h5

    # To see the raw keypoint names/order a model's output JSON uses (you likely don't
    # need this -- see note below):
    python mmpose_to_posev6.py --prediction-json results_myvideo.json --dump-names

NOTE on keypoint names: rather than running --dump-names on a throwaway inference,
read them directly from the COCO-format annotation file used to train these models
(no inference needed, and it's the authoritative source MMPose itself builds
meta_info['keypoint_info'] from):
    python -c "import json; d=json.load(open('/projects/kumar-lab/choij/mmpose/OF_dataset/27_kpts/train.json')); print(d['categories'][0]['keypoints'])"
Paste me that list and I'll fill in JABS_KEYPOINT_ORDER's aliases exactly instead of guessing.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import h5py
import numpy as np

# JABS canonical 12-keypoint order (jabs.pose_estimation.PoseEstimation.KeypointIndex),
# mapped to the confirmed real 27-keypoint schema from
# /projects/kumar-lab/choij/mmpose/OF_dataset/27_kpts/train.json's categories[0]['keypoints']:
#   ['nose', 'left_ear', 'right_ear', 'left_ear_tip', 'right_ear_tip', 'left_eye',
#    'right_eye', 'neck', 'mid_back', 'mouse_center', 'mid_backend', 'mid_backend2',
#    'mid_backend3', 'tail_base', 'tail1', 'tail2', 'tail3', 'tail4', 'tail5',
#    'left_shoulder', 'left_midside', 'left_hip', 'right_shoulder', 'right_midside',
#    'right_hip', 'tail_end', 'head_midpoint']
#
# NOTE: this schema has BOTH 'tail5' and 'tail_end' as distinct keypoints. An earlier
# version of this script guessed TIP_TAIL should map to 'tail_end' (reasoning: tail1..
# tail5 look like sequential points, tail_end sounds like the literal tip) -- that
# guess was WRONG. The original pose paper's own published keypoint-mapping table
# (seg paper's 2_methods.tex, TopViewMouse-5K -> OFA/Maze) explicitly states
# tail5 -> tip_tail for OFA: the real OFA ground-truth annotations for this body part
# were recorded under the 'tail5' schema slot, not 'tail_end'. 'tail_end' was never
# annotated for OFA data (like the other ~15 of 27 schema slots with no OFA labels),
# so OFA-trained models never learn to predict it confidently -- confirmed visually:
# rendering keypoints with render_keypoints_video.py showed TIP_TAIL never appearing
# (always below the confidence threshold) when mapped to 'tail_end'.
JABS_KEYPOINT_ORDER = [
    ("NOSE", ["nose"]),
    ("LEFT_EAR", ["left_ear"]),
    ("RIGHT_EAR", ["right_ear"]),
    ("BASE_NECK", ["neck"]),
    ("LEFT_FRONT_PAW", ["left_shoulder"]),
    ("RIGHT_FRONT_PAW", ["right_shoulder"]),
    ("CENTER_SPINE", ["mid_back"]),
    ("LEFT_REAR_PAW", ["left_hip"]),
    ("RIGHT_REAR_PAW", ["right_hip"]),
    ("BASE_TAIL", ["tail_base"]),
    ("MID_TAIL", ["tail3"]),
    ("TIP_TAIL", ["tail5"]),
]


def load_keypoint_name_to_index(meta_info: dict) -> dict:
    """Build {keypoint_name: source_index} from whichever convention this MMPose
    version's meta_info actually uses. Confirmed real-world shapes seen so far:
      - keypoint_name2id: {"nose": "0", "left_ear": "1", ...}            (direct)
      - keypoint_id2name: {"0": "nose", "1": "left_ear", ...}            (direct, inverse)
      - keypoint_info:    {"0": {"name": "nose", ...}, "1": {...}, ...}  (nested, older/other versions)
    """
    name2id = meta_info.get("keypoint_name2id")
    if name2id is not None:
        return {name: int(idx_str) for name, idx_str in name2id.items()}

    id2name = meta_info.get("keypoint_id2name")
    if id2name is not None:
        return {name: int(idx_str) for idx_str, name in id2name.items()}

    kpt_info = meta_info.get("keypoint_info")
    if kpt_info is not None:
        return {info["name"]: int(idx_str) for idx_str, info in kpt_info.items()}

    raise ValueError(
        "meta_info has none of keypoint_name2id / keypoint_id2name / keypoint_info -- "
        f"inspect the JSON manually (keys found: {sorted(meta_info.keys())}) and "
        "adjust this function; the key may differ across MMPose versions."
    )


def resolve_source_indices(name_to_index: dict) -> list:
    resolved = []
    missing = []
    for jabs_name, aliases in JABS_KEYPOINT_ORDER:
        found = None
        for alias in aliases:
            if alias in name_to_index:
                found = name_to_index[alias]
                break
        if found is None:
            missing.append((jabs_name, aliases))
        resolved.append(found)
    if missing:
        available = sorted(name_to_index.keys())
        msg = "\n".join(f"  {jn}: tried {al}" for jn, al in missing)
        raise ValueError(
            f"Could not resolve these JABS keypoints to a source keypoint name:\n{msg}\n"
            f"Available source keypoint names were: {available}\n"
            f"Update JABS_KEYPOINT_ORDER (ideally from the ann_file's categories list, "
            f"see module docstring) and re-run."
        )
    return resolved


def convert(prediction_json: Path, template_pose: Path, out_file: Path):
    with open(prediction_json) as f:
        data = json.load(f)

    meta_info = data["meta_info"]
    name_to_index = load_keypoint_name_to_index(meta_info)
    source_indices = resolve_source_indices(name_to_index)

    instance_info = data["instance_info"]
    num_frames_pred = len(instance_info)
    num_keypoints = len(JABS_KEYPOINT_ORDER)

    out_file.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(template_pose, out_file)

    with h5py.File(out_file, "r+") as h5_file:
        points_ds = h5_file["poseest/points"]
        confidence_ds = h5_file["poseest/confidence"]
        id_mask_ds = h5_file["poseest/id_mask"]

        num_frames_template, num_instances, num_kpts_template, _ = points_ds.shape
        if num_frames_pred != num_frames_template:
            raise ValueError(
                f"Frame count mismatch: prediction JSON has {num_frames_pred} frames, "
                f"template pose file {template_pose} has {num_frames_template}. "
                f"These must come from the same video -- check you passed the right "
                f"--template-pose for this video, and that inference ran on the full video."
            )
        if num_kpts_template != num_keypoints:
            raise ValueError(
                f"Template pose file has {num_kpts_template} keypoints, expected "
                f"{num_keypoints} -- this script assumes the standard JABS 12-keypoint "
                f"layout; double check the template file."
            )
        if num_instances != 1:
            raise ValueError(
                f"Template pose file has {num_instances} instance slots, expected 1 "
                f"(single-mouse OFA). This script doesn't handle multi-animal templates."
            )

        points_dtype = points_ds.dtype
        confidence_dtype = confidence_ds.dtype

        new_points = np.zeros((num_frames_pred, 1, num_keypoints, 2), dtype=np.float64)
        new_confidence = np.zeros((num_frames_pred, 1, num_keypoints), dtype=np.float64)
        # id_mask is a numpy MASKED-ARRAY mask (see pose_est_v4.py's
        # np.ma.array(instance_embed_id, mask=id_mask)): True means EXCLUDED/invalid,
        # False means INCLUDED/valid -- the opposite of the more intuitive "True =
        # present" reading. Default to True (masked/invalid) and only clear it to
        # False for frames where we actually found a detection. Getting this backwards
        # (as an earlier version of this script did) makes every detected frame look
        # masked-out, so np.max(np.ma.array(...)) over an all-masked array yields no
        # valid identities at all -- confirmed via pose_est.identities coming back [].
        new_id_mask = np.ones((num_frames_pred, 1), dtype=bool)

        frames_with_no_instance = 0
        for i, frame_entry in enumerate(instance_info):
            instances = frame_entry.get("instances", [])
            if not instances:
                frames_with_no_instance += 1
                continue  # leave zeros, id_mask stays True (masked/invalid) for this frame

            best = max(instances, key=lambda inst: float(np.mean(inst["keypoint_scores"])))
            kpts = np.asarray(best["keypoints"])          # (num_source_keypoints, 2), (x, y)
            scores = np.asarray(best["keypoint_scores"])  # (num_source_keypoints,)

            for j, src_idx in enumerate(source_indices):
                new_points[i, 0, j, 0] = kpts[src_idx, 0]
                new_points[i, 0, j, 1] = kpts[src_idx, 1]
                new_confidence[i, 0, j] = scores[src_idx]
            new_id_mask[i, 0] = False

        if frames_with_no_instance:
            print(
                f"WARNING: {frames_with_no_instance}/{num_frames_pred} frames had no "
                f"detected instance in {prediction_json.name} -- id_mask left True "
                f"(masked/invalid), points/confidence left at zero for those frames.",
                file=sys.stderr,
            )

        # Disk order is (y, x), matching the template.
        new_points_yx = np.flip(new_points, axis=-1)

        # Clip before casting to an unsigned int dtype: a keypoint predicted just off
        # the edge of the frame can come out slightly negative (e.g. -1.2), and
        # casting a negative float straight to uint16 silently wraps around to a huge
        # positive number (-1 -> 65535) instead of erroring -- caught via a real
        # min/max sanity check on a test file, not anticipated in advance.
        clipped_below_zero = int(np.sum(new_points_yx < 0))
        if clipped_below_zero:
            print(
                f"WARNING: {clipped_below_zero} coordinate values in {prediction_json.name} "
                f"were negative (keypoint predicted off-frame) and clipped to 0.",
                file=sys.stderr,
            )
        new_points_yx = np.clip(new_points_yx, 0, np.iinfo(points_dtype).max)

        points_ds[...] = np.round(new_points_yx).astype(points_dtype)
        confidence_ds[...] = new_confidence.astype(confidence_dtype)
        id_mask_ds[...] = new_id_mask

        points_ds.attrs["config"] = "experiment1_mmpose_conversion"
        points_ds.attrs["model"] = str(prediction_json.stem)

    print(f"Wrote {out_file} ({num_frames_pred} frames, {num_keypoints} keypoints, "
          f"{frames_with_no_instance} frames with no detection)")


def dump_names(prediction_json: Path):
    with open(prediction_json) as f:
        data = json.load(f)
    name_to_index = load_keypoint_name_to_index(data["meta_info"])
    print(f"{len(name_to_index)} keypoints found in {prediction_json}:")
    for name, idx in sorted(name_to_index.items(), key=lambda kv: kv[1]):
        print(f"  {idx}: {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prediction-json", required=True, type=Path)
    parser.add_argument("--out-file", type=Path, help="output pose_est_v6.h5 path")
    parser.add_argument(
        "--template-pose",
        type=Path,
        help="existing production pose_est_v6.h5 for the SAME video -- required unless --dump-names. "
        "Its points/confidence/id_mask get overwritten; everything else (cm_per_pixel, "
        "static_objects/corners, etc.) is preserved as-is.",
    )
    parser.add_argument(
        "--dump-names",
        action="store_true",
        help="print the raw keypoint names in the JSON and exit (no conversion) -- "
        "prefer reading the ann_file's categories list instead, see module docstring",
    )
    args = parser.parse_args()

    if args.dump_names:
        dump_names(args.prediction_json)
        return

    if args.out_file is None or args.template_pose is None:
        parser.error("--out-file and --template-pose are required unless --dump-names is given")

    convert(args.prediction_json, args.template_pose, args.out_file)


if __name__ == "__main__":
    main()
