#!/bin/bash
# Experiment 1 -- Stage 1: run inference with each OFA-only-trained architecture on
# the raw videos behind the seg paper's behavior datasets, and convert predictions to
# JABS pose_est_v6.h5.
#
# Scope: 7 architectures (6 top-down combos + DEKR). DLC and SLEAP excluded -- per
# your note, the checkpoints found so far for those are maze-only, not OFA.
# "_topview_ofa" (combined-trained) and "_maze_topview" checkpoints are intentionally
# NOT used here -- Experiment 1 is scoped to OFA-only-trained models.
#
# Usage:
#   sbatch --export=ARCH=dekr        experiment1-ofa-inference.sh video_list.txt
#   sbatch --export=ARCH=hrnet_detdetr    experiment1-ofa-inference.sh video_list.txt
#   (one job per architecture; see ARCH_NAMES below for all 7 valid values)
#
# video_list.txt: one absolute .avi path per line (the JABS-feature-experiments
# behavior_project_folders/<behavior>/*.avi files).
#
#SBATCH --job-name=exp1-ofa-inference
#SBATCH --time=08:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu_a100
#SBATCH --qos=gpu_inference
#SBATCH --mem=16G
#SBATCH --mail-user=jaycee.choi@jax.org
#SBATCH --mail-type=END

set -euo pipefail

# ---- EDIT THESE IF YOUR LAYOUT DIFFERS ----
MMPOSE_IMG=/projects/kumar-lab/choij/mmpose/mmpose.sif
REPO_DIR=/projects/kumar-lab/choij/mmpose   # where bottomup_demo.py / topdown_demo_with_mmdet.py / configs-ofa/ actually live
EXPT_DIR=/projects/kumar-lab/choij/cvpr_2024/combined_methods_papers_expts   # where THIS script + mmpose_to_posev6.py live
CHECKPOINT_DIR=/projects/kumar-lab/choij/mmpose/final_models
CONFIG_DIR=/projects/kumar-lab/choij/mmpose/config_files   # flat directory, NOT a configs-ofa/ subfolder -- confirmed via `ls` on the cluster
OUT_ROOT=/projects/kumar-lab/choij/cvpr_2024/experiment1_predictions   # per-architecture JSON + pose_v6 output
PRODUCTION_POSE_SUFFIX="_pose_est_v6.h5"   # existing production model's pose files -- used as the template every new architecture's file is cloned from
# --------------------------------------------

DET_CONFIG=""
DET_CHECKPOINT=""
POSE_CONFIG=""
POSE_CHECKPOINT=""
BU_CONFIG=""
BU_CHECKPOINT=""

case "${ARCH}" in
  hrnet_defdetr)
    DET_CONFIG=${CONFIG_DIR}/ofa-deformable-detr-config.py
    DET_CHECKPOINT=${CHECKPOINT_DIR}/td_def_detr_ofa_best_coco_bbox_mAP_epoch_1.pth
    POSE_CONFIG=${CONFIG_DIR}/ofa-hrnet-config.py
    POSE_CHECKPOINT=${CHECKPOINT_DIR}/td_hrnet_ofa_best_coco_AP_epoch_65.pth
    ;;
  deeppose_defdetr)
    DET_CONFIG=${CONFIG_DIR}/ofa-deformable-detr-config.py
    DET_CHECKPOINT=${CHECKPOINT_DIR}/td_def_detr_ofa_best_coco_bbox_mAP_epoch_1.pth
    POSE_CONFIG=${CONFIG_DIR}/ofa-deeppose-config.py
    POSE_CHECKPOINT=${CHECKPOINT_DIR}/td_deeppose_ofa_best_coco_AP_epoch_150.pth
    ;;
  hrnet_retinanet)
    DET_CONFIG=${CONFIG_DIR}/ofa-retinanet-config.py
    DET_CHECKPOINT=${CHECKPOINT_DIR}/td_resnet_retinanet_ofa_best_coco_bbox_mAP_epoch_120.pth
    POSE_CONFIG=${CONFIG_DIR}/ofa-hrnet-config.py
    POSE_CHECKPOINT=${CHECKPOINT_DIR}/td_hrnet_ofa_best_coco_AP_epoch_65.pth
    ;;
  deeppose_retinanet)
    DET_CONFIG=${CONFIG_DIR}/ofa-retinanet-config.py
    DET_CHECKPOINT=${CHECKPOINT_DIR}/td_resnet_retinanet_ofa_best_coco_bbox_mAP_epoch_120.pth
    POSE_CONFIG=${CONFIG_DIR}/ofa-deeppose-config.py
    POSE_CHECKPOINT=${CHECKPOINT_DIR}/td_deeppose_ofa_best_coco_AP_epoch_150.pth
    ;;
  hrnet_yolo)
    DET_CONFIG=${CONFIG_DIR}/ofa-yolov3-config.py
    DET_CHECKPOINT=${CHECKPOINT_DIR}/td_yolo_ofa_best_coco_bbox_mAP_epoch_49.pth
    POSE_CONFIG=${CONFIG_DIR}/ofa-hrnet-config.py
    POSE_CHECKPOINT=${CHECKPOINT_DIR}/td_hrnet_ofa_best_coco_AP_epoch_65.pth
    ;;
  deeppose_yolo)
    DET_CONFIG=${CONFIG_DIR}/ofa-yolov3-config.py
    DET_CHECKPOINT=${CHECKPOINT_DIR}/td_yolo_ofa_best_coco_bbox_mAP_epoch_49.pth
    POSE_CONFIG=${CONFIG_DIR}/ofa-deeppose-config.py
    POSE_CHECKPOINT=${CHECKPOINT_DIR}/td_deeppose_ofa_best_coco_AP_epoch_150.pth
    ;;
  dekr)
    BU_CONFIG=${CONFIG_DIR}/ofa-dekr-config.py
    BU_CHECKPOINT=${CHECKPOINT_DIR}/bu_dekr_ofa_best_coco_AP_epoch_100.pth
    ;;
  *)
    echo "Unknown ARCH='${ARCH}'. Valid values: hrnet_defdetr deeppose_defdetr hrnet_retinanet deeppose_retinanet hrnet_yolo deeppose_yolo dekr" >&2
    exit 1
    ;;
esac

VIDEO_LIST="$1"
JSON_OUT="${OUT_ROOT}/${ARCH}/json"
POSE_OUT="${OUT_ROOT}/${ARCH}/pose"
mkdir -p "${JSON_OUT}" "${POSE_OUT}"

module load singularity

while IFS= read -r video_path; do
    video_base=$(basename "${video_path}" .avi)
    video_dir=$(dirname "${video_path}")
    out_pose="${POSE_OUT}/${video_base}${PRODUCTION_POSE_SUFFIX}"

    # Resuming after a timeout/resubmit should not redo already-converted videos --
    # each video takes ~10-15min for the topdown combos, so re-running the whole
    # list from scratch after every timeout wastes hours. Delete out_pose manually
    # if you actually want to force a video to be reprocessed (e.g. after a fix to
    # mmpose_to_posev6.py).
    if [[ -f "${out_pose}" ]]; then
        echo "=== ${ARCH}: ${video_base} -- SKIPPING, ${out_pose} already exists ==="
        continue
    fi

    echo "=== ${ARCH}: ${video_base} ==="

    if [[ -n "${BU_CONFIG}" ]]; then
        singularity exec --nv -B/projects "${MMPOSE_IMG}" python "${EXPT_DIR}/bottomup_demo.py" \
            "${BU_CONFIG}" "${BU_CHECKPOINT}" \
            --input "${video_path}" \
            --output-root "${JSON_OUT}" \
            --save-predictions --show-kpt-idx
    else
        singularity exec --nv -B/projects "${MMPOSE_IMG}" python "${EXPT_DIR}/topdown_demo_with_mmdet.py" \
            "${DET_CONFIG}" "${DET_CHECKPOINT}" \
            "${POSE_CONFIG}" "${POSE_CHECKPOINT}" \
            --input "${video_path}" \
            --output-root "${JSON_OUT}" \
            --save-predictions --show-kpt-idx
    fi

    prediction_json="${JSON_OUT}/results_${video_base}.json"
    template_pose="${video_dir}/${video_base}${PRODUCTION_POSE_SUFFIX}"

    if [[ ! -f "${template_pose}" ]]; then
        echo "ERROR: no production pose file found at ${template_pose} -- the converter " >&2
        echo "needs it as a template (copies it, then overwrites points/confidence/id_mask). " >&2
        echo "Skipping ${video_base}." >&2
        continue
    fi

    singularity exec -B/projects "${MMPOSE_IMG}" python "${EXPT_DIR}/mmpose_to_posev6.py" \
        --prediction-json "${prediction_json}" \
        --template-pose "${template_pose}" \
        --out-file "${out_pose}"

done < "${VIDEO_LIST}"

echo "Done. Pose files for ${ARCH} are in ${POSE_OUT}"
