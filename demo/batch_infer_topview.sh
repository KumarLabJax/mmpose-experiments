#!/bin/bash
# Batch top-down inference script for the TopviewMouse5K dataset.
# Reads a list of image paths from stdin and runs YOLOv3 + HRNet inference on each.
# Usage: sbatch demo/batch_infer_topview.sh <image_list.txt>
# NOTE: All paths below are set to internal cluster paths. Update them for your environment.
#
#SBATCH --job-name=mmpose-batch-topview
#
#SBATCH --time=00:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --partition=gpus
#SBATCH --qos=gpu_training
#SBATCH --mem=8G


module load singularity
while IFS= read -r image_path; do
    singularity exec --nv /projects/kumar-lab/choij/mmpose/mmpose.sif python /projects/kumar-lab/choij/mmpose/topdown_demo_with_mmdet.py \
        /projects/kumar-lab/choij/mmpose/config_files/topview-yolov3-config.py \
        /projects/kumar-lab/choij/mmpose/final_models/test-yolo-best_coco_bbox_mAP_epoch_266.pth \
        /projects/kumar-lab/choij/mmpose/config_files/topview-hrnet-config.py \
        /projects/kumar-lab/choij/mmpose/final_models/topview_td_hrnet_best_coco_AP_epoch_120.pth \
        --input "$image_path" \
        --output-root /projects/kumar-lab/choij/mmpose/TopviewMouse5K/openfield_images_test_split/results/ \
        --save-predictions --show-kpt-idx --kpt-thr 0.1
done < "$1"
