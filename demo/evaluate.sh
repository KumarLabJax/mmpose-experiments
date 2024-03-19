#!/bin/bash
#
#SBATCH --job-name=mmpose-infer
#
#SBATCH --time=01:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --qos=inference
#SBATCH --mem=64G
#SBATCH --mail-user=jaycee.choi@jax.org
#SBATCH --mail-type=END


module load singularity
singularity exec --nv /projects/kumar-lab/choij/mmpose/mmpose.sif python /mmpose/demo/topdown_demo_with_mmdet.py \
    /projects/kumar-lab/choij/mmpose/bbox_config_file.py \
    /projects/kumar-lab/choij/mmpose/work_dirs/bbox/epoch_273.pth \
    /projects/kumar-lab/choij/mmpose/config_file.py \
    /projects/kumar-lab/choij/mmpose//work_dirs/best_coco_AP_epoch_120.pth \
    --input /projects/kumar-lab/choij/mmpose/test-inference/compare-dlc-mmpose/segmented/006-Maze0133_1_2023-09-27_02-00-00.avi \
    --output-root vis_results --draw-heatmap
