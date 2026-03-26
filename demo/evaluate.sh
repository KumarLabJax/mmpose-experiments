#!/bin/bash
# Inference script for bottom-up DEKR model on a single video.
# Used during evaluation to generate predictions for comparison with ground truth.
# Usage: sbatch demo/evaluate.sh
# NOTE: All paths below are set to internal cluster paths. Update them for your environment.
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
singularity exec --nv /projects/kumar-lab/choij/mmpose/mmpose.sif python /mmpose/demo/bottomup_demo.py \
    /projects/kumar-lab/choij/mmpose/bu_config_file.py \
    /projects/kumar-lab/choij/mmpose/work_dirs/bu/epoch_140.pth \
    --input /projects/kumar-lab/choij/mmpose/test-inference/compare-dlc-mmpose/segmented/000-Maze0122_1_2023-09-20_01-00-00.avi \
    --output-root /projects/kumar-lab/choij/mmpose/test-inference/compare-dlc-mmpose/segmented/vis_results/ \
    --save-predictions --draw-heatmap --show-kpt-idx 