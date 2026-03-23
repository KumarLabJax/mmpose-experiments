#!/bin/bash
# SLURM job script for training an MMDet object detector on maze corners.
# Used for the bounding-box stage of top-down corner detection pipelines.
# Submit with: sbatch training-mmdet-corners.sh
#
#SBATCH --job-name=mmdet-train-maze
#
#SBATCH --time=20:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --qos=training
#SBATCH --mem=64G
#SBATCH --mail-user=jaycee.choi@jax.org
#SBATCH --mail-type=END


module load singularity
singularity exec --nv /projects/kumar-lab/choij/mmpose/mmpose.sif python /projects/kumar-lab/choij/mmpose/mmdetection/tools/train.py /projects/kumar-lab/choij/mmpose/config_files/bbox_mc_config_file.py --work-dir /projects/kumar-lab/choij/mmpose/work_dirs/bbox_maze_corners/ 