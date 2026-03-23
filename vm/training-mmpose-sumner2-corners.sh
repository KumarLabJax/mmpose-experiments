#!/bin/bash
# SLURM job script for training the maze-corners MMPose model on the Sumner2 cluster.
# Submit with: sbatch training-mmpose-sumner2-corners.sh
# Update mc_config_file.py to point to the desired corners config.
#
#SBATCH --job-name=mmdet-train-maze
#
#SBATCH --time=20:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --partition=gpus
#SBATCH --qos=gpu_training
#SBATCH --mem=64G
#SBATCH --mail-user=jaycee.choi@jax.org
#SBATCH --mail-type=END


module load singularity
singularity exec --nv /projects/kumar-lab/choij/mmpose/mmpose.sif python /mmpose/tools/train.py /projects/kumar-lab/choij/mmpose/mc_config_file.py --work-dir /projects/kumar-lab/choij/mmpose/work_dirs/maze_corners/ --show-dir /projects/kumar-lab/choij/mmpose/work_dirs/maze_corners/
 