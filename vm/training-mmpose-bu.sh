#!/bin/bash
# SLURM job script for training the bottom-up DEKR model on the maze dataset.
# Submit with: sbatch training-mmpose-bu.sh
# Update the bu_config_file.py path to point to the desired DEKR config.
#
#SBATCH --job-name=mmpose-bu-train-maze
#
#SBATCH --time=20:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --qos=training
#SBATCH --partition=a100
#SBATCH --mem=64G
#SBATCH --mail-user=jaycee.choi@jax.org
#SBATCH --mail-type=END


module load singularity
singularity exec --nv /projects/kumar-lab/choij/mmpose/mmpose.sif python /mmpose/tools/train.py /projects/kumar-lab/choij/mmpose/bu_config_file.py --work-dir /projects/kumar-lab/choij/mmpose/work_dirs/bu/ --show-dir /projects/kumar-lab/choij/mmpose/work_dirs/bu/
