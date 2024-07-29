#!/bin/bash
#
#SBATCH --job-name=mmpose-train-maze
#
#SBATCH --time=20:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --qos=training
#SBATCH --mem=128G
#SBATCH --mail-user=jaycee.choi@jax.org
#SBATCH --mail-type=END


module load singularity
singularity exec --nv /projects/kumar-lab/choij/mmpose/mmpose.sif python /mmpose/tools/train.py /projects/kumar-lab/choij/mmpose/config_file.py --work-dir /projects/kumar-lab/choij/mmpose/work_dirs/ --show-dir /projects/kumar-lab/choij/mmpose/work_dirs/
