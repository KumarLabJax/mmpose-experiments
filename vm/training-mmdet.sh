#!/bin/bash
# SLURM job script for training an MMDet object detector (YOLOv3) on the topview dataset.
# Used to train the detector component of top-down pose pipelines.
# Submit with: sbatch training-mmdet.sh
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
singularity exec --nv /projects/kumar-lab/choij/mmpose/mmpose.sif python /projects/kumar-lab/choij/mmpose/mmdetection/tools/train.py /projects/kumar-lab/choij/mmpose/config_files/topview-yolov3-config.py --work-dir /projects/kumar-lab/choij/mmpose/work_dirs/topview-yolo/ 