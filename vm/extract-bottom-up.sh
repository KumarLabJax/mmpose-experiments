#!/bin/bash
# SLURM array job script for running the full bottom-up inference pipeline on maze videos.
# Downloads videos from Dropbox, runs maze-corner and mouse inference using the
# bottom-up DEKR model, converts predictions to HDF5, and uploads results back.
# Submit with: ./extract-bottom-up.sh /path/to/video_list.txt
# The script self-submits as a SLURM array job when called from the command line.
#
#SBATCH --job-name=maze-analysis-pipeline
#
#SBATCH --hold
#SBATCH --time=6:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --partition=a100
#SBATCH --qos=inference
#SBATCH --mem=32G
#SBATCH --nice=6400000

# To generate a batch file, try these commands:
# rclone ls "${DROPBOX_PREFIX}" > "/projects/kumar-lab/choij/maze-analysis/all_files_in_dropbox_2023-02-02.txt"
# cat all_files_in_dropbox_2023-02-02.txt | awk -F' ' '{print $2}' | grep ".avi" | grep -E "(Maze0081|Maze0082|Maze0083)" > batch_file.txt

# Dropbox must be configured per-user running this, as the configuration goes into the users home folder
# The DROPBOX_PREFIX is specific to the B6J maze projects folder
DROPBOX_PREFIX=labdropbox:KumarLab\'s\ shared\ workspace/VideoData/MDS_Tests/Maze_FED3_B6J
PROCESSING_FOLDER=/flashscratch/choij/
RCLONE_IMG=/projects/kumar-lab/multimouse-pipeline/rclone.sif
DESTINATION_FOLDER=/projects/kumar-lab/choij/maze-batches/mmpose/batch-1-maze-analysis/
MAZE_CORNER_CONFIG=/projects/kumar-lab/choij/mmpose/bu_mc_config_file.py
MAZE_CORNER_CHECKPOINT=/projects/kumar-lab/choij/mmpose/work_dirs/bu_maze_corners/epoch_140.pth
MOUSE_CONFIG=/projects/kumar-lab/choij/mmpose/bu_config_file.py
MOUSE_CHECKPOINT=/projects/kumar-lab/choij/mmpose/work_dirs/bu/epoch_140.pth
MMPOSE_IMG=/projects/kumar-lab/choij/mmpose/mmpose.sif
BOTTOMUP_INFERENCE_SCRIPT=/projects/kumar-lab/choij/mmpose/bottomup_demo.py

# Script is being run by a job in slurm and has been assigned a job ID
# Basic function that retries a command up to 5 times
function retry {
	local n=1
	local max=5
	while true; do
		"$@" && break || {
			if [[ $n -lt $max ]]; then
				((n++))
				echo "Command failed. Attempt $n/$max:"
			else
				echo "The command has failed after $n attempts." >&2
				return 1
			fi
		}
	done
}



if [[ -n "${SLURM_JOB_ID}" ]]; then
	# Directory where processing takes place 
	WORK_DIR="${PROCESSING_FOLDER}/${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}/"
	FULL_VIDEO_FILE=`head -n $SLURM_ARRAY_TASK_ID $FULL_VIDEO_FILE_LIST | tail -n 1` 
	echo $FULL_VIDEO_FILE
	H5_OUT_FILE="${FULL_VIDEO_FILE%.*}_maze_output.h5"
	VIDEO_SERVER_FOLDER=$(dirname ${FULL_VIDEO_FILE})

	module load singularity
	# Making folders for each job in the array
	mkdir --parents ${WORK_DIR}
	# We log an error state to not block the scontrol command (which allows the next job to)
	CUR_ERR_STATE=0
	# Run some checks about the file to-be-processed
	AVAILABLE_SPACE=`df ${WORK_DIR} | awk '{ print $4 }' | tail -n1`
	# Detect the expected size of the file
	singularity exec -B/flashscratch ${RCLONE_IMG} rclone ls "${DROPBOX_PREFIX}/${FULL_VIDEO_FILE}" > "${WORK_DIR}/video_file.txt"
	if [[ $? != 0 ]]; then
		echo "ERROR: File does not exist on dropbox, exiting." >&2
		CUR_ERR_STATE=1
	else
		# Check for the results, to see if the video file needs to be processed
		singularity exec -B/flashscratch ${RCLONE_IMG} rclone ls "${DROPBOX_PREFIX}/${H5_OUT_FILE}" >/dev/null
		# Checking if pose file exists. Only run pipeline if it doesn't exist
		if [[ $? == 0 ]]; then
			echo "Results file already exists on dropbox. Skipping processing."
			CUR_ERR_STATE=2
		else
			# Check if there is enough room for the video before retrieving
			REQUIRED_SPACE=`awk '{ print $1 }' "${WORK_DIR}/video_file.txt"`
			if [[ ${AVAILABLE_SPACE} -lt ${REQUIRED_SPACE} ]]; then
				echo "ERROR: Not enough space required for processing, exiting." >&2
				CUR_ERR_STATE=3
			else
				# Pull down the video for processing
				singularity exec -B/flashscratch ${RCLONE_IMG} rclone copy "${DROPBOX_PREFIX}/${FULL_VIDEO_FILE}" "${WORK_DIR}/${VIDEO_SERVER_FOLDER}"
				PROCESS_VIDEO_FILE=${FULL_VIDEO_FILE}
				if [[ $? != 0 ]]; then
					echo "ERROR: Failed to retrieve the video file, exiting." >&2
					CUR_ERR_STATE=4
				fi
			fi
		fi
	fi
	# Allow the next job in the array to start
	next_job=$(($SLURM_ARRAY_TASK_ID+1))
	if [[ "${SLURM_ARRAY_TASK_ID}" -lt "${SLURM_ARRAY_TASK_MAX}" ]]; then
		scontrol release ${SLURM_ARRAY_JOB_ID}_${next_job}
	fi
	# This is the step where processing takes place
	if [[ ${CUR_ERR_STATE} == 0 ]]; then
		echo "Beginning processing of video"
		echo "Downsampling video for maze corner inference"
		DOWNSAMPLED_VIDEO="${FULL_VIDEO_FILE%.*}_downsampled.avi"
		VIDEO_FILE_NO_FOLDER=$(basename ${FULL_VIDEO_FILE})
		DOWNSAMPLED_VIDEO_NO_FOLDER=$(basename ${DOWNSAMPLED_VIDEO})
		MAZE_CORNERS_JSON="results_${DOWNSAMPLED_VIDEO_NO_FOLDER%.*}.json"
		MOUSE_JSON="results_${VIDEO_FILE_NO_FOLDER%.*}.json"

		# downsampling video for corners analysis using ffmpeg
		retry singularity exec --nv -B/flashscratch -B/projects ${MMPOSE_IMG} ffmpeg  -hide_banner -loglevel panic -i ${WORK_DIR}/${FULL_VIDEO_FILE} -vf "select=not(mod(n\,40))" -vsync drop -vframes 100 -c:v mpeg4 -q 0 -y ${WORK_DIR}/${DOWNSAMPLED_VIDEO}

		echo "Maze corner inference"
		mkdir --parents ${WORK_DIR}/maze_corners/
		retry singularity exec --nv -B/flashscratch -B/projects ${MMPOSE_IMG} python ${BOTTOMUP_INFERENCE_SCRIPT} ${MAZE_CORNER_CONFIG} ${MAZE_CORNER_CHECKPOINT} --input ${WORK_DIR}/${DOWNSAMPLED_VIDEO} --output-root ${WORK_DIR}/maze_corners/ --save-predictions --show-kpt-idx 

		echo "Mouse inference"
		mkdir --parents ${WORK_DIR}/mouse/
		retry singularity exec --nv -B/flashscratch -B/projects ${MMPOSE_IMG} python ${BOTTOMUP_INFERENCE_SCRIPT} ${MOUSE_CONFIG} ${MOUSE_CHECKPOINT} --input ${WORK_DIR}/${FULL_VIDEO_FILE} --output-root ${WORK_DIR}/mouse/ --save-predictions --show-kpt-idx 
		
		echo "Processing predictions to h5"
		retry singularity exec --nv -B/flashscratch -B/projects ${MMPOSE_IMG} python -u /projects/kumar-lab/choij/maze-batches/mmpose/batch-1-maze-analysis/extract-bu.py --video ${WORK_DIR}/${FULL_VIDEO_FILE} --corner ${WORK_DIR}/maze_corners/${MAZE_CORNERS_JSON} --mouse ${WORK_DIR}/mouse/${MOUSE_JSON}
		CUR_ERR_STATE=$?
	fi

	# Attempt to copy the results back to dropbox
	if [[ ${CUR_ERR_STATE} == 0 ]]; then
		echo "Copying ${H5_OUT_FILE} into dropbox folder ${DROPBOX_PREFIX}..."
		singularity exec -B/flashscratch ${RCLONE_IMG} rclone copy "${WORK_DIR}/${H5_OUT_FILE}" "${DROPBOX_PREFIX}"
		cp ${WORK_DIR}/${H5_OUT_FILE} ${DESTINATION_FOLDER}/.
	fi

	# Cleanup
	if [[ -d ${WORK_DIR} ]]; then
		echo "Files produced during pipeline run: "
		find ${WORK_DIR} -type f
		rm -R ${WORK_DIR}
	fi
else
	# the script is being run from command line. We should do a self-submit as an array job
	if [[ -f "${1}" ]]; then
			# echo "${1} is set and not empty"
			NUM_VIDEOS=`wc -l < ${1}`
			SUBMITTED_JOBID=$(sbatch --parsable --export=FULL_VIDEO_FILE_LIST="${1}" --array=1-"$NUM_VIDEOS"%24 "${0}")
			scontrol release ${SUBMITTED_JOBID}_1
	else
			echo "ERROR: you need to provide a video file to process. Eg: ./infer-pose-pipeline-v5.sh /full/path/movie_list.txt" >&2
			exit 1
	fi
fi

