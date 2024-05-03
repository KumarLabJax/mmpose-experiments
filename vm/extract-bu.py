# python /mmpose/demo/bottomup_demo.py \
#     /projects/kumar-lab/choij/mmpose/bu_config_file.py \
#     /projects/kumar-lab/choij/mmpose/work_dirs/bu/epoch_140.pth \
#     --input /projects/kumar-lab/choij/mmpose/test-inference/compare-dlc-mmpose/segmented/004-Maze0122_1_2023-09-20_01-00-00.avi \
#     --output-root /projects/kumar-lab/choij/mmpose/test-inference/compare-dlc-mmpose/segmented/vis_results/ \
#     --save-predictions --draw-heatmap --show-kpt-idx 

import json
import h5py
import numpy as np
import pandas as pd
import scipy
from itertools import chain
import argparse, sys
import re,os

def main(argv):
	parser = argparse.ArgumentParser(description='Creates video with detections')
	parser.add_argument('--video', help='Path to folder with video', required=True)
	parser.add_argument('--corner', help='Path to corner json', required=True)
	parser.add_argument('--mouse', help='Path to mouse json', required=True)
	args = parser.parse_args()
	# Path to the maze corners JSON file
	# mc_json_file = '/projects/kumar-lab/choij/mmpose/test-inference/compare-dlc-mmpose/segmented/vis_results/mc_results_004-Maze0122_1_2023-09-20_01-00-00.json'
	mc_json_file = args.corner
	# Path to the mouse JSON file
	# mouse_json_file = '/projects/kumar-lab/choij/mmpose/test-inference/compare-dlc-mmpose/segmented/vis_results/mouse_results_004-Maze0122_1_2023-09-20_01-00-00.json'
	mouse_json_file = args.mouse

	with open(mouse_json_file) as f:
		data = json.load(f)

	with open(mc_json_file) as l:
		data_mc = json.load(l)

	outfile = re.sub(".avi",'_maze_output.h5',args.video)

	hf = h5py.File(outfile, "w")

	frames = []
	nose_kpt = []
	nose_x = []
	nose_y = []
	probability_scores = []
	scores = []
	length = []
	all_lengths = []

	for instance in data['instance_info']:
		frame_id = instance['frame_id']
		frames.append(frame_id)
		tmp_inst = instance['instances']
		# instance_keypoints_flat = [kp for inst in tmp_inst for kp in inst['keypoints']]
		nose_kpt = tmp_inst[0]['keypoints'][0]
		butt_kpt = tmp_inst[0]['keypoints'][1]
		length_nose = np.array(nose_kpt)
		length_butt = np.array(butt_kpt)
		length = scipy.spatial.distance.cdist([length_nose],[length_butt])
		nose_x.append(nose_kpt[0])
		nose_y.append(nose_kpt[1])
		probability_scores = tmp_inst[0]['keypoint_scores'][0]
		scores.append(probability_scores)
		all_lengths.append(length)

	maze_tl_x = []
	maze_tl_y = []
	maze_tr_x = []
	maze_tr_y = []
	maze_br_x = []
	maze_br_y = []
	maze_bl_x = []
	maze_bl_y = []
	for instance_mc in data_mc['instance_info']:
		tmp_inst = instance_mc['instances']
		# instance_keypoints_flat = [kp for inst in tmp_inst for kp in inst['keypoints']]
		maze_tl_kpt = tmp_inst[0]['keypoints'][0]
		maze_tr_kpt = tmp_inst[0]['keypoints'][1]
		maze_br_kpt = tmp_inst[0]['keypoints'][2]
		maze_bl_kpt = tmp_inst[0]['keypoints'][3]
		maze_tl_x.append(maze_tl_kpt[0])
		maze_tl_y.append(maze_tl_kpt[1])
		maze_tr_x.append(maze_tr_kpt[0])
		maze_tr_y.append(maze_tr_kpt[1])
		maze_br_x.append(maze_br_kpt[0])
		maze_br_y.append(maze_br_kpt[1])
		maze_bl_x.append(maze_bl_kpt[0])
		maze_bl_y.append(maze_bl_kpt[1])

	frames = np.array(frames)
	nose_x = np.array(nose_x)
	nose_y = np.array(nose_y)
	scores = np.array(scores)
	all_lengths = np.array(all_lengths)
	all_lengths = all_lengths.flatten()
	nose_data = np.stack([frames,nose_x,nose_y,scores,all_lengths]).T
	maze_tl_x = np.median(np.array(maze_tl_x))
	maze_tl_y = np.median(np.array(maze_tl_y))
	maze_tr_x = np.median(np.array(maze_tr_x))
	maze_tr_y = np.median(np.array(maze_tr_y))
	maze_br_x = np.median(np.array(maze_br_x))
	maze_br_y = np.median(np.array(maze_br_y))
	maze_bl_x = np.median(np.array(maze_bl_x))
	maze_bl_y = np.median(np.array(maze_bl_y))
	maze_data = np.stack([maze_tl_x,maze_tl_y,maze_tr_x,maze_tr_y,maze_br_x,maze_br_y,maze_bl_x,maze_bl_y])


	# Frame number is 1-based instead of 0-based like in DLC. However, I don't use the frame numbers for any processing so I am ignoring this discrepency
	# Save data to HDF5
	hf.create_dataset("nose_prediction", data=nose_data)
	hf.create_dataset("maze_prediction", data=maze_data)


	# Close the HDF5 file
	hf.close()
