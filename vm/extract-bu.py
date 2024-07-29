"""
Script used to parse inference outfiles from maze corners and mouse bottomup keypoint detection networks in mmpose. Requires the .json files with predictions to already be generated. This script produces the .h5 outfile that is necessary for downstream processing/analysis of maze data.
"""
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
	mc_json_file = args.corner
	# Path to the mouse JSON file
	mouse_json_file = args.mouse

	# Opening the two prediction files
	with open(mouse_json_file) as f:
		data = json.load(f)

	with open(mc_json_file) as l:
		data_mc = json.load(l)

	# Naming the h5 outfile to have the same name as the video being processed, with a diff extension
	outfile = re.sub(".avi",'_maze_output.h5',args.video)

	hf = h5py.File(outfile, "w")

	# Initialize lists to store predictions / change format
	frames = []
	nose_kpt = []
	nose_x = []
	nose_y = []
	probability_scores = []
	scores = []
	length = []
	all_lengths = []
	# Loop that gets all the information from the json files that we need
	for instance in data['instance_info']:
		frame_id = instance['frame_id']
		frames.append(frame_id)
		tmp_inst = instance['instances']
		nose_kpt = tmp_inst[0]['keypoints'][0]
		butt_kpt = tmp_inst[0]['keypoints'][1]
		# Get lengths for the length processing step (mouse must be short enough, or else it will be removed and interpolated)
		length_nose = np.array(nose_kpt)
		length_butt = np.array(butt_kpt)
		length = scipy.spatial.distance.cdist([length_nose],[length_butt])
		nose_x.append(nose_kpt[0])
		nose_y.append(nose_kpt[1])
		probability_scores = tmp_inst[0]['keypoint_scores'][0]
		scores.append(probability_scores)
		all_lengths.append(length)

	# It's possible that the maze corner labels are in the wrong order, but they do fit the correct output format required for the postprocessing steps.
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

	# Fill in frames with less than 0.5 confidence with NaNs at x,y positions
	# IMPORTANT: the 1:3 means it'll make columns 1&2 nans. This used to be 1:2 and was incorrect in previous scripts.
	nose_data[nose_data[:,3] < 0.5, 1:3] = np.NaN
	# Fill in frames where mouse is longer than 160 frames (nose --> butt distance) with NaNs at x,y positions
	nose_data[nose_data[:,4] > 160, 1:3] = np.NaN
	nose_data_df = pd.DataFrame(nose_data) # needs to be in df to run the interpolate command. seems like both df and numpy arrays can be put into the h5 file without issue
	# actual interpolate command for missing data that we removed
	nose_data_df = nose_data_df.interpolate(method="linear", limit=None)
	# Take medians for maze corners. No need to predict a bunch of points for a static object.
	maze_tl_x = np.median(np.array(maze_tl_x))
	maze_tl_y = np.median(np.array(maze_tl_y))
	maze_tr_x = np.median(np.array(maze_tr_x))
	maze_tr_y = np.median(np.array(maze_tr_y))
	maze_br_x = np.median(np.array(maze_br_x))
	maze_br_y = np.median(np.array(maze_br_y))
	maze_bl_x = np.median(np.array(maze_bl_x))
	maze_bl_y = np.median(np.array(maze_bl_y))
	maze_data = np.stack([maze_tl_x,maze_tl_y,maze_tr_x,maze_tr_y,maze_br_x,maze_br_y,maze_bl_x,maze_bl_y]	)

	# Frame number is 1-based instead of 0-based like in DLC. However, I don't use the frame numbers for any processing so I am ignoring this discrepency
	# Save data to HDF5
	hf.create_dataset("nose_prediction", data=nose_data_df)
	hf.create_dataset("maze_prediction", data=maze_data)


	# Close the HDF5 file
	hf.close()


if __name__ == '__main__':
	main(sys.argv[1:])
