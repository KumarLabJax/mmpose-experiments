"""
Export maze ground-truth keypoints from a SLEAP .slp file to comparison CSV format.

Reads the manually annotated SLEAP ground-truth label file for the maze dataset
and writes a per-keypoint CSV with columns: frame, keypoint, pos_x, pos_y,
probability, model. This CSV serves as the ground-truth reference against which
all model predictions are compared.

Input:  maze-gt.slp  (SLEAP ground-truth label file)
Output: CSV file with per-keypoint ground-truth positions
"""

import sleap
import pandas as pd
import numpy as np


# -----------------------------------------------------------------------
# NOTE: Paths below are set to the internal cluster paths used during the
# experiments described in the paper. Update these to point to your local
# data if adapting this script for another environment.
# -----------------------------------------------------------------------
labels = sleap.load_file("/projects/kumar-lab/choij/maze-gt-evaluation/maze-gt.slp")


images = []
annotations = []
# image_id and annotation_id used to match up the image and annotation associated with the same frame
image_id = 1 # start on id 1
annotation_id = 1 # start on annotation 1


frames = []
nose_x = []
nose_y = []
scores = []
keypoint = []
model = []
all_df = []

for labeled_frame in labels:
	video_backend = labeled_frame.video.backend # Path to the image (according to sleap)
	frame_idx = labeled_frame.frame_idx # frame index
	formatted_frame_id = f'frame{int(frame_idx):03d}'
	for instance in labeled_frame.instances:
		if not instance.points:  # Check if points is empty
			print("Points are empty for instance. Skip")
			continue  # Skip to the next iteration if points are empty
		nose = instance.points[0] # access the nose
		nose_keypoints = [nose.x, nose.y, 2]
		butt = instance.points[1]
		butt_keypoints = [butt.x, butt.y, 2]
		tl = instance.points[2]
		tl_keypoints = [tl.x, tl.y, 2]
		tr = instance.points[3]
		tr_keypoints = [tr.x, tr.y, 2]
		br = instance.points[4]
		br_keypoints = [br.x, br.y, 2]
		bl = instance.points[5]
		bl_keypoints = [bl.x, bl.y, 2]
		frames = formatted_frame_id
		nose_x = nose_keypoints[0]
		nose_y = nose_keypoints[1]
		butt_x = butt_keypoints[0]
		butt_y = butt_keypoints[1]
		tl_x = tl_keypoints[0]
		tl_y = tl_keypoints[1]
		tr_x = tr_keypoints[0]
		tr_y = tr_keypoints[1]
		br_x = br_keypoints[0]
		br_y = br_keypoints[1]
		bl_x = bl_keypoints[0]
		bl_y = bl_keypoints[1]
		frame_idx += 1
		all_df.append(pd.DataFrame({'frame': [frames], 'keypoint': ['nose'], 'probability': [1], 'pos_x': [nose_x], 'pos_y': [nose_y], 'model': ['gt']}))
		all_df.append(pd.DataFrame({'frame': [frames], 'keypoint': ['butt'], 'probability': [1], 'pos_x': [butt_x], 'pos_y': [butt_y], 'model': ['gt']}))
		all_df.append(pd.DataFrame({'frame': [frames], 'keypoint': ['maze_corner_tl'], 'probability': [1], 'pos_x': [tl_x], 'pos_y': [tl_y], 'model': ['gt']}))
		all_df.append(pd.DataFrame({'frame': [frames], 'keypoint': ['maze_corner_tr'], 'probability': [1], 'pos_x': [tr_x], 'pos_y': [tr_y], 'model': ['gt']}))
		all_df.append(pd.DataFrame({'frame': [frames], 'keypoint': ['maze_corner_br'], 'probability': [1], 'pos_x': [br_x], 'pos_y': [br_y], 'model': ['gt']}))
		all_df.append(pd.DataFrame({'frame': [frames], 'keypoint': ['maze_corner_bl'], 'probability': [1], 'pos_x': [bl_x], 'pos_y': [bl_y], 'model': ['gt']}))
		

all_df_concat = pd.concat(all_df).reset_index(drop=True)
all_df_concat.to_csv('gt_all_data.csv', index=False)

