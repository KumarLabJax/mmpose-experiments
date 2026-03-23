"""
Convert MMPose prediction JSON (maze dataset) to comparison CSV format.

Reads two MMPose output JSON files — one for mouse keypoints, one for maze
corners — and merges them into a single per-keypoint CSV with columns: frame,
keypoint, pos_x, pos_y, probability, model. This is the conversion step between
raw MMPose inference output and the evaluation scripts in ground-truth/.

Input:  MMPose results JSON for mouse keypoints and maze corners
Output: CSV file with per-keypoint predictions
"""

import json
import pandas as pd
import numpy as np

# -----------------------------------------------------------------------
# NOTE: Paths below are set to the internal cluster paths used during the
# experiments described in the paper. Update these to point to your local
# data if adapting this script for another environment.
# -----------------------------------------------------------------------

# Path to the mouse JSON file
mouse_json_file = '/projects/kumar-lab/choij/maze-gt-evaluation/frames/results/results_mouse_ground_truth.json'

maze_corners_json_file = '/projects/kumar-lab/choij/maze-gt-evaluation/frames/results/results_corners_ground_truth.json'

model_name = 'bu_dekr'

# Opening the prediction file
with open(mouse_json_file) as f:
    data_mouse = json.load(f)

with open(maze_corners_json_file) as g:
    data_corners = json.load(g)

# Initialize lists to store predictions / change format
# Loop that gets all the information from the json files that we need
full_df = []
for instance in data_mouse['instance_info']:
    frame_id = instance['frame_id']
    formatted_frame_id = f'frame{int(frame_id)-1:03d}'
    frames = formatted_frame_id
    tmp_inst = instance['instances']
    nose_kpt = tmp_inst[0]['keypoints'][0]
    butt_kpt = tmp_inst[0]['keypoints'][1]
    nose_x = nose_kpt[0]
    nose_y = nose_kpt[1]
    butt_x = butt_kpt[0]
    butt_y = butt_kpt[1]
    probability_scores_nose = tmp_inst[0]['keypoint_scores'][0]
    probability_scores_butt = tmp_inst[0]['keypoint_scores'][1]
    full_df.append(pd.DataFrame({'frame': [formatted_frame_id], 'keypoint': ['nose'], 'probability': [probability_scores_nose], 'pos_x': [nose_x], 'pos_y': [nose_y], 'model': [model_name]}))
    full_df.append(pd.DataFrame({'frame': [formatted_frame_id], 'keypoint': ['butt'], 'probability': [probability_scores_butt], 'pos_x': [butt_x], 'pos_y': [butt_y], 'model': [model_name]}))


for corner_instance in data_corners['instance_info']:
    frame_id = corner_instance['frame_id']
    formatted_frame_id = f'frame{int(frame_id)-1:03d}'
    frames = formatted_frame_id
    tmp_inst_corner = corner_instance['instances']
    tl_kpt = tmp_inst_corner[0]['keypoints'][0]
    tr_kpt = tmp_inst_corner[0]['keypoints'][1]
    br_kpt = tmp_inst_corner[0]['keypoints'][2]
    bl_kpt = tmp_inst_corner[0]['keypoints'][3]
    tl_x = tl_kpt[0]
    tl_y = tl_kpt[1]
    tr_x = tr_kpt[0]
    tr_y = tr_kpt[1]
    br_x = br_kpt[0]
    br_y = br_kpt[1]
    bl_x = bl_kpt[0]
    bl_y = bl_kpt[1]
    probability_scores_tl = tmp_inst_corner[0]['keypoint_scores'][0]
    probability_scores_tr = tmp_inst_corner[0]['keypoint_scores'][1]
    probability_scores_br = tmp_inst_corner[0]['keypoint_scores'][2]
    probability_scores_bl = tmp_inst_corner[0]['keypoint_scores'][3]
    full_df.append(pd.DataFrame({'frame': [formatted_frame_id], 'keypoint': ['maze_corner_tl'], 'probability': [probability_scores_tl], 'pos_x': [tl_x], 'pos_y': [tl_y], 'model': [model_name]}))
    full_df.append(pd.DataFrame({'frame': [formatted_frame_id], 'keypoint': ['maze_corner_tr'], 'probability': [probability_scores_tr], 'pos_x': [tr_x], 'pos_y': [tr_y], 'model': [model_name]}))
    full_df.append(pd.DataFrame({'frame': [formatted_frame_id], 'keypoint': ['maze_corner_br'], 'probability': [probability_scores_br], 'pos_x': [br_x], 'pos_y': [br_y], 'model': [model_name]}))
    full_df.append(pd.DataFrame({'frame': [formatted_frame_id], 'keypoint': ['maze_corner_bl'], 'probability': [probability_scores_bl], 'pos_x': [bl_x], 'pos_y': [bl_y], 'model': [model_name]}))


full_df_concat = pd.concat(full_df).reset_index(drop=True)
full_df_concat.to_csv('/projects/kumar-lab/choij/maze-gt-evaluation/gt-data-frames/' + str(model_name) + '_mmpose_all_data.csv',index=False)
