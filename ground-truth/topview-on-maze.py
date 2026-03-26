"""
Convert cross-dataset predictions (topview model on maze frames) to comparison CSV format.

Reads an MMPose output JSON from a topview-trained model applied to maze test frames
and converts it to the standard per-keypoint CSV format used by the evaluation scripts.
This supports the cross-dataset generalization analysis in the paper.

Input:  MMPose results JSON (topview model, maze test split)
Output: CSV file with per-keypoint predictions (model = 'maze_bu_dekr')
"""

import pandas as pd
import json

# -----------------------------------------------------------------------
# NOTE: Paths below are set to the internal cluster paths used during the
# experiments described in the paper. Update these to point to your local
# data if adapting this script for another environment.
# -----------------------------------------------------------------------

# Set up paths
json_file = '/projects/kumar-lab/choij/mmpose/TopviewMouse5K/openfield_images_test_split/results/results_ground_truth.json'
model_name = 'maze_bu_dekr'

# Load the JSON data
with open(json_file) as f:
    data = json.load(f)

# Initialize a list to store the formatted data
full_df = []

# Extract keypoints from the data
for annotation in data['instance_info']:
    frame_id = annotation['frame_id']
    for instance in annotation['instances']:
        keypoints = instance['keypoints']
        keypoint_scores = instance['keypoint_scores']
        num_keypoints = len(keypoints)
        
        for kpt_idx in range(num_keypoints):
            kpt_x, kpt_y = keypoints[kpt_idx]
            probability_score = keypoint_scores[kpt_idx]
            full_df.append(pd.DataFrame({
                'frame': [frame_id],
                'keypoint': [f'keypoint_{kpt_idx}'],  # or use specific names if available
                'probability': [probability_score],
                'pos_x': [kpt_x],
                'pos_y': [kpt_y],
                'model': [model_name]
            }))

# Concatenate the dataframes
if full_df:
    full_df_concat = pd.concat(full_df).reset_index(drop=True)
    # Save to CSV
    output_csv = f'/projects/kumar-lab/choij/maze-gt-evaluation/gt-data-frames/maze-topview/{model_name}_all_data.csv'
    full_df_concat.to_csv(output_csv, index=False)
