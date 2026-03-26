"""
Convert MMPose inference results (TopviewMouse5K) to comparison CSV format.

Iterates over all MMPose output JSON files in a results directory and flattens
them into a single per-keypoint CSV with columns: frame, keypoint, pos_x, pos_y,
probability, model. This CSV is the input format expected by the evaluation
scripts in ground-truth/.

Input:  Directory of MMPose results JSON files (one per video/experiment)
Output: Single CSV file with per-keypoint predictions across all inputs
"""

import json
import pandas as pd
import os

# -----------------------------------------------------------------------
# NOTE: Paths below are set to the internal cluster paths used during the
# experiments described in the paper. Update these to point to your local
# data if adapting this script for another environment.
# -----------------------------------------------------------------------

# Set up paths
json_dir = '/projects/kumar-lab/choij/mmpose/TopviewMouse5K/openfield_images_test_split/results/'
model_name = 'td_defdetr_deeppose'



# Initialize a list to store all dataframes
all_dataframes = []

for json_file in os.listdir(json_dir):
    if json_file.endswith('.json'):
        json_path = os.path.join(json_dir, json_file)
        # Load the JSON data
        with open(json_path) as f:
            data = json.load(f)
        # Extract image ID from the filename
        image_id = os.path.splitext(json_file)[0]
        # Initialize a list to store the formatted data for this file
        full_df = []
        # Extract keypoints from the data
        for instance in data['instance_info']:
            tmp_inst = instance  # since each JSON file contains only one instance
            for kpt_idx, kpt_name in data['meta_info']['keypoint_id2name'].items():
                kpt_x = tmp_inst['keypoints'][int(kpt_idx)][0]
                kpt_y = tmp_inst['keypoints'][int(kpt_idx)][1]
                probability_score = tmp_inst['keypoint_scores'][int(kpt_idx)]
                full_df.append(pd.DataFrame({
                    'frame': [image_id],
                    'keypoint': [f'keypoint_{kpt_idx}'],
                    'probability': [probability_score],
                    'pos_x': [kpt_x],
                    'pos_y': [kpt_y],
                    'model': [model_name]
                }))
        # Concatenate the dataframes for this file
        if full_df:
            full_df_concat = pd.concat(full_df).reset_index(drop=True)
            all_dataframes.append(full_df_concat)



# Combine all dataframes into one
final_df = pd.concat(all_dataframes).reset_index(drop=True)

# Save to CSV
final_df.to_csv(f'/projects/kumar-lab/choij/maze-gt-evaluation/gt-data-frames/topview/{model_name}_all_data.csv', index=False)

