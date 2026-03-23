"""
Convert COCO ground-truth JSON (TopviewMouse5K or OFA) to comparison CSV format.

Reads a COCO annotation JSON file and extracts ground-truth keypoint positions
into a per-keypoint CSV with columns: frame, keypoint, pos_x, pos_y, probability,
model. This produces the ground-truth reference file used by the evaluation scripts
in ground-truth/.

Input:  COCO annotation JSON (TopviewMouse5K test split or OFA validation)
Output: CSV file with per-keypoint ground-truth positions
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
# json_file = '/projects/kumar-lab/choij/mmpose/TopviewMouse5K/annotations/splits/openfield_test.json'
# model_name = 'topview_gt'
json_file = '/projects/kumar-lab/choij/mmpose/OF_dataset/validation-of.json'
model_name = 'ofa_gt'

# Initialize a list to store the formatted data
full_df = []

# Load the JSON data
with open(json_file) as f:
    data = json.load(f)


keypoint_names = data.get('categories', [{}])[0].get('keypoints', [])

# Create a mapping from image ID to filename
image_id_to_filename = {img['id']: img['file_name'] for img in data['images']}

# Extract keypoints from the data
for annotation in data['annotations']:
    image_id = annotation['image_id']
    image_filename = image_id_to_filename.get(image_id, 'unknown_image')
    image_filename = image_filename.replace('images/', 'results_').replace('.png', '')
    keypoints = annotation['keypoints']
    num_keypoints = annotation['num_keypoints']
    for kpt_idx in range(num_keypoints):
        kpt_x = keypoints[kpt_idx * 3]
        kpt_y = keypoints[kpt_idx * 3 + 1]
        probability_score = keypoints[kpt_idx * 3 + 2]
        keypoint_name = keypoint_names[kpt_idx] if kpt_idx < len(keypoint_names) else f'keypoint_{kpt_idx}'
        full_df.append(pd.DataFrame({
            'frame': [image_filename],
            'keypoint': [keypoint_name],  # Use specific names from JSON if available
            'probability': [probability_score],
            'pos_x': [kpt_x],
            'pos_y': [kpt_y],
            'model': [model_name]
        }))


# Concatenate the dataframes
if full_df:
    full_df_concat = pd.concat(full_df).reset_index(drop=True)
    # Save to CSV
    # output_csv = f'/projects/kumar-lab/choij/maze-gt-evaluation/gt-data-frames/topview/{model_name}_all_data.csv'
    output_csv = f'/projects/kumar-lab/choij/maze-gt-evaluation/gt-data-frames/ofa/{model_name}_all_data.csv'
    full_df_concat.to_csv(output_csv, index=False)
