"""
Convert SLEAP inference CSV output to comparison CSV format.

Reads the CSV export from SLEAP inference (which uses a different column layout
than the ground-truth format) and reformats it into the standard per-keypoint CSV
used by the evaluation scripts in ground-truth/. Reindexes frames to a full
contiguous range to handle any gaps in SLEAP output.

Input:  SLEAP inference CSV (leap-input-scaling.csv)
Output: CSV file with per-keypoint predictions (model = 'sleap')
"""

import numpy as np
import pandas as pd

# -----------------------------------------------------------------------
# NOTE: Paths below are set to the internal cluster paths used during the
# experiments described in the paper. Update these to point to your local
# data if adapting this script for another environment.
# -----------------------------------------------------------------------
input_csv_path = '/projects/kumar-lab/choij/maze-gt-evaluation/frames/results/leap-input-scaling.csv'
output_csv_path = '/projects/kumar-lab/choij/maze-gt-evaluation/gt-data-frames/'

model_name = 'sleap'
# Load the CSV into a DataFrame
df = pd.read_csv(input_csv_path)
new_df = df.set_index('frame_idx')
full_index = pd.RangeIndex(start=0, stop=163, step=1)  # Includes 0 to 162
new_df = new_df.reindex(full_index)
new_df = new_df.reset_index()
new_df.rename(columns={'index': 'frame_idx'}, inplace=True)  
new_df = new_df.where(pd.notnull(new_df), np.nan)

new_df['frame_idx'] = new_df['frame_idx'].apply(lambda x: f"frame{x:03d}")

# Extract only the necessary keypoints (nose and butt)
per_kpt_data = []

for _, row in new_df.iterrows():
    frame_idx = row['frame_idx']
    # Add nose keypoint data
    per_kpt_data.append({
        'frame': frame_idx,
        'keypoint': 'nose',
        'probability': row['nose.score'],
        'pos_x': row['nose.x'],
        'pos_y': row['nose.y'],
        'model': model_name
    })
    # Add butt keypoint data
    per_kpt_data.append({
        'frame': frame_idx,
        'keypoint': 'butt',
        'probability': row['butt.score'],
        'pos_x': row['butt.x'],
        'pos_y': row['butt.y'],
        'model': model_name
    })

# Convert the keypoints data to a DataFrame
per_kpt_data_df = pd.DataFrame(per_kpt_data)

# Save the final DataFrame to a CSV file
per_kpt_data_df.to_csv(output_csv_path + model_name + str('_all_data.csv'), index=False, na_rep='NaN')

