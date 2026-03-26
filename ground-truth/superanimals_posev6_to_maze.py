"""
Convert SuperAnimals PoseV6 HDF5 predictions (maze dataset) to comparison CSV format.

Reads the HDF5 output from SuperAnimals PoseV6 inference on the maze ground-truth
frames and converts it to the standard per-keypoint CSV format used by the evaluation
scripts. SuperAnimals uses a 12-keypoint layout; only the keypoints present in the
maze ground truth are compared downstream.

Input:  ground_truth_pose_est_v6.h5  (SuperAnimals HDF5 output)
Output: CSV file with per-keypoint predictions (model = 'superanimals')
"""

import h5py
import pandas as pd

# -----------------------------------------------------------------------
# NOTE: Paths below are set to the internal cluster paths used during the
# experiments described in the paper. Update these to point to your local
# data if adapting this script for another environment.
# -----------------------------------------------------------------------

# Path to your HDF5 file
h5_file_path = "/projects/kumar-lab/choij/maze-gt-evaluation/frames/posev6/ground_truth_pose_est_v6.h5"

# Model name (hardcoded for now)
model_name = "superanimals"

# Initialize a list to store data
data_list = []

# Open the HDF5 file
with h5py.File(h5_file_path, "r") as h5_file:
    # Load the datasets
    points = h5_file["poseest/points"][:]  # Shape: (163, 1, 12, 2)
    confidence = h5_file["poseest/confidence"][:]  # Shape: (163, 1, 12)
    # Iterate over frames
    for frame_idx in range(points.shape[0]):
        formatted_frame_id = f"frame{frame_idx + 1:03d}"  # Format the frame ID
        # Extract keypoints and scores for the current frame
        frame_points = points[frame_idx, 0]  # Shape: (12, 2)
        frame_confidence = confidence[frame_idx, 0]  # Shape: (12,)
        # Process each keypoint
        for kpt_idx, (kpt, score) in enumerate(zip(frame_points, frame_confidence)):
            kpt_x, kpt_y = kpt  # Extract x, y coordinates
            kpt_name = f"keypoint_{kpt_idx}"  # Name keypoints sequentially
            # Append the data
            data_list.append({
                "frame": formatted_frame_id,
                "keypoint": kpt_name,
                "probability": score,
                "pos_x": kpt_y, # swapped x and y since JABS renders them differently
                "pos_y": kpt_x,
                "model": model_name
            })

# Convert to DataFrame
final_df = pd.DataFrame(data_list)

# Filter for keypoints 0 and 9, rename them to "nose" and "butt"
filtered_df = final_df[final_df['keypoint'].isin(['keypoint_0', 'keypoint_9'])].copy()
filtered_df['keypoint'] = filtered_df['keypoint'].replace({
    'keypoint_0': 'nose',
    'keypoint_9': 'butt'
})

# Save to CSV
output_csv_path = "/projects/kumar-lab/choij/maze-gt-evaluation/gt-data-frames/topview/" + str(model_name) + "_all_data.csv"
filtered_df.to_csv(output_csv_path, index=False)
