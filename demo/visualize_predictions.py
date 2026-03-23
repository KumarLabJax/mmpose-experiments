"""
Overlay model keypoint predictions onto OFA frames and save annotated images.

Reads a per-keypoint prediction CSV (from a model output conversion script) and
the corresponding OFA image directory, draws predicted keypoints on each frame,
and writes the annotated images to an output directory for visual inspection.

Input:  Per-keypoint CSV (model predictions), OFA image directory
Output: Annotated PNG images saved to output_dir
"""

import pandas as pd
import matplotlib.pyplot as plt
import cv2
import os

# -----------------------------------------------------------------------
# NOTE: Paths below are set to the internal cluster paths used during the
# experiments described in the paper. Update these to point to your local
# data if adapting this script for another environment.
# -----------------------------------------------------------------------

# Path to the CSV file
csv_file = '/projects/kumar-lab/choij/maze-gt-evaluation/gt-data-frames/ofa/bu_dekr_mmpose_all_data.csv'
# Path to your image folder
image_dir = '/projects/kumar-lab/choij/mmpose/OF_dataset/images/'
# Path to the output directory
output_dir = '/projects/kumar-lab/choij/maze-gt-evaluation/gt-data-frames/ofa/vis/'

# Ensure the output directory exists
os.makedirs(output_dir, exist_ok=True)

# Load the CSV data
data = pd.read_csv(csv_file)

# Get the list of images and sort alphabetically
image_files = sorted(f for f in os.listdir(image_dir) if f.endswith('.png'))

# Get the sorted list of unique frames from the CSV data
frame_ids = sorted(data['frame'].unique())

# Create a mapping from frame_id to image file
frame_to_image = dict(zip(frame_ids, image_files))

# Iterate through each unique frame_id in the CSV
for frame_id in frame_ids:
    # Filter data for the current frame_id
    frame_data = data[data['frame'] == frame_id]
    # Check if there's any data for this frame_id
    if frame_data.empty:
        print(f"No data found for frame_id: {frame_id}")
        continue
    # Get the corresponding image file
    image_file = frame_to_image.get(frame_id)
    if not image_file:
        print(f"Image for frame_id {frame_id} not found. Skipping.")
        continue
    image_path = os.path.join(image_dir, image_file)
    # Check if the image exists
    if not os.path.exists(image_path):
        print(f"Image {image_path} not found. Skipping.")
        continue
    image = cv2.imread(image_path)
    # Convert image to RGB for plotting with Matplotlib
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    plt.figure(figsize=(8, 8))
    plt.imshow(image_rgb)
    # Iterate through each row in the filtered frame_data
    for _, row in frame_data.iterrows():
        x = row['pos_x']
        y = row['pos_y']
        plt.scatter(x, y, c='r', s=40, label=row['keypoint'] if row['keypoint'] == frame_data['keypoint'].iloc[0] else "")
    # Save the plot
    output_path = os.path.join(output_dir, f'{frame_id}.png')
    plt.savefig(output_path)
    plt.close()  # Close the figure to free memory
