"""
Convert Open Field Activity (OFA) annotations from HDF5 format to COCO JSON.

Reads the OFA HDF5 annotation file containing 12 mouse keypoints and writes
a COCO-format JSON file (images + annotations + categories) for use with MMPose.
Run once for the training split and once for the validation split by toggling
the `dataset` variable below.

Input:  merged_pose_annos_2019-06-26.h5 (OFA annotation file)
Output: {train,validation}-of.json  (COCO-format annotation file)
"""

import h5py
import numpy as np
import json
import os

# dataset = 'training'
dataset = 'validation'

# -----------------------------------------------------------------------
# NOTE: Paths below are set to the internal cluster paths used during the
# experiments described in the paper. Update these to point to your local
# data if adapting this script for another environment.
# -----------------------------------------------------------------------
annotation_file = '/projects/kumar-lab/choij/mmpose/OF_dataset/merged_pose_annos_2019-06-26.h5'
output_json_file = '/projects/kumar-lab/choij/mmpose/OF_dataset/' + str(dataset) + '-of.json'
output_image_dir = '/projects/kumar-lab/choij/mmpose/OF_dataset/images/'

# Open the HDF5 file
ofa = h5py.File(annotation_file, 'r')

# Initialize the COCO format dictionary
coco_data = {
    "info": {},
    "licenses": [],
    "images": [],
    "annotations": [],
    "categories": []
}

# keypoint_names = [
#     "NOSE", "LEFT_EAR", "RIGHT_EAR", "BASE_NECK", "LEFT_FRONT_PAW", 
#     "RIGHT_FRONT_PAW", "CENTER_SPINE", "LEFT_REAR_PAW", "RIGHT_REAR_PAW", 
#     "BASE_TAIL", "MID_TAIL", "TIP_TAIL"
# ]

# Define categories with skeleton (modify based on your actual skeleton)
skeleton = [
    [1, 2], [2, 3], [3, 4], [4, 5], [5, 6],
    [6, 7], [7, 8], [8, 9], [9, 10], [10, 11]
]  # Example: connecting each subsequent keypoint

category_entry = {
    "id": 1,  # Assuming a single category
    "name": "pose",
    "supercategory": "person",
    # "keypoints": keypoint_names,  # List of keypoint names
    "keypoints": [f"keypoint_{i}" for i in range(12)],  # List of keypoint names
    "skeleton": skeleton  # Skeleton definition
}


coco_data['categories'].append(category_entry)

# Process the training data
annotation_id = 1  # Initialize annotation ID counter
for key in ofa[dataset].keys():
    subfolder = ofa[dataset][key]
    frames = subfolder['frames'][:]
    points = subfolder['points'][:]
    # Check if the number of frames and points match
    if len(frames) != len(points):
        print(f"Number of frames and points don't match for {key}. Skipping.")
        continue
    # Create entries for each image in the COCO data
    for i, frame in enumerate(frames):
        # Create a filename based on the key and frame number
        image_name = f"{key}_{i}.png"
        image_path = os.path.join(output_image_dir, image_name)
        if not os.path.isfile(image_path):
            print(f"Image file {image_path} not found. Skipping.")
            continue
        # Create the COCO image entry
        image_entry = {
            "id": int(len(coco_data['images']) + 1),  # Convert to native Python int
            "file_name": image_name,
            "width": int(frame.shape[1]),  # Convert to native Python int
            "height": int(frame.shape[0])  # Convert to native Python int
        }
        coco_data['images'].append(image_entry)
        # Create annotations for each frame
        keypoints = []
        for point in points[i]:
            keypoints.extend([int(point[0]), int(point[1]), 2])  # Convert to [x, y, visibility]
        # Calculate the bounding box
        x_coordinates = [keypoints[k] for k in range(0, len(keypoints), 3)]  # Extract all x values
        y_coordinates = [keypoints[k + 1] for k in range(0, len(keypoints), 3)]  # Extract all y values
        min_x = int(np.min(x_coordinates))
        min_y = int(np.min(y_coordinates))
        max_x = int(np.max(x_coordinates))
        max_y = int(np.max(y_coordinates))
        bbox = [min_x, min_y, max_x - min_x, max_y - min_y]
        area = int(bbox[2] * bbox[3])
        annotation_entry = {
            "id": int(annotation_id),  # Convert to native Python int
            "image_id": image_entry['id'],
            "category_id": 1,  # Assuming all keypoints belong to a single category for the whole frame
            "keypoints": keypoints,  # Now in the desired format
            "num_keypoints": int(len(points[i])),  # Convert to native Python int
            "bbox": bbox,
            "area": area,
            "iscrowd": 0
        }
        coco_data['annotations'].append(annotation_entry)
        annotation_id += 1  # Increment annotation ID


# Write the output JSON file
with open(output_json_file, 'w') as f:
    json.dump(coco_data, f)


import matplotlib.pyplot as plt
from pycocotools.coco import COCO
import skimage.io as io

# test_file = '/projects/kumar-lab/choij/mmpose/coco-format/annotations/all_labels.json'

# read in coco dataset with pycocotools
coco = COCO(output_json_file)
# coco = COCO(test_file)

categories = coco.loadCats(coco.getCatIds())
category_names = [cat['name'] for cat in categories]
print('Categories:', category_names)

# validation of number of images and annotations
image_ids = coco.getImgIds()
print('Number of images:', len(image_ids))
print('Number of annotations:', len(coco.getAnnIds()))


# save visualizations
visualization_dir = '/projects/kumar-lab/choij/mmpose/OF_dataset/vis'
os.makedirs(visualization_dir, exist_ok=True) 
base_image_dir = "/projects/kumar-lab/choij/mmpose/OF_dataset/images"
# base_image_dir = "/projects/kumar-lab/choij/mmpose/coco-format/images"


# This code block plots all of the keypoints and bounding boxes from the annotations
for image_id in coco.getImgIds():
	print(image_id)
	image_info = coco.loadImgs(image_id)[0]
	annIds = coco.getAnnIds(imgIds=image_info['id'], iscrowd=None)
	anns = coco.loadAnns(annIds)
	# full path to image file
	image_path = os.path.join(base_image_dir, image_info["file_name"])
	image = io.imread(image_path)
	# plot information
	plt.figure(figsize=(8, 8))
	plt.imshow(image); plt.axis('off')
	coco.showAnns(anns, draw_bbox=True)
	# output file path
	output_file_name = os.path.splitext(image_info["file_name"])[0] + '.png' 
	output_path = os.path.join(visualization_dir, output_file_name)
	plt.savefig(output_path, bbox_inches='tight', pad_inches=0)
	plt.close() 


