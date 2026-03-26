"""
Combine maze COCO annotations with SuperAnimals TopviewMouse5K annotations.

The maze annotations (2 keypoints: nose, tail base) are first reformatted to the
27-keypoint SuperAnimals skeleton (unmapped keypoints zero-padded), then merged
with the TopviewMouse5K COCO JSON. The resulting combined dataset is used to train
models with SuperAnimals-style data augmentation. Run for train and val splits
separately by toggling the commented/uncommented path blocks below.

Input:  Maze COCO JSON, SuperAnimals TopviewMouse5K COCO JSON
Output: combined_{train,val}_split.json
"""

from pycocotools.coco import COCO
import json

# -----------------------------------------------------------------------
# NOTE: Paths below are set to the internal cluster paths used during the
# experiments described in the paper. Update these to point to your local
# data if adapting this script for another environment.
# -----------------------------------------------------------------------
''' Read in maze annotations'''
# File paths for train splits
# original_maze_annotation_path = '/projects/kumar-lab/choij/mmpose/coco-format/annotations/train_split.json'
# modified_maze_annotation_path = '/projects/kumar-lab/choij/mmpose/combined-maze-superanimals-dataset/maze_superanimals_format_train_split.json'
# superanimals_annotation_path = '/projects/kumar-lab/choij/mmpose/TopviewMouse5K/annotations/splits/train.json'
# combined_annotation_path = '/projects/kumar-lab/choij/mmpose/combined-maze-superanimals-dataset/combined_train_split.json'

# File paths for test splits
original_maze_annotation_path = '/projects/kumar-lab/choij/mmpose/coco-format/annotations/val_split.json'
modified_maze_annotation_path = '/projects/kumar-lab/choij/mmpose/combined-maze-superanimals-dataset/maze_superanimals_format_val_split.json'
superanimals_annotation_path = '/projects/kumar-lab/choij/mmpose/TopviewMouse5K/annotations/splits/openfield_test.json' # IMPORTANT NOTE. only the openfield_test.json is used for the superanimals dataset val even though the other test set and the other train set do exist.
combined_annotation_path = '/projects/kumar-lab/choij/mmpose/combined-maze-superanimals-dataset/combined_val_split.json'


# Load in original maze annotations in 2 keypoints COCO format
with open(original_maze_annotation_path, 'r') as file:
    annotations_data = json.load(file)

# There is an extra annotation that needs to be removed
annotation_id_to_remove = 4222
annotations_data['annotations'] = [
    annotation for annotation in annotations_data['annotations']
    if annotation['id'] != annotation_id_to_remove
]


'''Convert maze annotations to superanimals format (nan-padded for the extra keypoints)'''
# Define the new keypoints and skeleton for the superanimal format
new_keypoints = [
    "nose", "left_ear", "right_ear", "left_ear_tip", "right_ear_tip",
    "left_eye", "right_eye", "neck", "mid_back", "mouse_center",
    "mid_backend", "mid_backend2", "mid_backend3", "tail_base", "tail1",
    "tail2", "tail3", "tail4", "tail5", "left_shoulder", "left_midside",
    "left_hip", "right_shoulder", "right_midside", "right_hip", "tail_end",
    "head_midpoint"
]
skeleton = [
    [0, 1], [0, 2], [1, 2], [1, 13], [2, 13]
]
# Updating the keypoints to match the superanimals format (now with 27 keypoints but 0-padded)
num_superanimals_keypoints = 27  # Superanimals dataset has 27 keypoints
keypoint_pad = [0, 0, 0]  # Placeholder for unannotated keypoints. The first two 0s are for x, y, and the last 0 is for visibility. the 0 flag means that it is NOT annotated and will be ignored during training for those keypoints
for annotation in annotations_data['annotations']:
    original_keypoints = annotation['keypoints']
    # Initializing a padded keypoints array for the 27 keypoints
    padded_keypoints = [0] * (num_superanimals_keypoints * 3)
    # Mapping the two existing keypoints (indices 0=nose and 13=butt (tail base) for superanimals)
    padded_keypoints[0:3] = original_keypoints[0:3]  # nose
    padded_keypoints[13*3:13*3+3] = original_keypoints[3:6]  # butt
    # Update annotation with padded keypoints
    annotation['keypoints'] = padded_keypoints
    annotation['num_keypoints'] = 27  # Even though only 2 were annotated

# Update the categories with new keypoints and skeleton structure
for category in annotations_data['categories']:
        category['name'] = 'superanimal'  # Rename to superanimal
        category['id'] = 1  # Set the category ID to 1
        category['supercategory'] = 'animal'  # Set the supercategory to animal
        category['keypoints'] = new_keypoints
        category['skeleton'] = skeleton

''' Save the modified maze annotations in superanimals format to a new file '''
# Save the modified annotations to a new file
with open(modified_maze_annotation_path, 'w') as file:
    json.dump(annotations_data, file)


'''Open converted maze annotations in superanimals format'''
with open(modified_maze_annotation_path, 'r') as file:
    maze_annotations_data = json.load(file)


'''Open superanimals annotations'''
with open(superanimals_annotation_path, 'r') as file:
    superanimals_annotations_data = json.load(file)


# Remove 'images/' from superanimals image paths
for image in superanimals_annotations_data['images']:
    image['file_name'] = image['file_name'].replace('images/', '')


'''Combine maze and superanimals annotations'''
# Initialize the combined data structure with maze data as a base
combined_data = {
    "images": maze_annotations_data['images'],
    "annotations": maze_annotations_data['annotations'],
    "categories": maze_annotations_data['categories']
}

# Create offset for unique IDs in annotations to avoid duplicates
# Find the max ID in maze annotations for images and annotations
max_image_id = max(img['id'] for img in maze_annotations_data['images'])
max_annotation_id = max(ann['id'] for ann in maze_annotations_data['annotations'])
# Adjust image and annotation IDs for superanimals data to ensure uniqueness
for image in superanimals_annotations_data['images']:
    image['id'] += max_image_id + 1
    combined_data['images'].append(image)


for annotation in superanimals_annotations_data['annotations']:
    annotation['id'] += max_annotation_id + 1
    annotation['image_id'] += max_image_id + 1
    combined_data['annotations'].append(annotation)


# Save the combined annotations
with open(combined_annotation_path, 'w') as file:
    json.dump(combined_data, file)
