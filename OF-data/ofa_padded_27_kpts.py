# Use this script to convert OFA training data to COCO format with 27 keypoints (0-padded for the extra keypoints)
# Container: /projects/kumar-lab/choij/mmpose/mmpose.sif

from pycocotools.coco import COCO
import json

''' Read in ofa annotations'''
# File paths for train splits
# original_ofa_annotation_path = '/projects/kumar-lab/choij/mmpose/OF_dataset/training-of.json'
# superanimals_annotation_path = '/projects/kumar-lab/choij/mmpose/OF_dataset/27_kpts/train.json'

# File paths for test splits
original_ofa_annotation_path = '/projects/kumar-lab/choij/mmpose/OF_dataset/validation-of.json'
superanimals_annotation_path = '/projects/kumar-lab/choij/mmpose/OF_dataset/27_kpts/validation.json'


# Load in original maze annotations in 2 keypoints COCO format
with open(original_ofa_annotation_path, 'r') as file:
    annotations_data = json.load(file)


'''Convert ofa annotations to superanimals format (nan-padded for the extra keypoints)'''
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

# Define the keypoint renaming mapping
KEYPOINT_RENAME_MAPPING = {
    0: 0,  # nose
    1: 1,  # left_ear
    2: 2,  # right_ear
    7: 3,  # left_ear_tip
    19: 4,  # right_ear_tip
    22: 5,  # left_eye
    8: 6,  # right_eye
    21: 7,  # neck
    24: 8,  # mid_back
    13: 9,  # mouse_center
    16: 10,  # mid_backend
    18: 11  # mid_backend2
}

# Updating the keypoints to match the superanimals format (now with 27 keypoints but 0-padded)
num_superanimals_keypoints = 27  # Superanimals dataset has 27 keypoints
keypoint_pad = [0, 0, 0]  # Placeholder for unannotated keypoints. The first two 0s are for x, y, and the last 0 is for visibility. the 0 flag means that it is NOT annotated and will be ignored during training for those keypoints
# Convert each annotation
for annotation in annotations_data['annotations']:
    original_keypoints = annotation['keypoints']
    # Initialize a padded keypoints array for the 27 keypoints
    padded_keypoints = [0] * (num_superanimals_keypoints * 3)
    # Map the 12 existing keypoints using KEYPOINT_RENAME_MAPPING
    for ofa_index, superanimal_index in KEYPOINT_RENAME_MAPPING.items():
        start_idx_ofa = ofa_index * 3
        start_idx_superanimal = superanimal_index * 3
        padded_keypoints[start_idx_superanimal:start_idx_superanimal + 3] = \
            original_keypoints[start_idx_ofa:start_idx_ofa + 3]
    # Update the annotation with padded keypoints and the total number of keypoints
    annotation['keypoints'] = padded_keypoints
    annotation['num_keypoints'] = num_superanimals_keypoints # 27 even though only 12 were annotated


# Update the categories with new keypoints and skeleton structure
for category in annotations_data['categories']:
        category['name'] = 'superanimal'  # Rename to superanimal
        category['id'] = 1  # Set the category ID to 1
        category['supercategory'] = 'animal'  # Set the supercategory to animal
        category['keypoints'] = new_keypoints
        category['skeleton'] = skeleton

''' Save the modified maze annotations in superanimals format to a new file '''
# Save the modified annotations to a new file
with open(superanimals_annotation_path, 'w') as file:
    json.dump(annotations_data, file)
