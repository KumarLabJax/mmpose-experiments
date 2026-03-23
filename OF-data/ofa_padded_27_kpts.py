"""
Reformat OFA COCO annotations from 12 keypoints to the 27-keypoint SuperAnimals layout.

The 12 OFA keypoints are mapped to the corresponding positions in the 27-keypoint
SuperAnimals skeleton. Unmapped keypoints are zero-padded with visibility=0. This
is required to train a unified model on the combined OFA + TopviewMouse5K dataset.

Input:  {training,validation}-of.json  (12-kpt OFA COCO JSON from ofa.py)
Output: 27_kpts/{train,validation}.json  (27-kpt COCO JSON)
"""

from pycocotools.coco import COCO
import json

# -----------------------------------------------------------------------
# NOTE: Paths below are set to the internal cluster paths used during the
# experiments described in the paper. Update these to point to your local
# data if adapting this script for another environment.
# -----------------------------------------------------------------------
''' Read in ofa annotations'''
# File paths for train splits
original_ofa_annotation_path = '/projects/kumar-lab/choij/mmpose/OF_dataset/training-of.json'
ofa_27kpt_annotation_path = '/projects/kumar-lab/choij/mmpose/OF_dataset/27_kpts/train.json'

# File paths for test splits
# original_ofa_annotation_path = '/projects/kumar-lab/choij/mmpose/OF_dataset/validation-of.json'
# superanimals_annotation_path = '/projects/kumar-lab/choij/mmpose/OF_dataset/27_kpts/validation.json'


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
    2: 2,
    3: 7,
    4: 19,
    5: 22,
    6: 8,
    7: 21,
    8: 24,
    9: 13,
    10: 16,
    11: 18 
}

# Updating the keypoints to match the superanimals format (now with 27 keypoints but 0-padded)
num_superanimals_keypoints = 27  # Superanimals dataset has 27 keypoints

for annotation in annotations_data['annotations']:
    original_keypoints = annotation['keypoints']
    padded_keypoints = [0] * (num_superanimals_keypoints * 3)  # Initialize 27 zero-padded keypoints
    # Map original keypoints to the padded structure
    for ofa_index, superanimal_index in KEYPOINT_RENAME_MAPPING.items():
        # Ensure OFA index exists in the input keypoints
        if ofa_index * 3 + 2 < len(original_keypoints):  # Check if visibility is in bounds
            start_idx_ofa = ofa_index * 3
            start_idx_superanimal = superanimal_index * 3
            # Copy [x, y, v] from OFA to the correct Superanimals slot
            padded_keypoints[start_idx_superanimal:start_idx_superanimal + 3] = original_keypoints[start_idx_ofa:start_idx_ofa + 3]
        else:
            print(f"Warning: OFA keypoint {ofa_index} out of bounds for annotation ID {annotation['id']}")
    # Update annotation
    annotation['keypoints'] = padded_keypoints
    annotation['num_keypoints'] = num_superanimals_keypoints



# Update the categories with new keypoints and skeleton structure
for category in annotations_data['categories']:
        category['name'] = 'superanimal'  # Rename to superanimal
        category['id'] = 1  # Set the category ID to 1
        category['supercategory'] = 'animal'  # Set the supercategory to animal
        category['keypoints'] = new_keypoints
        category['skeleton'] = skeleton

''' Save the modified maze annotations in superanimals format to a new file '''
# Save the modified annotations to a new file
with open(ofa_27kpt_annotation_path, 'w') as file:
    json.dump(annotations_data, file)
