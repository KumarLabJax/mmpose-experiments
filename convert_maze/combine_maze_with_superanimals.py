# Use this script to combine the maze annotations with the superanimals annotations
# Container: /projects/kumar-lab/choij/mmpose/mmpose.sif

from pycocotools.coco import COCO
import json

# TODO: Read in maze annotations
# File paths
original_annotation_path = '/projects/kumar-lab/choij/mmpose/coco-format/annotations/train_split.json'
modified_annotation_path = '/projects/kumar-lab/choij/mmpose/combined-maze-superanimals-dataset/combined_maze_superanimals_train_split.json'

# Load the original maze annotations
with open(original_annotation_path, 'r') as file:
    annotations_data = json.load(file)

# Step 1: Remove the unwanted annotation with ID 4222
annotation_id_to_remove = 4222
annotations_data['annotations'] = [
    annotation for annotation in annotations_data['annotations']
    if annotation['id'] != annotation_id_to_remove
]

# Step 2: Update keypoints to match superanimals format (27 keypoints)
num_superanimals_keypoints = 27  # Superanimals dataset has 27 keypoints
keypoint_pad = [0, 0, 0]  # Placeholder for unannotated keypoints

for annotation in annotations_data['annotations']:
    original_keypoints = annotation['keypoints']
    # Initialize a padded keypoints array for 27 keypoints
    padded_keypoints = [0] * (num_superanimals_keypoints * 3)
    # Map the existing keypoints (assuming indices 0=nose and 13=butt for superanimals)
    padded_keypoints[0:3] = original_keypoints[0:3]  # Nose
    padded_keypoints[13*3:13*3+3] = original_keypoints[3:6]  # Butt
    # Update annotation with padded keypoints
    annotation['keypoints'] = padded_keypoints
    annotation['num_keypoints'] = 27  # Even though only 2 were annotated


# Save the modified annotations to a new file
with open(modified_annotation_path, 'w') as file:
    json.dump(annotations_data, file)

# Verification step (optional): Load with COCO to verify the structure
maze_annotations_superanimals = COCO(modified_annotation_path)
print("Verification complete. Converted dataset saved to:", modified_annotation_path)

# loading in the new maze set with COCO to adjust into the superanimals format
maze_annotations = COCO(modified_annotation_path)


cats = maze_annotations.loadCats(maze_annotations.getCatIds())
cat_names = [cat['name'] for cat in cats]

# validation of number of images and annotations
image_ids = maze_annotations.getImgIds()
print('Number of images:', len(maze_annotations.getImgIds()))
print('Number of annotations:', len(maze_annotations.getAnnIds()))


# TODO: Convert maze annotations to superanimals format (nan-padded for the extra keypoints)
# TODO: Write out the maze annotations in the superanimals format
# TODO: Open converted maze annotations in superanimals format
# TODO: Open superanimals annotations
# TODO: Combine the two annotations


