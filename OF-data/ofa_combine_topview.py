# Use this script to combine transformed OFA training data (27 kpt format) with Superanimals (topviewmouse5k) with 27 keypoints (0-padded for the extra keypoints)
# Container: /projects/kumar-lab/choij/mmpose/mmpose.sif

from pycocotools.coco import COCO
import json

''' Read in ofa annotations'''
# File paths for train splits
# ofa_27kpt_annotation_path = '/projects/kumar-lab/choij/mmpose/OF_dataset/27_kpts/train.json'
# superanimals_annotation_path = '/projects/kumar-lab/choij/mmpose/TopviewMouse5K/annotations/splits/train.json'
# combined_annotation_path = '/projects/kumar-lab/choij/mmpose/OF_dataset/combined_ofa_superanimals/combined_ofa_superanimals_train.json'

# # File paths for test splits
ofa_27kpt_annotation_path = '/projects/kumar-lab/choij/mmpose/OF_dataset/27_kpts/validation.json'
superanimals_annotation_path = '/projects/kumar-lab/choij/mmpose/TopviewMouse5K/annotations/splits/openfield_test.json' # IMPORTANT NOTE. only the openfield_test.json is used for the superanimals dataset val even though the other test set and the other train set do exist.
combined_annotation_path = '/projects/kumar-lab/choij/mmpose/OF_dataset/combined_ofa_superanimals/combined_ofa_superanimals_validation.json'


'''Open converted ofa annotations in superanimals format'''
with open(ofa_27kpt_annotation_path, 'r') as file:
    ofa_annotations_data = json.load(file)


'''Open superanimals annotations'''
with open(superanimals_annotation_path, 'r') as file:
    superanimals_annotations_data = json.load(file)


# Remove 'images/' from superanimals image paths
for image in superanimals_annotations_data['images']:
    image['file_name'] = image['file_name'].replace('images/', '')


'''Combine ofa and superanimals annotations'''
# Initialize the combined data structure with ofa data as a base
combined_data = {
    "images": ofa_annotations_data['images'],
    "annotations": ofa_annotations_data['annotations'],
    "categories": ofa_annotations_data['categories']
}

# Create offset for unique IDs in annotations to avoid duplicates
# Find the max ID in maze annotations for images and annotations
max_image_id = max(img['id'] for img in ofa_annotations_data['images'])
max_annotation_id = max(ann['id'] for ann in ofa_annotations_data['annotations'])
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
