"""
Split a COCO annotation JSON into train and validation sets by experiment ID.

Groups images by their experiment number (parsed from the filename) and
assigns whole experiments to train or validation to prevent data leakage
across splits. Default ratio is 80% train / 20% validation.

Input:  all_labels.json  (combined COCO annotation file)
Output: train_split.json, val_split.json
"""

import json
import numpy as np
import re

# seed for reproducibility
np.random.seed(42)

# Ratios for the train val split
# Everything is split by experiment numbers, not just arbitrarily by frames
train_ratio = 0.8
val_ratio = 0.2

# read in dataset
with open('all_labels.json', 'r') as file:
    data = json.load(file)

# get lists of images and annotations
images = data['images']
annotations = data['annotations']

# function to extract experiment names
def get_experiment_name(file_name):
    match = re.search(r'Maze\d{4}', file_name)
    return match.group(0) if match else None


# group images by expt string
experiments = {}
for image in images:
    experiment_name = get_experiment_name(image['file_name'])
    if experiment_name:
        if experiment_name not in experiments:
            experiments[experiment_name] = []
        experiments[experiment_name].append(image['id'])


# Split experiments into train and val sets
experiment_names = list(experiments.keys())
np.random.shuffle(experiment_names)

train_cutoff = int(len(experiment_names) * train_ratio)
val_cutoff = train_cutoff + int(len(experiment_names) * val_ratio)

train_experiments = set(experiment_names[:train_cutoff])
val_experiments = set(experiment_names[train_cutoff:val_cutoff])

train_ids = set([image_id for exp in train_experiments for image_id in experiments[exp]])
val_ids = set([image_id for exp in val_experiments for image_id in experiments[exp]])

train_images = [image for image in images if image['id'] in train_ids]
val_images = [image for image in images if image['id'] in val_ids]

train_annotations = [annotation for annotation in annotations if annotation['image_id'] in train_ids]
val_annotations = [annotation for annotation in annotations if annotation['image_id'] in val_ids]

train_data = {'images': train_images, 'annotations': train_annotations, 'categories': data['categories']}
val_data = {'images': val_images, 'annotations': val_annotations, 'categories': data['categories']}

# Save the different splits
with open('train_split.json', 'w') as file:
    json.dump(train_data, file)


with open('val_split.json', 'w') as file:
    json.dump(val_data, file)


print(f"Datasets split into {len(train_images)} training and {len(val_images)} validation images.")
