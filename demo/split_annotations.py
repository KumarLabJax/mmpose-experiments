import json
import numpy as np

# seed for reproducibility
np.random.seed(42)

# Ratios for the train val split
# TODO: for now the data is highly correlated. Should split by video in the future
train_ratio = 0.8
val_ratio = 0.2

# read in dataset
with open('train_labels.json', 'r') as file:
    data = json.load(file)

# get lists of images and annotations
images = data['images']
annotations = data['annotations']

# splitting
image_ids = [image['id'] for image in images]
np.random.shuffle(image_ids)

train_cutoff = int(len(image_ids) * train_ratio)
val_cutoff = train_cutoff + int(len(image_ids) * val_ratio)

train_ids = set(image_ids[:train_cutoff])
val_ids = set(image_ids[train_cutoff:val_cutoff])

train_images = [image for image in images if image['id'] in train_ids]
val_images = [image for image in images if image['id'] in val_ids]

train_annotations = [annotation for annotation in annotations if annotation['image_id'] in train_ids]
val_annotations = [annotation for annotation in annotations if annotation['image_id'] in val_ids]

# Prepare the split datasets
train_data = {'images': train_images, 'annotations': train_annotations, 'categories': data['categories']}
val_data = {'images': val_images, 'annotations': val_annotations, 'categories': data['categories']}

# Save the split datasets
with open('train_split.json', 'w') as file:
    json.dump(train_data, file)

with open('val_split.json', 'w') as file:
    json.dump(val_data, file)

print(f"Datasets split into {len(train_images)} training and {len(val_images)} validation images.")
