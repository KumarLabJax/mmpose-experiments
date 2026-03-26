'''
This script combines and modifies the test/train JSON files of the Mathis group TopviewMouse5K dataset containing image and annotation data.
It combines the images and annotations from both datasets, adds a skeleton to the categories, assigns unique IDs to annotations (these fields were missing in the initial dataset files), splits the data into test, train, and validation sets,and writes the resulting datasets to separate JSON files.
The script puts the openfield-Pranav-2018-08-20 dataset into the test set and the rest of the data into the train and validation sets.
This allows for training on only the rest of the datasets to avoid data leakage from the openfield-Pranav-2018-08-20 dataset. Then we can test a zero-shot model on the openfield-Pranav-2018-08-20 dataset.
The openfield-Pranav-2018-08-20 dataset is separated into their original test and train splits except they are separated out from the other datasets now.
'''
# -----------------------------------------------------------------------
# NOTE: Paths below are set to internal cluster paths used during the
# experiments. Update them for your environment.
# -----------------------------------------------------------------------

import json
import random

def combine_and_modify_json_files(file1, file2, output_dir):
    # Define the skeleton to be added
    skeleton = [
        [0, 1], [0, 2], [1, 2], [1, 13], [2, 13]
    ]
    # Load the JSON data from both files
    with open(file1, 'r') as f1:
        data1 = json.load(f1)
    with open(file2, 'r') as f2:
        data2 = json.load(f2)
    # Separate out the 'openfield-Pranav-2018-08-20' data
    openfield_test_images = [img for img in data1['images'] if img['source_dataset'] == 'openfield-Pranav-2018-08-20']
    openfield_test_annotations = [ann for ann in data1['annotations'] if ann['image_id'] in [img['id'] for img in openfield_test_images]]
    openfield_train_images = [img for img in data2['images'] if img['source_dataset'] == 'openfield-Pranav-2018-08-20']
    openfield_train_annotations = [ann for ann in data2['annotations'] if ann['image_id'] in [img['id'] for img in openfield_train_images]]
    # Combine the remaining images and annotations from both datasets
    combined_images = [img for img in data1['images'] if img['source_dataset'] != 'openfield-Pranav-2018-08-20'] + [img for img in data2['images'] if img['source_dataset'] != 'openfield-Pranav-2018-08-20']
    combined_annotations = [ann for ann in data1['annotations'] if ann['image_id'] not in [img['id'] for img in openfield_test_images]] + [ann for ann in data2['annotations'] if ann['image_id'] not in [img['id'] for img in openfield_train_images]]
    # Create a dictionary to hold the combined dataset
    combined_data = {
        'images': combined_images,
        'annotations': combined_annotations,
        'categories': data1['categories']  # Assuming categories are the same in both files
    }
    # Modify the categories to include the skeleton
    combined_data['categories'][0]['skeleton'] = skeleton
    # Add unique ids to annotations
    for i, annotation in enumerate(combined_data['annotations']):
        annotation['id'] = i  # Unique id for each annotation
    # Add the skeleton and unique ids to the openfield datasets
    openfield_test_data = {
        'images': openfield_test_images,
        'annotations': openfield_test_annotations,
        'categories': combined_data['categories']
    }
    openfield_train_data = {
        'images': openfield_train_images,
        'annotations': openfield_train_annotations,
        'categories': combined_data['categories']
    }
    for i, annotation in enumerate(openfield_test_data['annotations']):
        annotation['id'] = i  # Unique id for each annotation in openfield_test
    for i, annotation in enumerate(openfield_train_data['annotations']):
        annotation['id'] = i + len(openfield_test_data['annotations'])  # Unique id for each annotation in openfield_train
    # Shuffle the remaining combined data
    random.shuffle(combined_data['images'])
    random.shuffle(combined_data['annotations'])
    # Split into train and val
    split_index = int(len(combined_data['images']) * 0.8)
    train_data = {
        'images': combined_data['images'][:split_index],
        'annotations': combined_data['annotations'][:split_index],
        'categories': combined_data['categories']
    }
    val_data = {
        'images': combined_data['images'][split_index:],
        'annotations': combined_data['annotations'][split_index:],
        'categories': combined_data['categories']
    }
    # Write the datasets to separate JSON files
    with open(output_dir + '/openfield_test.json', 'w') as f_test:
        json.dump(openfield_test_data, f_test, indent=4)
    with open(output_dir + '/openfield_train.json', 'w') as f_train:
        json.dump(openfield_train_data, f_train, indent=4)
    with open(output_dir + '/train.json', 'w') as f_train:
        json.dump(train_data, f_train, indent=4)
    with open(output_dir + '/val.json', 'w') as f_val:
        json.dump(val_data, f_val, indent=4)


file1 = '/projects/kumar-lab/choij/mmpose/TopviewMouse5K/annotations/test.json'
file2 = '/projects/kumar-lab/choij/mmpose/TopviewMouse5K/annotations/train.json'
output_dir = '/projects/kumar-lab/choij/mmpose/TopviewMouse5K/annotations/splits'
combine_and_modify_json_files(file1, file2, output_dir)

