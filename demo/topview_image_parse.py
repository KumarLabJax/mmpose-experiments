"""
Copy images listed in a COCO JSON file to a flat destination directory.

Reads the 'images' list from a COCO annotation JSON and copies each referenced
image file from a source directory to a destination directory. Used to assemble
the image set for a dataset split before MMPose training or inference.

Input:  COCO JSON file, source image directory
Output: images copied to destination directory
"""
# -----------------------------------------------------------------------
# NOTE: Paths below are set to internal cluster paths used during the
# experiments. Update them for your environment.
# -----------------------------------------------------------------------

import json
import os
import shutil

def copy_images_from_json(json_file, dest_folder, source_folder):
    # Load the JSON data
    with open(json_file, 'r') as file:
        data = json.load(file)
    # Create destination folder if it doesn't exist
    if not os.path.exists(dest_folder):
        os.makedirs(dest_folder)
    # Copy each image to the destination folder
    for image in data['images']:
        img_path = image['file_name']  # Assuming file_name contains the relative path to the image
        img_path = img_path.replace('images/', '')
        # Full path to the image in the source folder
        full_img_path = os.path.join(source_folder, img_path)
        shutil.copy(full_img_path, dest_folder)


json_file = '/projects/kumar-lab/choij/mmpose/TopviewMouse5K/annotations/splits/openfield_test.json'
dest_folder = '/projects/kumar-lab/choij/mmpose/TopviewMouse5K/openfield_images_test_split/'
source_folder = '/projects/kumar-lab/choij/mmpose/TopviewMouse5K/images/'
copy_images_from_json(json_file, dest_folder, source_folder)


