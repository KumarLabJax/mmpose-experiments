import sleap
import os
import json
from pycocotools.coco import COCO
import pycocotools._mask as _mask

labels = sleap.load_file("/projects/kumar-lab/choij/sleap-maze/mouse_only.slp")

# Base directory where all images are now located
base_image_dir = "/projects/kumar-lab/choij/mmpose/coco-format/images"

categories = [{
	'id': 1,
	'name': 'mouse',
	'supercategory': 'animal',
	'keypoints': ['nose', 'butt'],  # keypoints names here
	'skeleton': []  # connections between keypoints
}]


images = []
annotations = []
# image_id and annotation_id used to match up the image and annotation associated with the same frame
image_id = 1 # start on id 1
annotation_id = 1 # start on annotation 1

for labeled_frame in labels:
    video_backend = labeled_frame.video.backend # Path to the image (according to sleap)
    frame_idx = labeled_frame.frame_idx # frame index
    if video_backend.filenames and 0 <= frame_idx < len(video_backend.filenames):
        original_path = video_backend.filenames[frame_idx]
        # get original folder and filename according to sleap (which is also dlc format in this instance)
        original_folder, original_file_name = os.path.split(original_path)
        # get video folder name to prefix to the filename from sleap format
        video_folder_name = os.path.basename(original_folder)
        # get new filename after concatenating parent folder name and image file name
        new_file_name = f"{video_folder_name}_{original_file_name}"
        # new full path to the new location of the frame
        frame_specific_path = os.path.join(base_image_dir, new_file_name)
        images.append({
            "id": image_id,
            "file_name": frame_specific_path,  
            "height": video_backend.height_, 
            "width": video_backend.width_
        })
        for instance in labeled_frame.instances:
            nose_point = instance.points[0] # access the nose point
            butt_point = instance.points[1] # access the butt point
            keypoints = [nose_point.x, nose_point.y, 2,  # 2 which saus the keypoint is visible and labeled
                         butt_point.x, butt_point.y, 2]
            annotations.append({
                "id": annotation_id,
                "image_id": image_id,
                "category_id": 1, # category 1 just means mouse in my dataset.
                "keypoints": keypoints,
                "num_keypoints": len(keypoints) // 3,
                "bbox": [min(nose_point.x, butt_point.x), min(nose_point.y, butt_point.y),
                         abs(nose_point.x - butt_point.x), abs(nose_point.y - butt_point.y)],  # Example simple bbox
                "area": abs(nose_point.x - butt_point.x) * abs(nose_point.y - butt_point.y),  # Example simple area
                "iscrowd": 0
            })
            annotation_id += 1
        image_id += 1


coco_dataset = {
    "images": images,
    "annotations": annotations,
    "categories": categories
}

# Write COCO dataset to JSON file
with open('/projects/kumar-lab/choij/mmpose/coco-format/annotations/train_labels.json', 'w') as f:
    json.dump(coco_dataset, f)

# Load and validate COCO dataset with PyCOCOTools
coco = COCO('mouse_coco_format.json')





# from pycocotools.coco import COCO
# import numpy as np
# import skimage.io as io
# import matplotlib.pyplot as plt
# import pylab

# pylab.rcParams['figure.figsize'] = (8.0, 10.0)

# dataDir='/projects/kumar-lab/choij/sleap-maze/'
# dataType='jaycee_test'
# annFile='mouse_coco_format.json'.format()
# coco=COCO(annFile)

