"""
Convert SLEAP annotations (.slp) to COCO-format JSON for MMPose training.

Reads a SLEAP label file containing keypoint annotations, associates each
frame with its bounding box from an existing COCO bbox JSON, and writes a
COCO-format annotation file (images + annotations + categories). Supports
both the maze-corners and mouse-in-maze datasets by switching the input
.slp file path.

Input:  SLEAP .slp file, existing bounding box COCO JSON
Output: COCO JSON with keypoint annotations
"""

import sleap
import os
import json
import matplotlib.pyplot as plt
import skimage.io as io
from pycocotools.coco import COCO
import pandas as pd

# -----------------------------------------------------------------------
# NOTE: Paths below are set to the internal cluster paths used during the
# experiments described in the paper. Update these to point to your local
# data if adapting this script for another environment.
# -----------------------------------------------------------------------
labels = sleap.load_file("/projects/kumar-lab/choij/sleap-maze/maze_only.slp")
# labels = sleap.load_file("/projects/kumar-lab/choij/sleap-maze/mouse_only.slp")

# base directory where all images are now located
base_image_dir = "/projects/kumar-lab/choij/mmpose/coco-format/maze_corners/images"
bbox_annotations = '/projects/kumar-lab/choij/mmpose/coco-format/annotations/bbox_combined.json'

bbox = COCO('/projects/kumar-lab/choij/mmpose/coco-format/annotations/bbox_combined.json')

cats = bbox.loadCats(bbox.getCatIds())
cat_names = [cat['name'] for cat in cats]

# validation of number of images and annotations
image_ids = bbox.getImgIds()
print('Number of images:', len(image_ids))
print('Number of annotations:', len(bbox.getAnnIds()))


# bbox information into a dataframe
data = []
for image_id in image_ids:
	image_info = bbox.loadImgs(image_id)[0]
	annIds = bbox.getAnnIds(imgIds=image_info['id'], iscrowd=None)
	anns = bbox.loadAnns(annIds)
	for ann in anns:
		data.append({
			'image_id': image_info['id'],
			'file_name': image_info['file_name'],
			'width': image_info['width'],
			'height': image_info['height'],
			'ann_id': ann['id'],
			'category_id': ann['category_id'],
			'bbox': ann['bbox'],
			'area': ann['area'],
			'iscrowd': ann['iscrowd']
		})


df_bbox = pd.DataFrame(data)
bbox_df = pd.DataFrame(df_bbox['bbox'].tolist(), columns=['bbox_x', 'bbox_y', 'bbox_width', 'bbox_height'])
# combine the separated 'bbox' columns with the df
df_bbox = df_bbox.drop(columns=['bbox']).join(bbox_df)

df_bbox_maze = df_bbox[df_bbox['category_id']==0]
df_bbox_mouse = df_bbox[df_bbox['category_id']==1]

# Output information for the final coco-format of hard-coded entries into it
categories = [{
	'id': 1,
	'name': 'mouse',
	'supercategory': 'animal',
	'keypoints': ['corner_tl', 'corner_tr', 'corner_br', 'corner_bl'],  # keypoints names here
	'skeleton': []  # connections between keypoints
}]


# put all keypoints into one dataframe for easier processing
annotations = []
annotation_id = 1
for labeled_frame in labels:
	video_backend = labeled_frame.video.backend
	frame_idx = labeled_frame.frame_idx
	if video_backend.filenames and 0 <= frame_idx < len(video_backend.filenames):
		original_path = video_backend.filenames[frame_idx]
		original_folder, original_file_name = os.path.split(original_path)
		video_folder_name = os.path.basename(original_folder)
		new_file_name = f"{video_folder_name}_{original_file_name}"
		frame_specific_path = os.path.join(base_image_dir, new_file_name)
		for instance in labeled_frame.instances:
			if not instance.points:
				print("Points are empty for instance. Skip")
				continue
			if len(instance.points) < 4:
				print("There aren't enough points for instance. Skip")
				continue
			points_data = {}
			for i, point in enumerate(instance.points):
				points_data[f"point_{i}_x"] = point.x
				points_data[f"point_{i}_y"] = point.y
			annotation_entry = {
				"annotation_id": annotation_id,
				"file_name": new_file_name,
			}
			annotation_entry.update(points_data)
			annotations.append(annotation_entry)
			annotation_id += 1


df_keypoints = pd.DataFrame(annotations)
combined_df = pd.merge(left=df_bbox_maze, right=df_keypoints,left_on='file_name', right_on='file_name', how='inner')

# Initialize lists and variables
images = []
annotations = []
annotatation_id = 0
# Process each row in combined_df
for index, row in combined_df.iterrows():
	final_keypoints = [
		row['point_0_x'], row['point_0_y'], 2,
		row['point_1_x'], row['point_1_y'], 2,
		row['point_2_x'], row['point_2_y'], 2,
		row['point_3_x'], row['point_3_y'], 2
	]
	annotations.append({
		"id": annotation_id,  # Convert to int for JSON compatibility
		"image_id": int(row['image_id']),  # Convert to int for JSON compatibility
		"category_id": 1,  # Convert to int for JSON compatibility
		"keypoints": final_keypoints,
		# "num_keypoints": len(final_keypoints) // 3,
		"num_keypoints": 4,
		"bbox": [row['bbox_x'], row['bbox_y'], row['bbox_width'], row['bbox_height']],
		"area": float(row['area']),  # Convert to float for JSON compatibility
		"iscrowd": int(row['iscrowd'])  # Convert to int for JSON compatibility
	})
	# Collect unique images (assuming images are repeated in annotations)
	if row['image_id'] not in images:
		images.append({
			"id": int(row['image_id']),  # Convert to int for JSON compatibility
			"file_name": row['file_name'],
			"width": int(row['width']),  # Convert to int for JSON compatibility
			"height": int(row['height'])  # Convert to int for JSON compatibility
		})
	annotation_id += 1

# Create COCO dataset
coco_dataset = {
	"images": images,
	"annotations": annotations,
	"categories": categories
}

# Write COCO dataset to JSON file
json_file_path = '/projects/kumar-lab/choij/mmpose/coco-format/maze_corners/annotations/all_labels.json'
with open(json_file_path, 'w') as f:
	json.dump(coco_dataset, f, indent=4)  # Use indent for pretty formatting



# read in coco dataset with pycocotools
coco = COCO('/projects/kumar-lab/choij/mmpose/coco-format/maze_corners/annotations/all_labels.json')

categories = coco.loadCats(coco.getCatIds())
category_names = [cat['name'] for cat in categories]
print('Categories:', category_names)

# validation of number of images and annotations
image_ids = coco.getImgIds()
print('Number of images:', len(image_ids))
print('Number of annotations:', len(coco.getAnnIds()))


# save visualizations
visualization_dir = '/projects/kumar-lab/choij/mmpose/coco-format/maze_corners//vis'
os.makedirs(visualization_dir, exist_ok=True) 
base_image_dir = "/projects/kumar-lab/choij/mmpose/coco-format/images"

# This code block plots all of the keypoints and bounding boxes from the annotations
for image_id in coco.getImgIds():
	print(image_id)
	image_info = coco.loadImgs(image_id)[0]
	annIds = coco.getAnnIds(imgIds=image_info['id'], iscrowd=None)
	anns = coco.loadAnns(annIds)
	# full path to image file
	image_path = os.path.join(base_image_dir, image_info["file_name"])
	image = io.imread(image_path)
	# plot information
	plt.figure(figsize=(8, 8))
	plt.imshow(image); plt.axis('off')
	coco.showAnns(anns, draw_bbox=True)
	# output file path
	output_file_name = os.path.splitext(image_info["file_name"])[0] + '.png' 
	output_path = os.path.join(visualization_dir, output_file_name)
	plt.savefig(output_path, bbox_inches='tight', pad_inches=0)
	plt.close() 


