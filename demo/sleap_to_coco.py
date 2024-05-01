
import sleap
import os
import json
import matplotlib.pyplot as plt
import skimage.io as io
from pycocotools.coco import COCO

labels = sleap.load_file("/projects/kumar-lab/choij/sleap-maze/maze_only.slp")

# base directory where all images are now located
base_image_dir = "/projects/kumar-lab/choij/mmpose/coco-format/maze_corners/images"

categories = [{
	'id': 1,
	'name': 'mouse',
	'supercategory': 'animal',
	'keypoints': ['corner_tl', 'corner_tr', 'corner_br', 'corner_bl'],  # keypoints names here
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
			"file_name": new_file_name,  
			"height": video_backend.height_, 
			"width": video_backend.width_
		})
		for instance in labeled_frame.instances:
			if not instance.points:  # Check if points is empty
				print("Points are empty for instance. Skip")
				continue  # Skip to the next iteration if points are empty
			if len(instance.points) < 4:  # Check if there are less than 4 points
				print("There aren't enough points for instance. Skip")
				continue  # Skip to the next iteration if there aren't enough points
			corner_tl = instance.points[0] # access the top left corner
			corner_tr = instance.points[1] # access the top right corner
			corner_br = instance.points[2] # access the bottom right corner
			corner_bl = instance.points[3] # access the bottom left corner
			keypoints = [corner_tl.x, corner_tl.y, 2,  # 2 which saus the keypoint is visible and labeled
						 corner_tr.x, corner_tr.y, 2,
						 corner_br.x, corner_br.y, 2,
						 corner_bl.x, corner_bl.y, 2
						 ]
			# calculate the center between nose and butt points
			annotations.append({
				"id": annotation_id,
				"image_id": image_id,
				"category_id": 1, # category 1 just means mouse in my dataset.
				"keypoints": keypoints,
				"num_keypoints": len(keypoints) // 3,
				"bbox": [0, 400, 800, 800],
				"area": 320000,
				"iscrowd": 0
			})
			annotation_id += 1
		image_id += 1


coco_dataset = {
	"images": images,
	"annotations": annotations,
	"categories": categories
}

# write new dataset out to a json
with open('/projects/kumar-lab/choij/mmpose/coco-format/maze_corners/annotations/train_labels.json', 'w') as f:
	json.dump(coco_dataset, f)




# read in coco dataset with pycocotools
coco = COCO('/projects/kumar-lab/choij/mmpose/coco-format/maze_corners/annotations/train_labels.json')

categories = coco.loadCats(coco.getCatIds())
category_names = [cat['name'] for cat in categories]
print('Categories:', category_names)

# validation of number of images and annotations
image_ids = coco.getImgIds()
print('Number of images:', len(image_ids))
print('Number of annotations:', len(coco.getAnnIds()))


# save visualizations
visualization_dir = '/projects/kumar-lab/choij/mmpose/coco-format/maze_corners/visualizations'
os.makedirs(visualization_dir, exist_ok=True) 
base_image_dir = "/projects/kumar-lab/choij/mmpose/coco-format/maze_corners/images"

# This code block plots all of the keypoints and bounding boxes from the annotations
for image_id in coco.getImgIds():
	image_info = coco.loadImgs(image_id)[0]
	annIds = coco.getAnnIds(imgIds=image_info['id'], iscrowd=None)
	anns = coco.loadAnns(annIds)
	# full path to image file
	image_path = os.path.join(base_image_dir, image_info["file_name"])
	image = io.imread(image_path)
	# plot information
	plt.figure(figsize=(8, 8))
	plt.imshow(image); plt.axis('off')
	coco.showAnns(anns, draw_bbox=False)
	# output file path
	output_file_name = os.path.splitext(image_info["file_name"])[0] + '.png' 
	output_path = os.path.join(visualization_dir, output_file_name)
	plt.savefig(output_path, bbox_inches='tight', pad_inches=0)
	plt.close() 
