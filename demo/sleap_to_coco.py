
import sleap
import os
import json
import matplotlib.pyplot as plt
import skimage.io as io
from pycocotools.coco import COCO

labels = sleap.load_file("/projects/kumar-lab/choij/sleap-maze/mouse_only.slp")

# base directory where all images are now located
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
			"file_name": new_file_name,  
			"height": video_backend.height_, 
			"width": video_backend.width_
		})
		for instance in labeled_frame.instances:
			nose_point = instance.points[0] # access the nose point
			butt_point = instance.points[1] # access the butt point
			keypoints = [nose_point.x, nose_point.y, 2,  # 2 which saus the keypoint is visible and labeled
						 butt_point.x, butt_point.y, 2]
			# calculate the center between nose and butt points
			center_x = (nose_point.x + butt_point.x)/2
			center_y = (nose_point.y + butt_point.y)/2
			# bounding box size HARDCODED. Might adjust if it doesn't fit the mouse nicely
			bbox_width=150
			bbox_height=150
			# calculate the top left corner of the bounding box
			bbox_x = center_x - bbox_width / 2
			bbox_y = center_y - bbox_height / 2
			annotations.append({
				"id": annotation_id,
				"image_id": image_id,
				"category_id": 1, # category 1 just means mouse in my dataset.
				"keypoints": keypoints,
				"num_keypoints": len(keypoints) // 3,
				"bbox": [bbox_x, bbox_y, bbox_width, bbox_height],
				"area": bbox_width * bbox_height,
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
with open('/projects/kumar-lab/choij/mmpose/coco-format/annotations/train_labels.json', 'w') as f:
	json.dump(coco_dataset, f)




# read in coco dataset with pycocotools
coco = COCO('/projects/kumar-lab/choij/mmpose/coco-format/annotations/train_labels.json')

categories = coco.loadCats(coco.getCatIds())
category_names = [cat['name'] for cat in categories]
print('Categories:', category_names)

# validation of number of images and annotations
image_ids = coco.getImgIds()
print('Number of images:', len(image_ids))
print('Number of annotations:', len(coco.getAnnIds()))


# save visualizations
visualization_dir = '/projects/kumar-lab/choij/mmpose/coco-format/visualizations'
os.makedirs(visualization_dir, exist_ok=True) 
base_image_dir = "/projects/kumar-lab/choij/mmpose/coco-format/images"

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
	coco.showAnns(anns, draw_bbox=True)
	# output file path
	output_file_name = os.path.splitext(image_info["file_name"])[0] + '.png' 
	output_path = os.path.join(visualization_dir, output_file_name)
	plt.savefig(output_path, bbox_inches='tight', pad_inches=0)
	plt.close() 
