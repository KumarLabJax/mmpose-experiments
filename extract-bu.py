# python /mmpose/demo/bottomup_demo.py \
#     /projects/kumar-lab/choij/mmpose/bu_config_file.py \
#     /projects/kumar-lab/choij/mmpose/work_dirs/bu/epoch_140.pth \
#     --input /projects/kumar-lab/choij/mmpose/test-inference/compare-dlc-mmpose/segmented/004-Maze0122_1_2023-09-20_01-00-00.avi \
#     --output-root /projects/kumar-lab/choij/mmpose/test-inference/compare-dlc-mmpose/segmented/vis_results/ \
#     --save-predictions --draw-heatmap --show-kpt-idx 

import json
import h5py
import numpy as np
import pandas as pd

# Path to the maze corners JSON file
mc_json_file = '/projects/kumar-lab/choij/mmpose/test-inference/compare-dlc-mmpose/segmented/vis_results/mc_results_004-Maze0122_1_2023-09-20_01-00-00.json'
# Path to the mouse JSON file
mouse_json_file = '/projects/kumar-lab/choij/mmpose/test-inference/compare-dlc-mmpose/segmented/vis_results/mouse_results_004-Maze0122_1_2023-09-20_01-00-00.json'

with open(mouse_json_file) as f:
    data = json.load(f)

with open(mc_json_file) as l:
    data_mc = json.load(l)

outfile = '/projects/kumar-lab/choij/mmpose/test-inference/compare-dlc-mmpose/segmented/vis_results/test.h5'

hf = h5py.File(outfile, "w")

frames = []
nose_kpt = []
nose_x = []
nose_y = []

for instance in data['instance_info']:
    frame_id = instance['frame_id']
    frames.append(frame_id)
    tmp_inst = instance['instances']
    # instance_keypoints_flat = [kp for inst in tmp_inst for kp in inst['keypoints']]
    nose_kpt = tmp_inst[0]['keypoints'][0]
    nose_x.append(nose_kpt[0])
    nose_y.append(nose_kpt[1])


maze_tl_x = []
maze_tl_y = []
maze_tr_x = []
maze_tr_y = []
maze_br_x = []
maze_br_y = []
maze_bl_x = []
maze_bl_y = []
for instance_mc in data_mc['instance_info']:
    tmp_inst = instance_mc['instances']
    # instance_keypoints_flat = [kp for inst in tmp_inst for kp in inst['keypoints']]
    maze_tl_kpt = tmp_inst[0]['keypoints'][0]
    maze_tr_kpt = tmp_inst[0]['keypoints'][1]
    maze_br_kpt = tmp_inst[0]['keypoints'][2]
    maze_bl_kpt = tmp_inst[0]['keypoints'][3]
    maze_tl_x.append(maze_tl_kpt[0])
    maze_tl_y.append(maze_tl_kpt[1])
    maze_tr_x.append(maze_tr_kpt[0])
    maze_tr_y.append(maze_tr_kpt[1])
    maze_br_x.append(maze_br_kpt[0])
    maze_br_y.append(maze_br_kpt[1])
    maze_bl_x.append(maze_bl_kpt[0])
    maze_bl_y.append(maze_bl_kpt[1])

frames = np.array(frames)
nose_x = np.array(nose_x)
nose_y = np.array(nose_y)
nose_data = np.stack([frames,nose_x,nose_y]).T
maze_tl_x = np.median(np.array(maze_tl_x))
maze_tl_y = np.median(np.array(maze_tl_y))
maze_tr_x = np.median(np.array(maze_tr_x))
maze_tr_y = np.median(np.array(maze_tr_y))
maze_br_x = np.median(np.array(maze_br_x))
maze_br_y = np.median(np.array(maze_br_y))
maze_bl_x = np.median(np.array(maze_bl_x))
maze_bl_y = np.median(np.array(maze_bl_y))
maze_data = np.stack([maze_tl_x,maze_tl_y,maze_tr_x,maze_tr_y,maze_br_x,maze_br_y,maze_bl_x,maze_bl_y])



# Save data to HDF5
hf.create_dataset("nose_prediction", data=nose_data)
hf.create_dataset("maze_prediction", data=maze_data)


# Close the HDF5 file
hf.close()
