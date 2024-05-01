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

frames = np.array(frames)
nose_x = np.array(nose_x)
nose_y = np.array(nose_y)
nose_data = np.stack([frames,nose_x,nose_y]).T



# Save data to HDF5
hf.create_dataset("nose_prediction", data=nose_data)

# Close the HDF5 file
hf.close()
