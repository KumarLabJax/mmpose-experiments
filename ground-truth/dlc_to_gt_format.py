"""
Convert DeepLabCut prediction output to comparison CSV format.

Reads a DeepLabCut full-pickle prediction file (produced by deeplabcut.analyze_videos)
and extracts per-frame nose, tail, and maze corner predictions into a per-keypoint
CSV with columns: frame, keypoint, pos_x, pos_y, probability, model. DeepLabCut
sometimes detects multiple instances per keypoint; this script keeps all detections.

Input:  DLC full-pickle file (*_full.pickle)
Output: CSV file with per-keypoint predictions (model = 'dlc')
"""

import deeplabcut
import numpy as np
import pandas as pd

# -----------------------------------------------------------------------
# NOTE: Paths below are set to the internal cluster paths used during the
# experiments described in the paper. Update these to point to your local
# data if adapting this script for another environment.
# -----------------------------------------------------------------------

# use _full pickle file as it includes the objects as well as individuals
# deeplabcut.analyze_videos('/projects/kumar-lab/choij/maze-experiment-jaycee-2022-10-18/config.yaml', '/projects/kumar-lab/choij/maze-gt-evaluation/frames/ground_truth.mp4', videotype='.avi', auto_track=False)
# deeplabcut.convert_detections2tracklets('/projects/kumar-lab/choij/maze-experiment-jaycee-2022-10-18/config.yaml', '/projects/kumar-lab/choij/maze-gt-evaluation/frames/ground_truth.mp4')
dlc_data = deeplabcut.utils.read_pickle('/projects/kumar-lab/choij/maze-gt-evaluation/frames/ground_truthDLC_dlcrnetms5_maze-experimentOct18shuffle1_200000_full.pickle')

# create empty list to store dataframe into
out_data = []
per_kpt_data = []
all_kpts = []

# looking at out_data, the out_data[0] are the frames, so make a for loop. We are using try/except because there is 
# another field called 'metadata' that doesn't include information we want
for frame_idx in sorted(dlc_data.keys()):
    try:
        cur_frame_data = dlc_data[frame_idx]['coordinates'] 
        # pulling mouse head and tail points separately because sometimes DLC calls more than one each
        mouse_head_points= np.concatenate(cur_frame_data[0][0]) # pulling head points
        mouse_tail_points= np.concatenate(cur_frame_data[0][1]) # pulling tail points
        maze_corners = np.concatenate(cur_frame_data[0][2:]) # pulling all maze corners
        cur_frame_confidence = dlc_data[frame_idx]['confidence'] 
        confidence_head = np.concatenate(cur_frame_confidence[0]) # confidence for the head keypoints
        confidence_tail = np.concatenate(cur_frame_confidence[1]) # confidence for the tail keypoints
        out_data.append(pd.DataFrame({'mouse_head': [mouse_head_points], 'mouse_tail': [mouse_tail_points], 'maze_corners': [maze_corners], 'confidence_head': [confidence_head], 'confidence_tail': [confidence_tail], 'frame_idx': [frame_idx]}))
        per_kpt_data.append(pd.DataFrame({'frame': frame_idx, 'keypoint': 'nose', 'probability': cur_frame_confidence[0][:,0], 'pos_x': cur_frame_data[0][0][:,0], 'pos_y': cur_frame_data[0][0][:,1], 'model': 'dlc'}))
        per_kpt_data.append(pd.DataFrame({'frame': frame_idx, 'keypoint': 'butt', 'probability': cur_frame_confidence[1][:,0], 'pos_x': cur_frame_data[0][1][:,0], 'pos_y': cur_frame_data[0][1][:,1], 'model': 'dlc'}))
        per_kpt_data.append(pd.DataFrame({'frame': frame_idx, 'keypoint': 'maze_corner_tl', 'probability': cur_frame_confidence[2][:,0], 'pos_x': cur_frame_data[0][2][:,0], 'pos_y': cur_frame_data[0][2][:,1], 'model': 'dlc'}))
        per_kpt_data.append(pd.DataFrame({'frame': frame_idx, 'keypoint': 'maze_corner_tr', 'probability': cur_frame_confidence[3][:,0], 'pos_x': cur_frame_data[0][3][:,0], 'pos_y': cur_frame_data[0][3][:,1], 'model': 'dlc'}))
        per_kpt_data.append(pd.DataFrame({'frame': frame_idx, 'keypoint': 'maze_corner_br', 'probability': cur_frame_confidence[4][:,0], 'pos_x': cur_frame_data[0][4][:,0], 'pos_y': cur_frame_data[0][4][:,1], 'model': 'dlc'}))
        per_kpt_data.append(pd.DataFrame({'frame': frame_idx, 'keypoint': 'maze_corner_bl', 'probability': cur_frame_confidence[5][:,0], 'pos_x': cur_frame_data[0][5][:,0], 'pos_y': cur_frame_data[0][5][:,1], 'model': 'dlc'}))
    except:
        pass

        # concatenating all of the dictionaries into a csv file. 
        # reset_index(drop=True) and index=False to get rid of empty first column in csv
out_data = pd.concat(out_data).reset_index(drop=True)
out_data.to_csv('out_data.csv', index=False)
per_kpt_data_concat = pd.concat(per_kpt_data).reset_index(drop=True)
per_kpt_data_concat.to_csv('dlc_all_data.csv', index=False)

