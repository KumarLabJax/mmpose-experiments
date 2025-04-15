import json
import pandas as pd

# Path to the JSON files
mouse_json_file = '/projects/kumar-lab/choij/maze-gt-evaluation/ofa-gt-images/test/results_ofa-gt.json'

model_name = 'bu_dekr'

# Opening the JSON files
with open(mouse_json_file) as f:
    data_mouse = json.load(f)

# Initialize a list to store the formatted data
full_df = []
# Iterate over each instance in the mouse data
for instance in data_mouse['instance_info']:
    frame_id = instance['frame_id']
    formatted_frame_id = f'frame{int(frame_id)-1:03d}'
    # Iterate over each object instance in the current frame
    for obj in instance['instances']:
        keypoints = obj.get('keypoints', [])
        keypoint_scores = obj.get('keypoint_scores', [])
        # Check if keypoints and keypoint_scores are present
        if len(keypoints) == len(keypoint_scores):
            for kpt_idx, (kpt, score) in enumerate(zip(keypoints, keypoint_scores)):
                # Assuming keypoints is a list of [x, y] and we need to handle each point
                kpt_x, kpt_y = kpt
                kpt_name = f'keypoint_{kpt_idx}'  # or use a mapping if available
                full_df.append(pd.DataFrame({
                    'frame': [formatted_frame_id],
                    'keypoint': [kpt_name],
                    'probability': [score],
                    'pos_x': [kpt_x],
                    'pos_y': [kpt_y],
                    'model': [model_name]
                }))
        else:
            print(f"Mismatch in keypoints and scores length for frame {formatted_frame_id}")

# Combine all dataframes into one
if full_df:
    final_df = pd.concat(full_df).reset_index(drop=True)
    # Save to CSV
    final_df.to_csv('/projects/kumar-lab/choij/maze-gt-evaluation/gt-data-frames/ofa/trained_ofa_topview_and_ofa_gt/' + str(model_name) + '_all_data.csv',index=False)
else:
    print("No data found to save.")

