'''
Script used to compare DLC, mmpose, and ground truth. Calculates PCK metrics and pixel errors. Requires all of the files to be in the common format from upstream scripts. Produces figure comparing PCK for nose-butt keypoints between DLC and mmpose.
'''
import pandas as pd
import numpy as np
import scipy
import plotnine as p9

gt = pd.read_csv('/projects/kumar-lab/choij/maze-gt-evaluation/gt_all_data.csv')
mmpose = pd.read_csv('/projects/kumar-lab/choij/maze-gt-evaluation/mmpose_all_data.csv')
dlc = pd.read_csv('/projects/kumar-lab/choij/maze-gt-evaluation/dlc_all_data.csv')

def fill_empty_dlc_kpts(keypoint_df,keypoint_name):
    """
    Fills missing keypoints in a DataFrame with NaNs for a specified range of frame numbers.
    This function ensures that every frame in the specified range has a corresponding keypoint entry.
    If a keypoint is missing for a particular frame, the function fills it with NaNs and appropriate
    default values.
    Args:
        keypoint_df (pd.DataFrame): DataFrame containing keypoint data for specific frames.
                                    Must include 'frame' and 'probability' columns.
        keypoint_name (str): The name of the keypoint to be filled in missing frames.
    Returns:
        pd.DataFrame: A DataFrame with missing frames filled with NaNs and appropriate default values.
                      The DataFrame will have columns 'frame', 'keypoint', 'probability', 'pos_x', 'pos_y', and 'model'.
    """
    keypoint_df['frame_num'] = keypoint_df['frame'].str.extract(r'(\d+)').astype(int)
    # Get the range of frame numbers
    all_frames = range(keypoint_df['frame_num'].min(), keypoint_df['frame_num'].max() + 1)
    # Create a DataFrame with all possible frame numbers
    all_frames_df = pd.DataFrame({'frame_num': all_frames})
    # Merge the existing df with the df of all frame numbers, filling missing values with correct frame names
    merged_df = pd.merge(all_frames_df, keypoint_df, on='frame_num', how='left').fillna({'frame': 'frame' + all_frames_df['frame_num'].astype(str).str.zfill(3), 'keypoint': keypoint_name, 'probability': np.nan, 'pos_x': np.nan, 'pos_y': np.nan, 'model': 'dlc'})
    final = merged_df.drop(columns=['frame_num'])
    return final



# Removed frames with multiple predictions + fill in the frames without any predictions with NaNs. Only need to do with with DLC which sometimes has more predictions and also sometimes has no prediction.

# Convert 'frame' column to numeric for sorting
dlc['frame_num'] = dlc['frame'].str.extract(r'(\d+)').astype(int)
# Sort DataFrame by 'frame_num' and 'probability' in descending order
dlc_sorted = dlc.sort_values(by=['frame_num', 'probability'], ascending=[True, False])
# separate out each keypoint
# Drop duplicates keeping the first occurrence (which will have the highest probability due to sorting)
# Drop 'frame_num' column
dlc_nose = dlc_sorted[dlc_sorted['keypoint'] == 'nose'].drop_duplicates(subset='frame_num', keep='first').drop(columns=['frame_num'])
dlc_butt = dlc_sorted[dlc_sorted['keypoint'] == 'butt'].drop_duplicates(subset='frame_num', keep='first').drop(columns=['frame_num'])
dlc_tl = dlc_sorted[dlc_sorted['keypoint'] == 'maze_corner_tl'].drop_duplicates(subset='frame_num', keep='first').drop(columns=['frame_num'])
dlc_tr = dlc_sorted[dlc_sorted['keypoint'] == 'maze_corner_tr'].drop_duplicates(subset='frame_num', keep='first').drop(columns=['frame_num'])
dlc_br = dlc_sorted[dlc_sorted['keypoint'] == 'maze_corner_br'].drop_duplicates(subset='frame_num', keep='first').drop(columns=['frame_num'])
dlc_bl = dlc_sorted[dlc_sorted['keypoint'] == 'maze_corner_bl'].drop_duplicates(subset='frame_num', keep='first').drop(columns=['frame_num'])

nose = fill_empty_dlc_kpts(dlc_nose, 'nose')
butt = fill_empty_dlc_kpts(dlc_butt, 'butt')
tl = fill_empty_dlc_kpts(dlc_tl, 'maze_corner_tl')
tr = fill_empty_dlc_kpts(dlc_tr, 'maze_corner_tr')
br = fill_empty_dlc_kpts(dlc_br, 'maze_corner_br')
bl = fill_empty_dlc_kpts(dlc_bl, 'maze_corner_bl')

full_dlc_df = pd.concat([nose,butt,tl,tr,br,bl])

final_dlc = full_dlc_df.sort_values(by=['frame', 'keypoint'], ascending=[True, False])
final_mmpose = mmpose.sort_values(by=['frame', 'keypoint'], ascending=[True, False])
final_gt = gt.sort_values(by=['frame', 'keypoint'], ascending=[True, False])
 
def calculate_pixel_error(gt_data, pred_data):
    """
    Calculating pixel error distances between the ground truth and prediction values per frame
    Args:
        gt_data: pandas dataframe with the columns [frame, keypoint, probaility, pose_x, pos_y, model]. 
                frame is used to compare the correct frames to each other
        pred_data: pandas dataframe in the same format as the gt as input to compare between these 
                prediction pixel locations vs. gt
    Returns:
        pixel_errors: A list of arrays that contain a cdist between every single keypoint per frame.
    """
    pixel_errors = []
    for i in range(len(gt_data)):
        gt_x, gt_y = gt_data.iloc[i]['pos_x'], gt_data.iloc[i]['pos_y']
        # Find the corresponding prediction in pred_data
        ground_truth = np.array([[gt_x,gt_y]])
        pred_x, pred_y = pred_data.iloc[i]['pos_x'], pred_data.iloc[i]['pos_y']
        prediction = np.array([[pred_x,pred_y]])
        np.array
        error = scipy.spatial.distance.cdist(ground_truth,prediction)
        pixel_errors.append(error)
    return pixel_errors


def get_gt_body_lengths(gt_data):
    """
    Calculate the Euclidean distance between 'nose' and 'butt' keypoints for each frame.

    This function computes the body lengths by calculating the Euclidean distance 
    between the 'nose' and 'butt' keypoints in the ground truth data for each frame. 
    The ground truth data should be a pandas DataFrame with the columns 'keypoint', 'pos_x', and 'pos_y'.
    Args:
        gt_data (pd.DataFrame): df containing ground truth keypoint data. 
                                It must include columns 'keypoint', 'pos_x', and 'pos_y'.
                                The 'keypoint' column should have entries for 'nose' and 'butt'.
    Returns:
        np.ndarray: An array of Euclidean distances representing the body lengths between 'nose' and 'butt' for each frame.
    """
    gt_nose = gt_data[gt_data['keypoint'] == 'nose']
    gt_butt = gt_data[gt_data['keypoint'] == 'butt']
    gt_nose_x = gt_nose['pos_x']
    gt_nose_y = gt_nose['pos_y']
    gt_butt_x = gt_butt['pos_x']
    gt_butt_y = gt_butt['pos_y']
    # Stack the coordinates together for a cdist calculation
    gt_nose_array = np.stack((gt_nose_x, gt_nose_y), axis=-1)
    gt_butt_array = np.stack((gt_butt_x, gt_butt_y), axis=-1)
    # Calculate the Euclidean distance for each pair of points
    gt_body_length = np.linalg.norm(gt_nose_array - gt_butt_array, axis=1)
    return gt_body_length


body_lengths = get_gt_body_lengths(final_gt)

# Calculate pixel errors for DLC
dlc_errors = calculate_pixel_error(final_gt, final_dlc)

# Calculate pixel errors for mmpose
mmpose_errors = calculate_pixel_error(final_gt, final_mmpose)

def get_pck(gt_body_lengths, pred_error_distance, threshold, num_keypoints):
    """
    Calculates pck for predicted keypoints against the ground truth.

    This function calculates if a keypoint is within a given range (correct) or not (incorrect). 
    It returns a value for number of correct and incorrect.
    Args:
        gt_body_lengths: This is calculated in a previous step and is an array of the body lengths per frame
        pred_error_distance: This is the pixel error distance that was calculated for one of the prediction models
        threshold: This value is multiplied by the body length to give a normalized threshold for the correct and incorrect values
        num_keypoints: The number of keypoints (will probabaly be 2, 4, or 6)
    Returns:
        correct, incorrect: Sums of counts of correct and incorrect keypoint predictions
    """
    repeated_body_lengths = np.repeat(gt_body_lengths, num_keypoints)
    correct = 0
    incorrect = 0
    for i in range(len(pred_error_distance)):
        if pred_error_distance[i] <= (repeated_body_lengths[i] * threshold):
            correct +=1
        else:
            incorrect +=1
    return correct,incorrect


mmpose_corr, mmpose_incorr = get_pck(body_lengths, mmpose_errors, 0.5, 6)
dlc_corr, dlc_incorr = get_pck(body_lengths, dlc_errors, 0.5, 6)

mmpose_pck = mmpose_corr / (mmpose_corr + mmpose_incorr)
dlc_pck = dlc_corr / (dlc_corr + dlc_incorr)
mmpose_pck
dlc_pck

mmpose_nose_butt = final_mmpose[final_mmpose['keypoint']!='maze_corner_tl']
mmpose_nose_butt = mmpose_nose_butt[mmpose_nose_butt['keypoint']!= 'maze_corner_tr']
mmpose_nose_butt = mmpose_nose_butt[mmpose_nose_butt['keypoint']!= 'maze_corner_br']
mmpose_nose_butt = mmpose_nose_butt[mmpose_nose_butt['keypoint']!= 'maze_corner_bl']


dlc_nose_butt = final_dlc[final_dlc['keypoint']!='maze_corner_tl']
dlc_nose_butt = dlc_nose_butt[dlc_nose_butt['keypoint']!= 'maze_corner_tr']
dlc_nose_butt = dlc_nose_butt[dlc_nose_butt['keypoint']!= 'maze_corner_br']
dlc_nose_butt = dlc_nose_butt[dlc_nose_butt['keypoint']!= 'maze_corner_bl']

gt_nose_butt = final_gt[final_gt['keypoint']!='maze_corner_tl']
gt_nose_butt = gt_nose_butt[gt_nose_butt['keypoint']!='maze_corner_tr']
gt_nose_butt = gt_nose_butt[gt_nose_butt['keypoint']!='maze_corner_br']
gt_nose_butt = gt_nose_butt[gt_nose_butt['keypoint']!='maze_corner_bl']

dlc_nb_error = calculate_pixel_error(gt_nose_butt, dlc_nose_butt)
mmpose_nb_error = calculate_pixel_error(gt_nose_butt, mmpose_nose_butt)
dlc_nb_corr, dlc_nb_incorr = get_pck(body_lengths, dlc_nb_error, 0.5, 2)
mmpose_nb_corr, mmpose_nb_incorr = get_pck(body_lengths, mmpose_nb_error, 0.5, 2)

mmpose_nb_pck = mmpose_nb_corr / (mmpose_nb_corr + mmpose_nb_incorr)
dlc_nb_pck = dlc_nb_corr / (dlc_nb_corr + dlc_nb_incorr)
mmpose_nb_pck
dlc_nb_pck


def compute_pck_for_thresholds(gt_body_lengths, pred_error_distance, num_keypoints, thresholds):
    """
    Compute pck for a range of thresholds (0.1 0.2 etc until 1.0).

    This will be used to plot the pcks across a range.
    Args:
        gt_body_lengths: This is calculated in a previous step and is an array of the body lengths per frame
        pred_error_distance: This is the pixel error distance that was calculated for one of the prediction models
        num_keypoints: The number of keypoints (will probabaly be 2, 4, or 6)
        thresholds: These values are multiplied by the body length to give a normalized threshold for the correct and incorrect values. 
                    There are multiple threshold values.
    Returns:
        pck_values: list of pck values for all thresholds
    """
    pck_values = []
    for threshold in thresholds:
        correct, incorrect = get_pck(gt_body_lengths, pred_error_distance, threshold, num_keypoints)
        pck = correct / (correct + incorrect)
        pck_values.append(pck)
    return pck_values


# thresholds for pck computation
thresholds = np.arange(0.1, 1.1, 0.1)


# Compute PCK values for dlc and mmpose for the range of thresholds
dlc_nb_pcks = compute_pck_for_thresholds(body_lengths, dlc_nb_error, 2, thresholds)
mmpose_nb_pcks = compute_pck_for_thresholds(body_lengths, mmpose_nb_error, 2, thresholds)

df = pd.DataFrame({
    'Threshold': np.tile(thresholds, 2),
    'PCK': dlc_nb_pcks + mmpose_nb_pcks,
    'Model': ['DLC'] * len(thresholds) + ['MMPose'] * len(thresholds)
})


plot = (
    p9.ggplot(df, p9.aes(x='Threshold', y='PCK', color='Model')) +
    p9.geom_line() +
    p9.geom_point() +
    p9.labs(x='Threshold', y='PCK') +
    p9.ggtitle('PCK vs Threshold for Nose-Butt Keypoints') +
    p9.theme_bw()
)

plot.save('pck_thresholds.png')



# ones = np.ones((1,163))

# def compute_pck_for_kpt_distance(pixel_distances, pred_error_distance, num_keypoints, ones):
#     pck_values = []
#     for pixel_distance in pixel_distances:
#         correct, incorrect = get_pck(ones, pred_error_distance, pixel_distance, num_keypoints)
#         pck = correct / (correct + incorrect)
#         pck_values.append(pck)
#     return pck_values


# pixel_distances = np.arange(10, 110, 10)
# dlc_nb_pck_pixel = compute_pck_for_kpt_distance(pixel_distances, dlc_nb_error, 2, ones)
# mmpose_nb_pck_pixel = compute_pck_for_kpt_distance(pixel_distances, mmpose_nb_error, 2, ones)

# df_pixel = pd.DataFrame({
#     'Pixel Error Distance': np.tile(pixel_distances, 2),
#     'PCK': dlc_nb_pck_pixel + mmpose_nb_pck_pixel,
#     'Model': ['DLC'] * len(pixel_distances) + ['MMPose'] * len(pixel_distances)
# })

# plot_pixel = (
#     p9.ggplot(df_pixel, p9.aes(x='Pixel Error Distance', y='PCK', color='Model')) +
#     p9.geom_line() +
#     p9.geom_point() +
#     p9.labs(x='Threshold', y='PCK') +
#     p9.ggtitle('PCK vs Threshold for Nose-Butt Keypoints') +
#     p9.theme_bw()
# )


# plot_pixel.save('test_pixel.png')
