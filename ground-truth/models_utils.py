import pandas as pd
import scipy
import numpy as np


def read_in_data(input_file):
    data = pd.read_csv(input_file)
    final_data = data.sort_values(by=['frame', 'keypoint'], ascending=[True, False])
    return final_data



def read_in_dlc(dlc):
    # Removed frames with multiple predictions + fill in the frames without any predictions with NaNs. Only need to do with with DLC which sometimes has more predictions and also sometimes has no prediction.
    # Convert 'frame' column to numeric for sorting
    dlc_df = pd.read_csv(dlc)
    dlc_df['frame_num'] = dlc_df['frame'].str.extract(r'(\d+)').astype(int)
    # Sort DataFrame by 'frame_num' and 'probability' in descending order
    dlc_sorted = dlc_df.sort_values(by=['frame_num', 'probability'], ascending=[True, False])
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
    return final_dlc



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
    pck = correct / (correct + incorrect)
    return pck




def nose_butt_extract(final_df):
    nose_butt = final_df[final_df['keypoint']!='maze_corner_tl']
    nose_butt = nose_butt[nose_butt['keypoint']!='maze_corner_tr']
    nose_butt = nose_butt[nose_butt['keypoint']!='maze_corner_br']
    nose_butt = nose_butt[nose_butt['keypoint']!='maze_corner_bl']
    return nose_butt


def maze_corners_extract(final_df):
    maze_corners = final_df[final_df['keypoint']!='nose']
    maze_corners = maze_corners[maze_corners['keypoint']!='butt']
    return maze_corners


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
        pck = get_pck(gt_body_lengths, pred_error_distance, threshold, num_keypoints)
        pck_values.append(pck)
    return pck_values



def compute_pck_for_kpt_distance(pixel_distances, pred_error_distance, num_keypoints, ones):
    """
    Compute pck for a range of keypoint distances (10 to 100 pixels).

    This will be used to plot the pcks across a range.
    Args:
        pixel_distances: Options of how far of a pixel distance is the threshold for a "hit"
        pred_error_distance: This is the pixel error distance that was calculated for one of the prediction models
        num_keypoints: The number of keypoints (will probabaly be 2, 4, or 6)
        ones: just filled in 1s for the multiplier of the threshold

    Returns:
        pck_values: list of pck values for all pixel distances
    """
    pck_values = []
    for pixel_distance in pixel_distances:
        pck = get_pck(ones, pred_error_distance, pixel_distance, num_keypoints)
        pck_values.append(pck)
    return pck_values


