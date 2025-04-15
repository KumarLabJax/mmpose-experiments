import pandas as pd
import scipy
import numpy as np


def read_in_data(input_file):
    data = pd.read_csv(input_file)
    final_data = data.sort_values(by=['frame', 'keypoint'], ascending=[True, True])
    return final_data


def filter_keypoints_topview(df):
    """
    Filter the DataFrame to include only specific keypoints: 'keypoint_0', 'keypoint_1', 'keypoint_2', and 'keypoint_13'.
    
    Args:
        df (pd.DataFrame): DataFrame containing keypoint data with columns 'keypoint', 'pos_x', and 'pos_y'.
        
    Returns:
        pd.DataFrame: Filtered DataFrame containing only the specified keypoints.
    """
    # Keep only the specified keypoints
    filtered_df = df[df['keypoint'].isin(['keypoint_0', 'keypoint_1', 'keypoint_2', 'keypoint_13'])]
    return filtered_df


def filter_keypoints_topview_nb(df):
    """
    Filter the DataFrame to include only specific keypoints: 'keypoint_0', and 'keypoint_13'.
    Args:
        df (pd.DataFrame): DataFrame containing keypoint data with columns 'keypoint', 'pos_x', and 'pos_y'.
    Returns:
        pd.DataFrame: Filtered DataFrame containing only the specified keypoints.
    """
    # Keep only the specified keypoints
    filtered_df = df[df['keypoint'].isin(['keypoint_0','keypoint_13'])]
    filtered_df_sorted = filtered_df.sort_values(by=['frame', 'keypoint', 'probability'], ascending=[True, True, False])
    final_filtered_df_sorted = filtered_df_sorted.drop_duplicates(subset=['frame', 'keypoint'], keep='first')
    return final_filtered_df_sorted


def filter_keypoints_ofa(df):
    """
    Filter the DataFrame to include only keypoints that are present in the ground truth.

    Args:
        df (pd.DataFrame): DataFrame containing keypoint data with columns 'keypoint', 'pos_x', and 'pos_y'.
        keypoints_of_interest (list or set): List or set of keypoints to keep.

    Returns:
        pd.DataFrame: Filtered DataFrame containing only the specified keypoints.
    """
    filtered_df = df[df['keypoint'].isin(['keypoint_0','keypoint_1', 'keypoint_2', 'keypoint_7', 'keypoint_19', 'keypoint_22', 'keypoint_8', 'keypoint_21', 'keypoint_24', 'keypoint_13', 'keypoint_16', 'keypoint_18'])]
    filtered_df_sorted = filtered_df.sort_values(by=['frame', 'keypoint', 'probability'], ascending=[True, True, False])
    final_filtered_df_sorted = filtered_df_sorted.drop_duplicates(subset=['frame', 'keypoint'], keep='first')
    return final_filtered_df_sorted


def rename_ofa_predictions(df, keypoint_rename_mapping):
    """
    Rename keypoints in the DataFrame according to the specified mapping.

    Args:
        df (pd.DataFrame): DataFrame containing keypoint data with columns 'keypoint', 'pos_x', and 'pos_y'.

    Returns:
        pd.DataFrame: DataFrame with keypoints renamed according to the mapping.
    """
    # Ensure 'keypoint' column is in the DataFrame
    if 'keypoint' not in df.columns:
        raise ValueError("The DataFrame must contain a 'keypoint' column.")
    
    # Rename the keypoints according to the mapping
    df['keypoint'] = df['keypoint'].map(keypoint_rename_mapping).fillna(df['keypoint'])
    filtered_df_sorted = df.sort_values(by=['frame', 'keypoint', 'probability'], ascending=[True, True, False])
    return filtered_df_sorted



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



# def fill_empty_bu_dekr_ofa_kpts(keypoint_df, keypoint_name):
#     """
#     Fills missing keypoints in a DataFrame with NaNs for a specified range of frame numbers.
#     This function ensures that every frame in the specified range has a corresponding keypoint entry.
#     If a keypoint is missing for a particular frame, the function fills it with NaNs and appropriate
#     default values.

#     Args:
#         keypoint_df (pd.DataFrame): DataFrame containing keypoint data for specific frames.
#                                     Must include 'frame' and 'probability' columns.
#         keypoint_name (str): The name of the keypoint to be filled in missing frames.

#     Returns:
#         pd.DataFrame: A DataFrame with missing frames filled with NaNs and appropriate default values.
#                       The DataFrame will have columns 'frame', 'keypoint', 'probability', 'pos_x', 'pos_y', and 'model'.
#     """
#     # Extract the numeric part of the 'frame' column to create 'frame_num'
#     keypoint_df['frame_num'] = keypoint_df['frame'].str.extract(r'(\d+)').astype(int)
#     # Get the range of frame numbers from min to max
#     all_frames = range(keypoint_df['frame_num'].min(), keypoint_df['frame_num'].max() + 1)
#     # Create a DataFrame with all possible frame numbers
#     all_frames_df = pd.DataFrame({'frame_num': all_frames})
#     # Merge the existing dataframe with the one containing all frames
#     # Fill missing values with appropriate defaults
#     merged_df = pd.merge(all_frames_df, keypoint_df, on='frame_num', how='left')
#     # Fill NaN values in 'frame', 'keypoint', 'probability', 'pos_x', 'pos_y', and 'model' columns
#     merged_df['frame'] = merged_df['frame'].fillna('frame' + merged_df['frame_num'].astype(str).str.zfill(3))
#     merged_df['keypoint'] = merged_df['keypoint'].fillna(keypoint_name)
#     merged_df['probability'] = merged_df['probability'].fillna(np.nan)
#     merged_df['pos_x'] = merged_df['pos_x'].fillna(np.nan)
#     merged_df['pos_y'] = merged_df['pos_y'].fillna(np.nan)
#     merged_df['model'] = merged_df['model'].fillna('bu_dekr')
#     # Drop the 'frame_num' column as it's no longer needed
#     final_df = merged_df.drop(columns=['frame_num'])
#     return final_df


# def fill_empty_ofa_kpts(keypoint_df, keypoint_name):
#     filled_df = fill_empty_bu_dekr_ofa_kpts(keypoint_df, 'your_keypoint_name')
#     nose = fill_empty_dlc_kpts(dlc_nose, 'nose')
#     butt = fill_empty_dlc_kpts(dlc_butt, 'butt')
#     tl = fill_empty_dlc_kpts(dlc_tl, 'maze_corner_tl')
#     tr = fill_empty_dlc_kpts(dlc_tr, 'maze_corner_tr')
#     br = fill_empty_dlc_kpts(dlc_br, 'maze_corner_br')
#     bl = fill_empty_dlc_kpts(dlc_bl, 'maze_corner_bl')
#     full_dlc_df = pd.concat([nose,butt,tl,tr,br,bl])
#     final_dlc = full_dlc_df.sort_values(by=['frame', 'keypoint'], ascending=[True, False])
#     return final_dlc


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



def get_gt_body_lengths_topview(gt_data):
    """
    Calculate the Euclidean distance between 'keypoint_0' (nose) and 'keypoint_13' (butt) for each frame.

    This function computes the body lengths by calculating the Euclidean distance 
    between the 'keypoint_0' (nose) and 'keypoint_13' (butt) keypoints in the ground truth data for each frame. 
    The ground truth data should be a pandas DataFrame with the columns 'keypoint', 'pos_x', and 'pos_y'.
    Args:
        gt_data (pd.DataFrame): df containing ground truth keypoint data. 
                                It must include columns 'keypoint', 'pos_x', and 'pos_y'.
                                The 'keypoint' column should have entries for 'keypoint_0' and 'keypoint_13'.
    Returns:
        np.ndarray: An array of Euclidean distances representing the body lengths between 'keypoint_0' and 'keypoint_13' for each frame.
    """
    gt_nose = gt_data[gt_data['keypoint'] == 'keypoint_0']
    gt_butt = gt_data[gt_data['keypoint'] == 'keypoint_13']
    # Ensure the frames match for both keypoints
    gt_nose_x = gt_nose['pos_x']
    gt_nose_y = gt_nose['pos_y']
    gt_butt_x = gt_butt['pos_x']
    gt_butt_y = gt_butt['pos_y']
    # Stack the coordinates together for a distance calculation
    gt_nose_array = np.stack((gt_nose_x, gt_nose_y), axis=-1)
    gt_butt_array = np.stack((gt_butt_x, gt_butt_y), axis=-1)
    # Calculate the Euclidean distance between nose and butt for each frame
    gt_body_length = np.linalg.norm(gt_nose_array - gt_butt_array, axis=1)
    return gt_body_length


def get_gt_body_lengths_ofa(gt_data):
    """
    Calculate the Euclidean distance between 'keypoint_0' (nose) and 'keypoint_13' (butt) for each frame.

    This function computes the body lengths by calculating the Euclidean distance 
    between the 'keypoint_0' (nose) and 'keypoint_13' (butt) keypoints in the ground truth data for each frame. 
    The ground truth data should be a pandas DataFrame with the columns 'keypoint', 'pos_x', and 'pos_y'.
    Args:
        gt_data (pd.DataFrame): df containing ground truth keypoint data. 
                                It must include columns 'keypoint', 'pos_x', and 'pos_y'.
                                The 'keypoint' column should have entries for 'keypoint_0' and 'keypoint_13'.
    Returns:
        np.ndarray: An array of Euclidean distances representing the body lengths between 'keypoint_0' and 'keypoint_13' for each frame.
    """
    gt_nose = gt_data[gt_data['keypoint'] == 'keypoint_0']
    gt_butt = gt_data[gt_data['keypoint'] == 'keypoint_9']
    # Ensure the frames match for both keypoints
    gt_nose_x = gt_nose['pos_x']
    gt_nose_y = gt_nose['pos_y']
    gt_butt_x = gt_butt['pos_x']
    gt_butt_y = gt_butt['pos_y']
    # Stack the coordinates together for a distance calculation
    gt_nose_array = np.stack((gt_nose_x, gt_nose_y), axis=-1)
    gt_butt_array = np.stack((gt_butt_x, gt_butt_y), axis=-1)
    # Calculate the Euclidean distance between nose and butt for each frame
    gt_body_length = np.linalg.norm(gt_nose_array - gt_butt_array, axis=1)
    return gt_body_length


def get_pck(norm_factors, pred_error_distance, threshold, num_keypoints, use_absolute_threshold=False):
    """Calculates PCK, handling NaN errors as incorrect and supporting relative/absolute thresholds.

    The Percentage of Correct Keypoints (PCK) is calculated based on whether the
    prediction error for a keypoint falls below a specified threshold. The threshold
    can be relative (normalized by a factor like body length) or absolute (pixel distance).
    Missing predictions (represented by NaN in `pred_error_distance`) are counted as incorrect.

    Args:
        norm_factors (np.ndarray): Array of normalization factors (e.g., body lengths
            per frame OR an array of 1s for absolute thresholds). The length
            should correspond to the number of instances (e.g., frames).
            NaN values in this array cause corresponding GT keypoints to be ignored.
        pred_error_distance (np.ndarray): Array of pixel errors, corresponding 1:1
            with the ground truth keypoints being evaluated. NaNs indicate misses.
            The length must be `len(norm_factors[~np.isnan(norm_factors)]) * num_keypoints`.
        threshold (float): The threshold value (percentage for relative,
            pixels for absolute).
        num_keypoints (int): Number of keypoints per normalization instance
            (e.g., 2 for nose-butt relative to body length).
        use_absolute_threshold (bool): If True, `threshold` is treated as an absolute
            pixel distance, and `norm_factors` should ideally be an array of 1s.
            If False (default), `threshold` is relative and multiplied by `norm_factors`.

    Returns:
        float | np.nan: Percentage of Correct Keypoints (0.0 to 1.0). Returns np.nan
            if calculation is impossible due to missing valid normalization factors
            or length mismatches.
    """
    norm_factors = np.asarray(norm_factors)
    pred_error_distance = np.asarray(pred_error_distance)

    # Determine the set of GT keypoints to evaluate based on valid normalization factors
    valid_norm_indices = ~np.isnan(norm_factors)
    if not np.any(valid_norm_indices):
        print("Warning: No valid normalization factors (body lengths or ones) found for PCK.")
        return np.nan

    # Expand valid_norm_indices to match the keypoint level
    gt_indices_to_consider = np.repeat(valid_norm_indices, num_keypoints)

    # Total number of GT keypoints that *should* be evaluated (denominator)
    total_gt_keypoints = np.sum(gt_indices_to_consider)

    if total_gt_keypoints == 0:
         return np.nan # No keypoints to evaluate

    # Check if the provided errors match the expected number of GT keypoints
    # This check assumes pred_error_distance was already generated based *only* on the GT keypoints
    # that have valid normalization factors. The upstream function MUST ensure this alignment.
    if len(pred_error_distance) != total_gt_keypoints:
         print(f"Warning: Length mismatch in get_pck. Expected pred_error_distance length {total_gt_keypoints} (based on valid norm factors), got {len(pred_error_distance)}. PCK will be inaccurate.")
         # Cannot reliably calculate PCK if alignment is wrong.
         return np.nan

    # Repeat the *valid* normalization factors for threshold calculation
    repeated_valid_norm_factors = np.repeat(norm_factors[valid_norm_indices], num_keypoints)

    correct = 0
    for i in range(total_gt_keypoints):
        error = pred_error_distance[i]
        # Incorrect if error is NaN
        if np.isnan(error):
            continue # Does not increment correct count

        # Determine the actual threshold distance for this specific keypoint
        if use_absolute_threshold:
            threshold_dist = threshold
        else:
            threshold_dist = repeated_valid_norm_factors[i] * threshold

        # Correct if error is within threshold
        if error <= threshold_dist:
            correct += 1

    pck = correct / total_gt_keypoints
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
    """Computes PCK for a range of relative thresholds, penalizing misses.

    This function iterates through different relative threshold values and calculates
    PCK using the `get_pck` function. It assumes `pred_error_distance` contains
    NaNs for missing keypoint predictions.

    Args:
        gt_body_lengths (np.ndarray): Array of body lengths per frame. NaNs will cause
            corresponding frames/keypoints to be excluded from PCK calculation base.
        pred_error_distance (np.ndarray): Array of pixel errors corresponding 1:1
            to the ground truth keypoints being evaluated. NaNs indicate misses
            and count as incorrect within the `get_pck` calculation.
        num_keypoints (int): Number of keypoints per frame (used for repeating norms).
        thresholds (list | np.ndarray): A list or array of relative threshold values
            (e.g., [0.1, 0.2, ..., 1.0]).

    Returns:
        list[float | np.nan]: A list containing the calculated PCK value for each
            threshold. Contains np.nan if calculation fails for a threshold.
    """
    pck_values = []
    # The core logic is now within get_pck. This function just calls it iteratively.
    # Upstream function (calculate_all_metrics) must ensure alignment and NaN insertion.
    for threshold in thresholds:
        pck = get_pck(gt_body_lengths, pred_error_distance, threshold, num_keypoints, use_absolute_threshold=False)
        pck_values.append(pck)
    return pck_values


def compute_pck_for_kpt_distance(pred_error_distance, num_keypoints, pixel_distances):
    """Computes PCK for a range of absolute pixel distances, penalizing misses.

    This function iterates through different absolute pixel distance thresholds
    and calculates PCK using the `get_pck` function with an absolute threshold setting.
    It assumes `pred_error_distance` contains NaNs for missing keypoint predictions.

    Args:
        pred_error_distance (np.ndarray): Array of pixel errors corresponding 1:1
            to the ground truth keypoints being evaluated. NaNs indicate misses
            and count as incorrect within the `get_pck` calculation.
        num_keypoints (int): Number of keypoints per instance (e.g., frame).
        pixel_distances (list | np.ndarray): A list or array of absolute pixel
            distance thresholds (e.g., [10, 20, ..., 100]).

    Returns:
        list[float | np.nan]: A list containing the calculated PCK value for each
            pixel distance threshold. Contains np.nan if calculation fails.
    """
    pck_values = []
    # Determine number of GT instances based on expected length
    total_gt_keypoints = len(pred_error_distance)
    if total_gt_keypoints % num_keypoints != 0:
        print(f"Warning: Length of errors {total_gt_keypoints} not divisible by num_keypoints {num_keypoints} in compute_pck_for_kpt_distance. Results may be inaccurate.")
        # Decide how to handle: return NaNs, or proceed with floor?
        # Let's return NaNs as the input is malformed relative to expectations.
        return [np.nan] * len(pixel_distances)
        # num_gt_instances = total_gt_keypoints // num_keypoints
    else:
         num_gt_instances = total_gt_keypoints // num_keypoints

    if num_gt_instances == 0:
        return [np.nan] * len(pixel_distances)

    # Create the 'ones' array for absolute thresholding normalization factor
    ones_for_calc = np.ones(num_gt_instances)

    for pixel_distance in pixel_distances:
        pck = get_pck(ones_for_calc, pred_error_distance, pixel_distance, num_keypoints, use_absolute_threshold=True)
        pck_values.append(pck)
    return pck_values



def update_frame_names(model_data):
    # Extract the unique frames from the DataFrame in order
    unique_frames = model_data['frame'].unique()
    # Create a dictionary to map old frame names to new frame names in the desired format
    frame_mapping = {old_frame: f'frame{str(i).zfill(3)}' for i, old_frame in enumerate(unique_frames)}
    # Replace the frame column with the new names
    model_data['frame'] = model_data['frame'].map(frame_mapping)
    return model_data


def calculate_rmse(gt_data, model_data):
    """
    Calculate the RMSE between ground truth and model predictions.
    Args:
        gt_data (pd.DataFrame): DataFrame containing ground truth keypoint data.
        model_data (pd.DataFrame): DataFrame containing model keypoint data.
    Returns:
        pd.DataFrame: DataFrame with RMSE values for each keypoint.
    """
    # Ensure keypoints are filtered and cleaned
    # Merge ground truth and model data on frame_id and keypoint
    merged_data = pd.merge(gt_data, model_data, on=['frame', 'keypoint'], suffixes=('_gt', '_model'))
    # Calculate the squared errors
    squared_errors = (merged_data['pos_x_gt'] - merged_data['pos_x_model']) ** 2 + \
                     (merged_data['pos_y_gt'] - merged_data['pos_y_model']) ** 2
    # Calculate RMSE for each keypoint
    rmse = np.sqrt(squared_errors.groupby(merged_data['keypoint']).mean())
    average_rmse = rmse.mean()
    return average_rmse



def reformat_model_data(model_data, gt_data):
    """
    Reformat the model data to match the ground truth data format.
    Args:
        model_data (pd.DataFrame): DataFrame containing model keypoint data.
        gt_data (pd.DataFrame): DataFrame containing ground truth keypoint data.
    Returns:
        pd.DataFrame: Reformatted model data.
    """
    # Reformat frame numbers
    model_data['frame'] = model_data['frame'].apply(lambda x: f"frame{x:03d}")
    # Reformat keypoints to match the GT keypoints
    keypoint_mapping = {
        'keypoint_0': 'nose',
        'keypoint_13': 'butt'
        # Add other keypoint mappings as needed
    }
    model_data['keypoint'] = model_data['keypoint'].map(keypoint_mapping)
    # Ensure the keypoint column only contains keypoints present in the ground truth
    valid_keypoints = gt_data['keypoint'].unique()
    model_data = model_data[model_data['keypoint'].isin(valid_keypoints)]
    # Sort and reset index for consistency
    model_data = model_data.sort_values(by=['frame', 'keypoint']).reset_index(drop=True)
    return model_data


def calculate_all_metrics(gt_data, model_data_dict, model_configs, pck_thresholds, pixel_thresholds):
    """Calculates PCK (penalizing misses), RMSE, and gathers speed for multiple models.

    This function orchestrates the comparison between ground truth data and multiple
    model predictions. It calculates:
    1. Relative PCK (normalized by body length) for nose-butt keypoints.
    2. Absolute PCK (pixel distance) for nose-butt keypoints.
    3. Absolute PCK (pixel distance) for maze corner keypoints (excluding SLEAP).
    4. Average RMSE across all keypoints.

    PCK calculations use left merges to ensure all ground truth keypoints are
    considered, and NaNs are inserted for missing predictions, which are then
    penalized by the underlying `get_pck` function.

    Args:
        gt_data (pd.DataFrame): DataFrame containing the ground truth keypoint data.
            Must include columns 'frame', 'keypoint', 'pos_x', 'pos_y'.
        model_data_dict (dict[str, pd.DataFrame]): Dictionary mapping model names
            (str) to their corresponding prediction DataFrames.
        model_configs (list[dict]): List of model configuration dictionaries,
            each containing at least 'name' (str) and 'speed' (float).
        pck_thresholds (np.ndarray): Array of relative PCK thresholds (body length %).
        pixel_thresholds (np.ndarray): Array of absolute PCK thresholds (pixels).

    Returns:
        tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
            A tuple containing four pandas DataFrames:
            - pck_df: Relative PCK results (body length %) for nose-butt.
            - pixel_df: Absolute PCK results (pixel distance) for nose-butt.
            - pixel_mc_df: Absolute PCK results (pixel distance) for maze corners.
            - rmse_df: Average RMSE and speed per model.
            DataFrames contain columns like 'Model', 'Threshold', 'PCK', 'Average RMSE',
            'Speed'. Rows with NaN PCK/RMSE values are dropped.
    """
    results_pck = []
    results_pixel = []
    results_mc_pixel = []
    results_rmse = []

    # Pre-calculate GT components
    try:
        gt_nose_butt = nose_butt_extract(gt_data)
        gt_maze_corners = maze_corners_extract(gt_data)
        # Use the appropriate body length function (assuming standard 'nose'/'butt')
        # Get body lengths mapped to frames for easier lookup later
        gt_nb_frames = gt_nose_butt[['frame']].drop_duplicates()
        body_lengths_raw = get_gt_body_lengths(gt_data)
        if len(gt_nb_frames) == len(body_lengths_raw):
            frame_to_length_map = pd.Series(body_lengths_raw, index=gt_nb_frames['frame']).dropna()
        else:
            print("Warning: Mismatch between number of frames in gt_nose_butt and calculated body_lengths. Body length PCK might be inaccurate.")
            # Attempt to create map anyway, might have NaNs or incorrect mapping
            frame_to_length_map = pd.Series(body_lengths_raw, index=gt_nb_frames['frame'] if len(gt_nb_frames) == len(body_lengths_raw) else None).dropna()

        if frame_to_length_map.empty:
             print("Warning: No valid frame-to-body length mapping created. Body length PCK will be skipped.")
             body_lengths_valid = False
        else:
             body_lengths_valid = True

        # Count total GT keypoints for denominators
        total_gt_nb_keypoints = len(gt_nose_butt)
        total_gt_mc_keypoints = len(gt_maze_corners)

    except KeyError as e:
         print(f"Error processing ground truth data: Missing expected keypoint column {e}. Cannot calculate metrics.")
         return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    speed_map = {config['name']: config['speed'] for config in model_configs}

    for config in model_configs:
        model_name = config['name']
        if model_name not in model_data_dict:
            # Warning should have been printed during loading
            continue

        final_model = model_data_dict[model_name]
        required_cols = ['frame', 'keypoint', 'pos_x', 'pos_y']
        if not all(col in final_model.columns for col in required_cols):
             print(f"Warning: Model {model_name} data missing required columns ({required_cols}). Skipping metrics for this model.")
             continue
        if final_model.isnull().values.any():
             print(f"Warning: Model {model_name} data contains NaN values. Metrics might be affected or fail.")
             # Consider adding specific handling if NaNs are expected and need imputation/filtering


        # Initialize metrics for this model (in case of errors)
        rmse = np.nan
        nb_pcks = [np.nan] * len(pck_thresholds)
        nb_pck_pixel = [np.nan] * len(pixel_thresholds)
        mc_pck_pixel = [np.nan] * len(pixel_thresholds)

        try:
            # --- Nose-butt calculations ---
            nose_butt_pred = nose_butt_extract(final_model).copy()
            # Left merge to keep all GT rows, fill missing predictions with NaN
            aligned_nb = pd.merge(gt_nose_butt, nose_butt_pred, on=['frame', 'keypoint'], how='left', suffixes=('_gt', '_pred'))

            if not aligned_nb.empty:
                # Calculate errors, inserting NaN for missing predictions
                nb_error_list = []
                body_lengths_for_pck = [] # Need aligned body lengths
                valid_gt_indices_nb = [] # Track indices of GT points used in PCK calc

                # Prepare body lengths aligned with the *full* gt_nose_butt dataframe
                aligned_nb['body_length'] = aligned_nb['frame'].map(frame_to_length_map)

                for idx, row in aligned_nb.iterrows():
                    # Only consider points where GT body length is valid for relative PCK
                    if body_lengths_valid and not pd.isna(row['body_length']):
                         valid_gt_indices_nb.append(idx)
                         # Check if prediction exists and is valid
                         if pd.isna(row['pos_x_pred']) or pd.isna(row['pos_y_pred']):
                             nb_error_list.append(np.nan) # Missing prediction -> NaN error
                         else:
                             gt_pt = np.array([row['pos_x_gt'], row['pos_y_gt']])
                             pred_pt = np.array([row['pos_x_pred'], row['pos_y_pred']])
                             try:
                                 error = scipy.spatial.distance.euclidean(gt_pt, pred_pt)
                                 nb_error_list.append(error)
                             except ValueError:
                                 nb_error_list.append(np.nan) # Handle potential non-numeric data if any
                         body_lengths_for_pck.append(row['body_length'])

                nb_error_array = np.array(nb_error_list)
                body_lengths_array = np.array(body_lengths_for_pck)

                # Calculate PCK using the functions that now handle NaNs
                if body_lengths_valid and len(nb_error_array) > 0:
                    # We pass the body lengths corresponding *only* to the errors calculated
                    # The get_pck function handles the mapping via num_keypoints=2
                    # We need the per-frame body lengths repeated twice
                    frame_body_lengths = body_lengths_array[::2] # Get per-frame lengths
                    nb_pcks = compute_pck_for_thresholds(frame_body_lengths, nb_error_array, 2, pck_thresholds)
                else:
                     # Ensure nb_pcks is initialized if body lengths are invalid
                     nb_pcks = [np.nan] * len(pck_thresholds)
                     if not body_lengths_valid:
                           print(f"Skipping {model_name} NB PCK (body %) due to invalid GT body lengths.")
                     else:
                           print(f"Skipping {model_name} NB PCK (body %) due to zero valid GT points found after alignment.")


                # Pixel distance PCK (always uses 'ones' for norm factor)
                # Generate error list considering ALL GT points, insert NaN for misses
                nb_pixel_error_list = []
                for idx, row in aligned_nb.iterrows(): # Iterate over full left merge again
                     if pd.isna(row['pos_x_pred']) or pd.isna(row['pos_y_pred']):
                         nb_pixel_error_list.append(np.nan)
                     else:
                         gt_pt = np.array([row['pos_x_gt'], row['pos_y_gt']])
                         pred_pt = np.array([row['pos_x_pred'], row['pos_y_pred']])
                         try:
                              error = scipy.spatial.distance.euclidean(gt_pt, pred_pt)
                              nb_pixel_error_list.append(error)
                         except ValueError:
                              nb_pixel_error_list.append(np.nan)

                nb_pixel_error_array = np.array(nb_pixel_error_list)
                if len(nb_pixel_error_array) == total_gt_nb_keypoints:
                     nb_pck_pixel = compute_pck_for_kpt_distance(nb_pixel_error_array, 2, pixel_thresholds)
                else:
                     print(f"Warning: Length mismatch for {model_name} NB pixel PCK errors ({len(nb_pixel_error_array)}) vs GT ({total_gt_nb_keypoints}). Skipping.")
                     nb_pck_pixel = [np.nan] * len(pixel_thresholds)
            else:
                print(f"Warning: Left merge for {model_name} NB resulted in empty DataFrame. Skipping NB PCK.")
                # Initialize PCK results to NaN
                nb_pcks = [np.nan] * len(pck_thresholds)
                nb_pck_pixel = [np.nan] * len(pixel_thresholds)


            # --- Maze corner calculations ---
            if model_name == 'sleap':
                 print(f"Skipping Maze Corner PCK calculation for model '{model_name}'.")
                 mc_pck_pixel = [np.nan] * len(pixel_thresholds) # Ensure initialized
            else:
                maze_corners_pred = maze_corners_extract(final_model).copy()
                aligned_mc = pd.merge(gt_maze_corners, maze_corners_pred, on=['frame', 'keypoint'], how='left', suffixes=('_gt', '_pred'))

                if not aligned_mc.empty:
                    # Calculate errors, inserting NaN for missing predictions
                    mc_error_list = []
                    for idx, row in aligned_mc.iterrows():
                        if pd.isna(row['pos_x_pred']) or pd.isna(row['pos_y_pred']):
                             mc_error_list.append(np.nan)
                        else:
                             gt_pt = np.array([row['pos_x_gt'], row['pos_y_gt']])
                             pred_pt = np.array([row['pos_x_pred'], row['pos_y_pred']])
                             try:
                                 error = scipy.spatial.distance.euclidean(gt_pt, pred_pt)
                                 mc_error_list.append(error)
                             except ValueError:
                                 mc_error_list.append(np.nan)

                    mc_error_array = np.array(mc_error_list)

                    if len(mc_error_array) == total_gt_mc_keypoints:
                         mc_pck_pixel = compute_pck_for_kpt_distance(mc_error_array, 4, pixel_thresholds)
                    else:
                         print(f"Warning: Length mismatch for {model_name} MC pixel PCK errors ({len(mc_error_array)}) vs GT ({total_gt_mc_keypoints}). Skipping.")
                         mc_pck_pixel = [np.nan] * len(pixel_thresholds)
                else:
                    print(f"Warning: Left merge for {model_name} MC resulted in empty DataFrame. Skipping MC PCK.")
                    mc_pck_pixel = [np.nan] * len(pixel_thresholds)


            # --- RMSE calculation ---
            # calculate_rmse uses inner merge, so it only considers matching points
            rmse = calculate_rmse(gt_data, final_model)

        except Exception as e:
             print(f"Error calculating metrics for model {model_name}: {e}")
             # Metrics remain as initialized (NaN)

        # --- Append results ---
        results_rmse.append({'Model': model_name, 'Average RMSE': rmse, 'Speed': speed_map.get(model_name, np.nan)})
        for i, threshold in enumerate(pck_thresholds):
            results_pck.append({'Threshold': threshold, 'PCK': nb_pcks[i], 'Model': model_name})
        for i, pixel_distance in enumerate(pixel_thresholds):
            results_pixel.append({'Threshold': pixel_distance, 'PCK': nb_pck_pixel[i], 'Model': model_name})
            results_mc_pixel.append({'Threshold': pixel_distance, 'PCK': mc_pck_pixel[i], 'Model': model_name})

    # Create DataFrames and drop rows where calculations failed (resulted in NaN PCK/RMSE)
    pck_df = pd.DataFrame(results_pck).dropna(subset=['PCK'])
    pixel_df = pd.DataFrame(results_pixel).dropna(subset=['PCK'])
    pixel_mc_df = pd.DataFrame(results_mc_pixel).dropna(subset=['PCK'])
    rmse_df = pd.DataFrame(results_rmse) # Keep speed even if RMSE is NaN? Optional: .dropna(subset=['Average RMSE'])

    return pck_df, pixel_df, pixel_mc_df, rmse_df
