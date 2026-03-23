"""
Shared utility functions for the ground-truth evaluation pipeline.

Provides data loading, keypoint filtering, PCK and RMSE metric calculation,
and plotting helpers used by all compare-*.py scripts.
"""
import pandas as pd
import scipy
import numpy as np
import plotnine as p9
import os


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


def calculate_distance_between_keypoints(df, keypoint1_name, keypoint2_name):
    """Calculates the Euclidean distance between two specified keypoints for each frame.

    This function computes the distance by extracting the coordinates for the two
    specified keypoints for each frame present in the DataFrame.

    Args:
        df (pd.DataFrame): DataFrame containing keypoint data. Must include columns
            'frame', 'keypoint', 'pos_x', 'pos_y'.
        keypoint1_name (str): The name of the first keypoint (e.g., 'nose').
        keypoint2_name (str): The name of the second keypoint (e.g., 'butt').

    Returns:
        np.ndarray: An array of Euclidean distances between the specified keypoints
            for each frame where both keypoints are present.
            Returns an empty array if keypoints are missing or data is insufficient.

    Raises:
        ValueError: If the required columns are missing or if the specified
            keypoints are not found in the DataFrame.
    """
    required_cols = ['frame', 'keypoint', 'pos_x', 'pos_y']
    if not all(col in df.columns for col in required_cols):
        raise ValueError(f"DataFrame must contain columns: {required_cols}")

    kpt1_data = df[df['keypoint'] == keypoint1_name]
    kpt2_data = df[df['keypoint'] == keypoint2_name]

    if kpt1_data.empty or kpt2_data.empty:
        print(f"Warning: Could not find data for one or both keypoints: '{keypoint1_name}', '{keypoint2_name}'")
        # Depending on strictness, could raise ValueError or return empty array
        # Let's return empty for now, upstream logic should handle it.
        return np.array([])

    # Align frames - merge to ensure we only calculate for frames with *both* keypoints
    merged_kpts = pd.merge(kpt1_data, kpt2_data, on='frame', suffixes=('_1', '_2'), how='inner')

    if merged_kpts.empty:
        print(f"Warning: No common frames found for keypoints '{keypoint1_name}' and '{keypoint2_name}'")
        return np.array([])

    # Extract coordinates
    kpt1_x = merged_kpts['pos_x_1']
    kpt1_y = merged_kpts['pos_y_1']
    kpt2_x = merged_kpts['pos_x_2']
    kpt2_y = merged_kpts['pos_y_2']

    # Stack coordinates for distance calculation
    kpt1_array = np.stack((kpt1_x, kpt1_y), axis=-1)
    kpt2_array = np.stack((kpt2_x, kpt2_y), axis=-1)

    # Calculate Euclidean distance
    distances = np.linalg.norm(kpt1_array - kpt2_array, axis=1)

    # Return distances aligned with the frames in merged_kpts (useful for mapping)
    # Return a Series for easier mapping later if needed?
    # For now, returning array matches old functions.
    # Need to ensure the mapping in calculate_all_metrics uses the correct frames
    # return pd.Series(distances, index=merged_kpts['frame'])
    return distances


def get_pck(norm_factors, pred_error_distance, threshold, num_keypoints, use_absolute_threshold=False):
    """Calculates PCK, handling NaN errors as incorrect and supporting relative/absolute thresholds.

    The Percentage of Correct Keypoints (PCK) is calculated based on whether the
    prediction error for a keypoint falls within a certain threshold. This function
    handles both relative thresholds (normalized by a factor like body length)
    and absolute thresholds (pixel distance).

    Key assumptions:
    - `pred_error_distance` contains the pixel error for each keypoint, aligned
      with the ground truth. NaN values in this array represent missed detections
      and are treated as incorrect predictions.
    - `norm_factors` provides the normalization factor for *each instance* (e.g., frame).
      NaN values in `norm_factors` mean the corresponding instance (and its keypoints)
      cannot be evaluated for relative PCK and are excluded from the denominator.
    - For absolute PCK, `norm_factors` should be an array of 1s, and `use_absolute_threshold`
      must be True.

    Args:
        norm_factors (np.ndarray): Array of normalization factors (e.g., body lengths
            per frame OR an array of 1s for absolute thresholds). The length
            should correspond to the number of instances (e.g., frames).
            NaN values in this array cause corresponding GT keypoints to be ignored.
        pred_error_distance (np.ndarray): Array of pixel errors, corresponding 1:1
            with the ground truth keypoints being evaluated. NaNs indicate misses.
            The length must be `len(norm_factors[~np.isnan(norm_factors)]) * num_keypoints`
            if used correctly (i.e., errors only passed for valid norm factors).
        threshold (float): The threshold value (percentage for relative,
            pixels for absolute).
        num_keypoints (int): Number of keypoints per normalization instance
            (e.g., 12 for OFA relative to body length).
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
        # print("Warning: No valid normalization factors (body lengths or ones) found for PCK.")
        return np.nan

    # Expand valid_norm_indices to match the keypoint level
    # This determines which rows in the potential error array correspond to valid instances
    # Example: If norm_factors=[10, NaN, 20], num_keypoints=2
    # valid_norm_indices = [True, False, True]
    # gt_indices_to_consider = [True, True, False, False, True, True] <- This assumes error array *could* have length 6
    # However, the calling function *should* only pass errors for valid instances.
    # Let's re-evaluate this logic.

    # The length of pred_error_distance *must* match the number of keypoints belonging to *valid* instances.
    num_valid_instances = np.sum(valid_norm_indices)
    expected_error_len = num_valid_instances * num_keypoints

    if len(pred_error_distance) != expected_error_len:
        # print(f"Warning: Length mismatch for PCK. Errors provided: {len(pred_error_distance)}, Expected based on valid norms: {expected_error_len}.")
        # This indicates an issue in the calling function (e.g., compute_pck_for_thresholds)
        return np.nan

    # Total number of GT keypoints that *should* be evaluated (denominator for PCK)
    total_gt_keypoints_to_eval = expected_error_len

    if total_gt_keypoints_to_eval == 0:
        # print("Warning: Zero GT keypoints to evaluate for PCK after considering valid norms.")
        return np.nan # Or maybe 0.0 or 1.0 depending on definition? NaN seems safer.

    # Repeat the *valid* normalization factors for threshold calculation
    # Example: norm_factors=[10, NaN, 20] -> valid_norms = [10, 20]
    # repeated_valid_norm_factors = [10, 10, 20, 20] for num_keypoints=2
    repeated_valid_norm_factors = np.repeat(norm_factors[valid_norm_indices], num_keypoints)

    # Ensure lengths match after repeat
    if len(repeated_valid_norm_factors) != len(pred_error_distance):
        # print(f"Warning: Internal length mismatch in get_pck. Repeated norms: {len(repeated_valid_norm_factors)}, Errors: {len(pred_error_distance)}")
        return np.nan

    correct = 0
    # Iterate through the errors provided (which correspond to valid instances)
    for i in range(total_gt_keypoints_to_eval):
        error = pred_error_distance[i]

        # Incorrect if error is NaN (missed detection)
        if np.isnan(error):
            continue # Does not increment correct count

        # Determine the actual threshold distance for this specific keypoint
        if use_absolute_threshold:
            threshold_dist = threshold
        else:
            # Use the corresponding repeated normalization factor
            threshold_dist = repeated_valid_norm_factors[i] * threshold

        # Correct if error is within threshold
        if error <= threshold_dist:
            correct += 1

    # Calculate final PCK
    pck = correct / total_gt_keypoints_to_eval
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


def compute_pck_for_kpt_distance(pred_error_distance, num_keypoints, pixel_distances, ones=None):
    """Computes PCK for a range of absolute pixel distances, penalizing misses.

    This function iterates through different absolute pixel distance thresholds
    and calculates PCK using the `get_pck` function with an absolute threshold setting.
    It assumes `pred_error_distance` contains NaNs for missing keypoint predictions.

    Args:
        pred_error_distance (np.ndarray): Array of pixel errors, corresponding 1:1
            with the ground truth keypoints being evaluated. NaNs indicate misses
            and count as incorrect within the `get_pck` calculation.
        num_keypoints (int): Number of keypoints per instance (e.g., frame).
        pixel_distances (list | np.ndarray): A list or array of absolute pixel
            distance thresholds (e.g., [10, 20, ..., 100]).
        ones (np.ndarray, optional): Legacy argument, no longer used internally
            but kept for backward compatibility. Defaults to None.

    Returns:
        list[float | np.nan]: A list containing the calculated PCK value for each
            pixel distance threshold. Contains np.nan if calculation fails.
    """
    # NOTE: The 'ones' argument is ignored. The function calculates the required
    # normalization factor internally before calling get_pck.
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


def ensure_complete_data(model_df, gt_df, fill_value=np.nan):
    """Ensures model DataFrame has rows for all frame/keypoint pairs in the GT.

    Performs a right merge of the model data onto the GT data based on
    'frame' and 'keypoint', keeping all GT rows. Missing coordinate
    values in the model data (pos_x, pos_y, probability) are filled
    with the specified fill_value (defaulting to NaN).

    Args:
        model_df (pd.DataFrame): The model's prediction data.
            Must contain 'frame', 'keypoint', 'pos_x', 'pos_y'.
            Other columns like 'probability', 'model' might exist.
        gt_df (pd.DataFrame): The ground truth data, used as the reference
            for expected frame/keypoint pairs. Must contain 'frame', 'keypoint'.
        fill_value (any, optional): The value to use for filling missing
            coordinates and probability. Defaults to np.nan.

    Returns:
        pd.DataFrame: The model DataFrame expanded and filled to include all
            frame/keypoint pairs present in the ground truth.
    """
    # Identify essential columns from model_df (frame, keypoint + coordinates)
    # Keep track of other columns to preserve them if possible
    essential_cols = ['frame', 'keypoint', 'pos_x', 'pos_y']
    coord_cols = ['pos_x', 'pos_y']
    optional_cols = ['probability'] # Add others like 'model' if needed
    model_cols_to_use = essential_cols + [col for col in optional_cols if col in model_df.columns]

    # Select only necessary columns from GT for the merge template
    gt_template = gt_df[['frame', 'keypoint']].drop_duplicates()

    # Right merge: keep all frame/keypoint pairs from gt_template
    # Merge model data onto the template
    merged_df = pd.merge(
        gt_template,
        model_df[model_cols_to_use],
        on=['frame', 'keypoint'],
        how='left'
    )

    # Fill missing coordinate values
    fill_dict = {col: fill_value for col in coord_cols}
    if 'probability' in merged_df.columns:
        fill_dict['probability'] = fill_value # Or maybe 0?

    filled_df = merged_df.fillna(value=fill_dict)

    # Restore other columns if they existed in the original model_df
    # (e.g., 'model' name) - fill potentially with a default or model name
    if 'model' in model_df.columns:
        model_name_val = model_df['model'].iloc[0] if not model_df.empty else 'unknown'
        if 'model' not in filled_df.columns:
             filled_df['model'] = model_name_val # Add the column
        # Fill any NaNs potentially introduced by merge if 'model' wasn't a merge key
        filled_df['model'] = filled_df['model'].fillna(model_name_val)

    # Sort for consistency (optional but recommended)
    filled_df = filled_df.sort_values(by=['frame', 'keypoint']).reset_index(drop=True)

    return filled_df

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

        # Calculate body lengths using the new general function
        # Assuming standard 'nose'/'butt' for this specific GT dataset
        body_lengths_raw = calculate_distance_between_keypoints(gt_data, 'nose', 'butt')

        # Get unique frames from the GT relevant for body length calculation
        # Need frames where *both* nose and butt exist for the calculation above
        gt_kpt1 = gt_data[gt_data['keypoint'] == 'nose']
        gt_kpt2 = gt_data[gt_data['keypoint'] == 'butt']
        common_frames_df = pd.merge(gt_kpt1[['frame']], gt_kpt2[['frame']], on='frame', how='inner')
        gt_body_length_frames = common_frames_df['frame'].unique()

        # Create frame-to-length map using frames where length could be calculated
        if len(gt_body_length_frames) == len(body_lengths_raw):
            frame_to_length_map = pd.Series(body_lengths_raw, index=gt_body_length_frames).dropna()
        else:
            print("Warning: Mismatch between frames used for body length calculation and resulting lengths. Body length PCK might be inaccurate.")
            frame_to_length_map = pd.Series().dropna() # Create empty Series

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


# --- Function restored for backward compatibility ---
def calculate_pixel_error(gt_data, pred_data):
    """
    [Original] Calculating pixel error distances between the ground truth and prediction values per frame

    Note: This function assumes gt_data and pred_data have the same length and
          correspond row-by-row. It may fail if rows are missing in pred_data.
          Prefer using error calculation after merging data for robustness.

    Args:
        gt_data: pandas dataframe with the columns [frame, keypoint, probaility, pose_x, pos_y, model].
                frame is used to compare the correct frames to each other
        pred_data: pandas dataframe in the same format as the gt as input to compare between these
                prediction pixel locations vs. gt
    Returns:
        pixel_errors: A list of arrays that contain a cdist between every single keypoint per frame.
    """
    pixel_errors = []
    if len(gt_data) != len(pred_data):
        print(f"Warning (calculate_pixel_error): gt_data length ({len(gt_data)}) != pred_data length ({len(pred_data)}). Results may be inaccurate or cause errors.")
        # Decide how to proceed: error, partial calculation, return empty?
        # For now, attempt calculation up to the shorter length to mimic potential old behavior
        # but this is risky. A ValueError might be safer.
        # raise ValueError("Input DataFrames must have the same length for calculate_pixel_error")

    min_len = min(len(gt_data), len(pred_data))
    for i in range(min_len):
        try:
            gt_x, gt_y = gt_data.iloc[i]['pos_x'], gt_data.iloc[i]['pos_y']
            pred_x, pred_y = pred_data.iloc[i]['pos_x'], pred_data.iloc[i]['pos_y']
            # Check for NaN before creating arrays
            if pd.isna(gt_x) or pd.isna(gt_y) or pd.isna(pred_x) or pd.isna(pred_y):
                 pixel_errors.append(np.array([[np.nan]])) # Append NaN if any coordinate is NaN
                 continue
            ground_truth = np.array([[gt_x,gt_y]])
            prediction = np.array([[pred_x,pred_y]])
            error = scipy.spatial.distance.cdist(ground_truth,prediction)
            pixel_errors.append(error)
        except IndexError:
            # This might happen if lengths mismatch despite initial check
            print(f"Error (calculate_pixel_error): IndexError at index {i}. Check data alignment.")
            pixel_errors.append(np.array([[np.nan]]))
        except KeyError as e:
            print(f"Error (calculate_pixel_error): Missing column {e} at index {i}.")
            pixel_errors.append(np.array([[np.nan]]))

    # If gt_data was longer, append NaNs for the remaining entries
    # This aligns with potentially penalizing missing predictions if the caller assumes full length
    for _ in range(min_len, len(gt_data)):
        pixel_errors.append(np.array([[np.nan]]))

    return pixel_errors
# --- End restored function ---

def save_plot(plot, output_dir, filename, **kwargs):
    """Saves a plotnine plot object to a file, creating the directory if needed.

    Args:
        plot (p9.ggplot): The plotnine ggplot object to save.
        output_dir (str): The directory path where the plot should be saved.
        filename (str): The name for the output plot file (e.g., 'my_plot.png').
        **kwargs: Additional keyword arguments passed to plot.save().
    """
    try:
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            print(f"Created output directory: {output_dir}")
        filepath = os.path.join(output_dir, filename)
        plot.save(filepath, **kwargs)
        print(f"Plot saved to {filepath}")
    except Exception as e:
        print(f"Error saving plot {filename}: {e}")

def load_all_models(configs, base_dir):
    """Loads data for all models specified in the configuration list.

    Args:
        configs (list[dict]): A list of dictionaries, where each dictionary
            defines a model and contains keys: 'name' (str), 'file' (str),
            'loader' (callable).
        base_dir (str): The base directory where model data files are located.

    Returns:
        dict[str, pd.DataFrame]: A dictionary mapping model names (str) to their
            raw loaded pandas DataFrames. Models that failed to load are omitted.
    """
    all_models_data = {}
    for config in configs:
        model_name = config['name']
        file_path = os.path.join(base_dir, config['file'])
        # Check if loader function is provided in config
        if 'loader' not in config or not callable(config['loader']):
            print(f"Warning: No valid loader function specified for model {model_name}. Skipping.")
            continue
        loader_func = config['loader']
        try:
            all_models_data[model_name] = loader_func(file_path)
            print(f"Loaded data for {model_name} from {file_path}")
        except FileNotFoundError:
            print(f"Error: File not found for model {model_name} at {file_path}. Skipping.")
        except Exception as e:
            print(f"Error loading data for model {model_name}: {e}. Skipping.")
    return all_models_data

def process_bu_dekr_data(df_raw, final_gt):
    """Process bu_dekr model data with specialized handling for its unique keypoint structure.
    
    This function performs keypoint-by-keypoint processing to handle the bu_dekr model's 
    predictions correctly. It applies filtering, renaming, and fills in missing frames 
    for each keypoint separately, then combines them.
    
    Args:
        df_raw (pd.DataFrame): Raw bu_dekr prediction data with columns 'frame', 'keypoint', 
                              'probability', 'pos_x', 'pos_y', and 'model'.
        final_gt (pd.DataFrame): Ground truth data with the expected structure.
        
    Returns:
        pd.DataFrame: Processed and completed bu_dekr data ready for metrics calculation.
    """
    from models_utils import filter_keypoints_ofa, rename_ofa_predictions, ensure_complete_data
    
    print(f"Using specialized processing for bu_dekr...")
    print(f"Raw shape: {df_raw.shape} rows")
    
    # 1. First, filter and rename keypoints
    # We need to know what keypoint mapping to use
    KEYPOINT_RENAME_MAPPING_OFA = {
        'keypoint_0': 'keypoint_0',  # No change
        'keypoint_1': 'keypoint_1',  # No change
        'keypoint_2': 'keypoint_2',  # No change
        'keypoint_7': 'keypoint_3',
        'keypoint_19': 'keypoint_4',
        'keypoint_22': 'keypoint_5', 
        'keypoint_8': 'keypoint_6',
        'keypoint_21': 'keypoint_7',
        'keypoint_24': 'keypoint_8',
        'keypoint_13': 'keypoint_9',
        'keypoint_16': 'keypoint_10',
        'keypoint_18': 'keypoint_11'
    }
    
    filtered_df = filter_keypoints_ofa(df_raw)
    renamed_df = rename_ofa_predictions(filtered_df, KEYPOINT_RENAME_MAPPING_OFA)
    print(f"After filtering and renaming: {renamed_df.shape} rows")
    
    # 2. BEFORE frame standardization, split by keypoint and fill missing frames
    unique_keypoints = renamed_df['keypoint'].unique()
    print(f"Processing each keypoint separately. Found {len(unique_keypoints)} unique keypoints.")
    
    # Initialize empty list to store processed keypoint dataframes
    keypoint_filled_dfs = []
    
    # Process each keypoint separately
    for keypoint_name in unique_keypoints:
        # Get data for just this keypoint
        keypoint_df = renamed_df[renamed_df['keypoint'] == keypoint_name].copy()
        
        if len(keypoint_df) == 0:
            continue
        
        print(f"Processing keypoint: {keypoint_name} with {len(keypoint_df)} rows")
        
        # Implement the logic of fill_empty_bu_dekr_ofa_kpts directly
        # Extract frame numbers for consistent numbering
        keypoint_df['frame_num'] = keypoint_df['frame'].str.extract(r'frame(\d+)').astype(int)
        
        # Get the range of frame numbers from min to max within this keypoint data
        if len(keypoint_df) > 0:
            min_frame = keypoint_df['frame_num'].min()
            max_frame = keypoint_df['frame_num'].max()
            
            # Create range of all frame numbers this keypoint should have
            all_frames = range(min_frame, max_frame + 1)
            all_frames_df = pd.DataFrame({'frame_num': all_frames})
            
            # Merge to get a row for every frame, filling gaps with NaNs
            merged_df = pd.merge(all_frames_df, keypoint_df, on='frame_num', how='left')
            
            # Fill in frame names and keypoint names for missing entries
            merged_df['frame'] = merged_df['frame'].fillna('frame' + merged_df['frame_num'].astype(str).str.zfill(3))
            merged_df['keypoint'] = merged_df['keypoint'].fillna(keypoint_name)
            merged_df['model'] = merged_df['model'].fillna('bu_dekr')
            
            # Other columns remain NaN when missing
            filled_keypoint_df = merged_df.drop(columns=['frame_num'])
            
            # Add to our list
            keypoint_filled_dfs.append(filled_keypoint_df)
            
            print(f"  Expanded from {len(keypoint_df)} to {len(filled_keypoint_df)} rows")
    
    # 3. Combine all the filled keypoint dataframes
    if keypoint_filled_dfs:
        df_filled = pd.concat(keypoint_filled_dfs)
        print(f"After filling missing frames per keypoint: {df_filled.shape} rows")
    else:
        print("Warning: No keypoint data found after filling process.")
        df_filled = renamed_df.copy()
    
    # 4. Now standardize the frame names to match GT
    raw_frames = sorted(df_filled['frame'].unique())
    gt_frames = sorted(final_gt['frame'].unique())
    
    # Create frame mapping
    frame_mapping = dict(zip(raw_frames, gt_frames[:len(raw_frames)]))
    df_filled['frame'] = df_filled['frame'].map(frame_mapping)
    
    print(f"After frame mapping: {df_filled.shape} rows, {len(df_filled['frame'].unique())} unique frames")
    
    # 5. Finally apply ensure_complete_data
    df_complete = ensure_complete_data(df_filled, final_gt)
    print(f"After ensure_complete_data: {df_complete.shape} rows")
    
    return df_complete

def process_superanimals_data(df_raw, final_gt):
    """Process superanimals model data with specialized handling for its unique keypoint structure.
    
    This function skips keypoint renaming for superanimals data but standardizes frame names
    to match ground truth format.
    
    Args:
        df_raw (pd.DataFrame): Raw superanimals prediction data with columns 'frame', 'keypoint', 
                              'probability', 'pos_x', 'pos_y', and 'model'.
        final_gt (pd.DataFrame): Ground truth data with the expected structure.
        
    Returns:
        pd.DataFrame: Processed and completed superanimals data ready for metrics calculation.
    """
    from models_utils import ensure_complete_data
    
    print(f"Using specialized processing for superanimals...")
    
    # Skip filtering entirely for superanimals - assume its keypoints already match what we need
    print(f"Raw shape: {df_raw.shape} rows")
    
    # No need to rename keypoints for superanimals
    df_renamed = df_raw.copy()
    print(f"Keeping original keypoints for superanimals")
    
    # Apply frame standardization mapping (no skip)
    model_unique_frames_sorted = sorted(df_renamed['frame'].unique())
    gt_unique_frames_sorted = sorted(final_gt['frame'].unique())
    
    if len(model_unique_frames_sorted) == len(gt_unique_frames_sorted):
        print(f"Standardizing frames for superanimals...")
        frame_mapping = dict(zip(model_unique_frames_sorted, gt_unique_frames_sorted))
        df_renamed['frame'] = df_renamed['frame'].map(frame_mapping)
        df_renamed.dropna(subset=['frame'], inplace=True)
        print(f"After frame mapping: {df_renamed.shape} rows, {len(df_renamed['frame'].unique())} unique frames")
    else:
        print(f"Warning: Frame count mismatch for superanimals. Proceeding without mapping.")
    
    # We still need to use ensure_complete_data to handle the GT format
    df_complete = ensure_complete_data(df_renamed, final_gt)
    print(f"After ensure_complete_data: {df_complete.shape} rows")
    
    return df_complete

def process_topview_model(df_raw, final_gt):
    """Process topview model data for maze dataset comparison.
    
    This function processes data from topview-trained models used for maze dataset evaluation:
    1. Filters keypoints to only include nose and butt
    2. Reformats model data to match ground truth format
    
    Args:
        df_raw (pd.DataFrame): Raw model prediction data
        final_gt (pd.DataFrame): Ground truth data for reference
        
    Returns:
        pd.DataFrame: Processed model data aligned with ground truth
    """
    # Process the data
    try:
        # Filter to keep only nose and butt keypoints
        model_data = filter_keypoints_topview_nb(df_raw)
        
        # Match format with ground truth
        model_data = reformat_model_data(model_data, final_gt)
        
        return model_data
    except Exception as e:
        print(f"Error processing topview model: {e}")
        return pd.DataFrame()  # Return empty DataFrame on error


def calculate_metrics_for_model(gt_data, model_data, model_name, body_lengths, pck_thresholds, pixel_thresholds, num_keypoints=2):
    """Calculate PCK and RMSE metrics for a model's performance.
    
    Args:
        gt_data (pd.DataFrame): Ground truth data
        model_data (pd.DataFrame): Model prediction data
        model_name (str): Name of the model
        body_lengths (list): Body lengths for normalization
        pck_thresholds (list): Thresholds for relative PCK calculation
        pixel_thresholds (list): Thresholds for absolute PCK calculation
        num_keypoints (int): Number of keypoints per instance
        
    Returns:
        tuple: (pck_results, pixel_results, rmse_result)
            - pck_results: List of dicts with Threshold, PCK, and Model
            - pixel_results: List of dicts with Threshold, PCK, and Model
            - rmse_result: Dict with Model and Average RMSE
    """
    pck_results = []
    pixel_results = []
    
    try:
        # Calculate prediction errors (distances between GT and predictions)
        errors = calculate_pixel_error(gt_data, model_data)
        
        # Calculate PCK metrics
        pcks = compute_pck_for_thresholds(body_lengths, errors, num_keypoints, pck_thresholds)
        pck_pixel = compute_pck_for_kpt_distance(errors, num_keypoints, pixel_thresholds)
        
        # Calculate RMSE
        rmse = calculate_rmse(gt_data, model_data)
        rmse_result = {'Model': model_name, 'Average RMSE': rmse}
        
        # Format PCK results for plotting
        for i, threshold in enumerate(pck_thresholds):
            pck_results.append({'Threshold': threshold, 'PCK': pcks[i], 'Model': model_name})
            
        for i, pixel_distance in enumerate(pixel_thresholds):
            pixel_results.append({'Threshold': pixel_distance, 'PCK': pck_pixel[i], 'Model': model_name})
            
        return pck_results, pixel_results, rmse_result
    except Exception as e:
        print(f"Error calculating metrics for {model_name}: {e}")
        return [], [], {'Model': model_name, 'Average RMSE': np.nan}


def create_comparison_plots(pck_df, pixel_df, rmse_df, model_configs, output_dir, filename_prefix, plot_title_prefix, speed_pck_threshold=0.5, pck_y_limits=(0, 1.0)):
    """Creates and saves a standard set of comparison plots.

    Generates plots for:
    1. PCK vs. Body Length Threshold
    2. PCK vs. Pixel Distance Threshold
    3. Average RMSE per Model
    4. Speed vs. Accuracy (if speed data is available in rmse_df and pck_df)

    Args:
        pck_df (pd.DataFrame): DataFrame with relative PCK results (body length %).
            Requires columns: 'Threshold', 'PCK', 'Model'.
        pixel_df (pd.DataFrame): DataFrame with absolute PCK results (pixel distance).
            Requires columns: 'Threshold', 'PCK', 'Model'.
        rmse_df (pd.DataFrame): DataFrame with RMSE results.
            Requires columns: 'Model', 'Average RMSE'. Should also contain 'Speed' for speed plot.
        model_configs (list[dict]): List of model configurations, used for ordering models.
            Each dict should have at least a 'name' key.
        output_dir (str): Directory to save plots.
        filename_prefix (str): Prefix for output filenames (e.g., 'ofa').
        plot_title_prefix (str): Prefix for plot titles (e.g., 'OFA').
        speed_pck_threshold (float, optional): PCK threshold (% body length) to use for
            the speed vs. accuracy plot. Defaults to 0.5.
        pck_y_limits (tuple, optional): Y-axis limits for PCK plots. Defaults to (0, 1.0).

    Returns:
        dict: A dictionary containing the plotnine ggplot objects created,
              keyed by plot type ('pck_rel', 'pck_abs', 'rmse', 'speed_acc').
              Returns None for plots that couldn't be generated.
    """
    plots = {}
    model_order = [config['name'] for config in model_configs]

    # --- Helper to apply categorical order --- 
    def enforce_order(df, col='Model'):
        if df is not None and not df.empty and col in df.columns:
            if pd.api.types.is_categorical_dtype(df[col]):
                current_categories = df[col].cat.categories
                ordered_categories = [cat for cat in model_order if cat in current_categories]
                df[col] = df[col].cat.set_categories(ordered_categories, ordered=True)
            else:
                df[col] = pd.Categorical(df[col], categories=model_order, ordered=True)
            return df.sort_values(col)
        return df

    # --- Enforce Order --- 
    pck_df = enforce_order(pck_df)
    pixel_df = enforce_order(pixel_df)
    rmse_df = enforce_order(rmse_df)

    # --- 1. PCK vs. Body Length Threshold Plot --- 
    if pck_df is not None and not pck_df.empty:
        try:
            plots['pck_rel'] = (
                p9.ggplot(pck_df, p9.aes(x='Threshold', y='PCK', color='Model')) +
                p9.geom_line() +
                p9.geom_point() +
                p9.labs(x='Threshold (% Body Length)', y='PCK') +
                p9.ggtitle(f'{plot_title_prefix} PCK vs. Body Length Threshold') +
                p9.scale_y_continuous(limits=pck_y_limits) +
                p9.scale_color_brewer(type='qual', palette='Set1') +
                p9.theme_bw()
            )
            save_plot(plots['pck_rel'], output_dir, f'{filename_prefix}_pck_thresholds.png')
        except Exception as e:
            print(f"Error creating/saving {plot_title_prefix} Relative PCK plot: {e}")
            plots['pck_rel'] = None
    else:
        print(f"Skipping {plot_title_prefix} Relative PCK plot: No data.")
        plots['pck_rel'] = None

    # --- 2. PCK vs. Pixel Distance Plot --- 
    if pixel_df is not None and not pixel_df.empty:
        try:
            plots['pck_abs'] = (
                p9.ggplot(pixel_df, p9.aes(x='Threshold', y='PCK', color='Model')) +
                p9.geom_line() +
                p9.geom_point() +
                p9.labs(x='Threshold (pixels)', y='PCK') +
                p9.ggtitle(f'{plot_title_prefix} PCK vs. Pixel Distance') +
                p9.scale_y_continuous(limits=pck_y_limits) +
                p9.scale_color_brewer(type='qual', palette='Set1') +
                p9.theme_bw()
            )
            save_plot(plots['pck_abs'], output_dir, f'{filename_prefix}_pixel_threshold.png')
        except Exception as e:
            print(f"Error creating/saving {plot_title_prefix} Absolute PCK plot: {e}")
            plots['pck_abs'] = None
    else:
        print(f"Skipping {plot_title_prefix} Absolute PCK plot: No data.")
        plots['pck_abs'] = None

    # --- 3. RMSE Plot --- 
    if rmse_df is not None and not rmse_df.empty and 'Average RMSE' in rmse_df.columns:
        # Ensure RMSE is numeric and drop NaNs for plotting
        rmse_plot_df = rmse_df.copy()
        rmse_plot_df['Average RMSE'] = pd.to_numeric(rmse_plot_df['Average RMSE'], errors='coerce')
        rmse_plot_df = rmse_plot_df.dropna(subset=['Average RMSE'])
        
        if not rmse_plot_df.empty:
            try:
                plots['rmse'] = (
                    p9.ggplot(rmse_plot_df, p9.aes(x='Model', y='Average RMSE', color='Model')) +
                    p9.geom_point(size=3) + # Using points instead of bars
                    p9.labs(x='Model', y='Average RMSE (pixels)') +
                    p9.ggtitle(f'{plot_title_prefix} Average RMSE per Model') +
                    p9.scale_color_brewer(type='qual', palette='Set1') +
                    p9.theme_bw() +
                    p9.theme(axis_text_x=p9.element_text(angle=45, ha='right'))
                )
                save_plot(plots['rmse'], output_dir, f'{filename_prefix}_rmse_keypoints.png')
            except Exception as e:
                print(f"Error creating/saving {plot_title_prefix} RMSE plot: {e}")
                plots['rmse'] = None
        else:
             print(f"Skipping {plot_title_prefix} RMSE plot: No valid RMSE data after coercing/dropping NaNs.")
             plots['rmse'] = None
    else:
        print(f"Skipping {plot_title_prefix} RMSE plot: No data or 'Average RMSE' column missing.")
        plots['rmse'] = None

    # --- 4. Speed vs Accuracy Plot --- 
    # Requires pck_df, rmse_df, and 'Speed' column in rmse_df
    plots['speed_acc'] = None # Initialize
    if pck_df is not None and not pck_df.empty and rmse_df is not None and not rmse_df.empty and 'Speed' in rmse_df.columns:
        speed_plot_data = pck_df[pck_df['Threshold'] == speed_pck_threshold].copy()
        speed_map = rmse_df.set_index('Model')['Speed'].to_dict()
        speed_plot_data['Speed'] = speed_plot_data['Model'].map(speed_map)
        speed_plot_data.dropna(subset=['Speed', 'PCK'], inplace=True)

        # Ensure types are correct after potential manipulations
        if not speed_plot_data.empty:
            try:
                 speed_plot_data['Speed'] = speed_plot_data['Speed'].astype(float)
                 speed_plot_data['PCK'] = speed_plot_data['PCK'].astype(float)
            except ValueError as e:
                 print(f"Warning: Could not convert Speed or PCK to float for speed plot: {e}")
                 speed_plot_data = pd.DataFrame() # Empty df to skip plotting

        if not speed_plot_data.empty:
            try:
                plots['speed_acc'] = (
                    p9.ggplot(speed_plot_data, p9.aes(x='Speed', y='PCK', color='Model')) +
                    p9.geom_point(size=4) +
                    p9.scale_y_continuous(limits=pck_y_limits) +
                    p9.labs(x='Speed (fps)', y=f'PCK ({speed_pck_threshold * 100:.0f}% Body Length)') +
                    p9.ggtitle(f'{plot_title_prefix} Speed vs. Accuracy') +
                    p9.scale_color_brewer(type='qual', palette='Set1') +
                    p9.theme_bw()
                )
                save_plot(plots['speed_acc'], output_dir, f'{filename_prefix}_speed_accuracy.png')
            except Exception as e:
                print(f"Error creating or saving {plot_title_prefix} Speed vs Accuracy plot: {e}")
                plots['speed_acc'] = None
        else:
            print(f"Skipping {plot_title_prefix} Speed vs Accuracy plot: No models with valid speed and PCK data found at threshold {speed_pck_threshold}.")
    elif 'Speed' not in rmse_df.columns:
         print(f"Skipping {plot_title_prefix} Speed vs Accuracy plot: 'Speed' column not found in rmse_df.")
    else:
        print(f"Skipping {plot_title_prefix} Speed vs Accuracy plot: Missing PCK or RMSE data.")

    return plots
