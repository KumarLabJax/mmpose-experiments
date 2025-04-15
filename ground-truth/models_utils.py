import pandas as pd
import scipy
import numpy as np


def read_in_data(input_file):
    data = pd.read_csv(input_file)
    final_data = data.sort_values(by=['frame', 'keypoint'], ascending=[True, True])
    return final_data


def log_pck_values(results_pck, filename):
    """Logs the PCK values for all models at different thresholds into a CSV file."""
    df = pd.DataFrame(results_pck)
    df.to_csv(filename, index=False)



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



def fill_empty_bu_dekr_ofa_kpts(keypoint_df):
    """
    Fills missing keypoints in a DataFrame with NaNs for a specified range of frame numbers.
    This function ensures that every frame in the specified range has a corresponding keypoint entry.
    If a keypoint is missing for a particular frame, the function fills it with NaNs and appropriate
    default values for the 'probability', 'pos_x', and 'pos_y' columns.
    Parameters:
    keypoint_df (pandas.DataFrame): A DataFrame containing keypoint data for various frames,
                                     including 'frame', 'probability', 'pos_x', and 'pos_y'
                                     columns, with keypoint-specific entries.
    Returns:
    pandas.DataFrame: A DataFrame with filled NaN values for missing keypoints and the addition
                      of a 'model' column set to 'bu_dekr' for all rows.
    """
    temp_df = keypoint_df.pivot(index='frame',values=['probability','pos_x','pos_y'],columns='keypoint')
    temp_df.index = [int(x[-3:]) for x in temp_df.reset_index()['frame']]
    temp_df = temp_df.reindex(np.arange(1000))
    temp_df.index = [f"frame{str(i).zfill(3)}" for i in range(len(temp_df))]
    # Reset the index to include 'frame' as a column
    temp_df = temp_df.reset_index()
    temp_df = temp_df.rename(columns={"index": "frame"})
    # Flatten the multi-level column headers
    temp_df.columns = ["_".join(col).strip() if isinstance(col, tuple) else col for col in temp_df.columns]
    # Melt the DataFrame
    melted_df = temp_df.melt(id_vars=["frame_"], var_name="measure_keypoint", value_name="value")
    # Extract measure and keypoint
    melted_df[["measure", "keypoint"]] = melted_df["measure_keypoint"].str.extract(r"(.+?)_(keypoint_\d+)")
    # Rename 'frame_' back to 'frame'
    melted_df = melted_df.rename(columns={"frame_": "frame"})
    # Now pivot the DataFrame
    final_df = melted_df.pivot(index=["frame", "keypoint"], columns="measure", values="value").reset_index()
    # Flatten the column headers, if necessary
    final_df.columns.name = None  # Remove the column index name
    # Reorder the columns
    final_df = final_df[["frame", "keypoint", "probability", "pos_x", "pos_y"]]
    # Add the 'model' column with the value 'bu_dekr' for all rows
    final_df["model"] = "bu_dekr"
    # Now the DataFrame should have the desired columns and order
    final_df = final_df[["frame", "keypoint", "probability", "pos_x", "pos_y", "model"]]
    return final_df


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
    nose_butt = nose_butt.sort_values(['frame','keypoint'])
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
    Calculate the RMSE between ground truth and model predictions. If a prediction is missing (NaN), penalize that keypoint with an error of 400 pixels.
    Args:
        gt_data (pd.DataFrame): DataFrame containing ground truth keypoint data.
        model_data (pd.DataFrame): DataFrame containing model keypoint data.
    Returns:
        float: The average RMSE across keypoints.
    """
    # Use a left merge so that all ground truth keypoints are included,
    # even if the model didn't provide a prediction.
    merged_data = pd.merge(gt_data, model_data, on=['frame', 'keypoint'],
                           how='left', suffixes=('_gt', '_model'))
    # For each row, if a prediction is missing, assign a squared error of 400^2.
    def compute_sq_error(row):
        if pd.isna(row['pos_x_model']) or pd.isna(row['pos_y_model']):
            return 400**2
        else:
            return (row['pos_x_gt'] - row['pos_x_model'])**2 + \
                   (row['pos_y_gt'] - row['pos_y_model'])**2
    merged_data['squared_error'] = merged_data.apply(compute_sq_error, axis=1)
    # Compute RMSE for each keypoint
    rmse_per_keypoint = np.sqrt(merged_data.groupby('keypoint')['squared_error'].mean())
    # Average RMSE across all keypoints
    average_rmse = rmse_per_keypoint.mean()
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


# --- Functions added for gt-distribution.py script ---

def fill_empty_dlc_kpts_distribution(keypoint_df, keypoint_name):
    """
    Fills missing keypoints in a DataFrame with NaNs for a specified range of frame numbers.
    (Version used in gt-distribution.py)
    """
    # Check if DataFrame is empty
    if keypoint_df.empty:
        print(f"WARN: No data provided for keypoint {keypoint_name} in DLC, returning empty DataFrame.")
        # Define expected columns for an empty DataFrame return
        return pd.DataFrame(columns=['frame', 'keypoint', 'probability', 'pos_x', 'pos_y', 'model'])

    keypoint_df['frame_num'] = keypoint_df['frame'].str.extract(r'(\d+)').astype(int)
    # Get the range of frame numbers
    min_frame = keypoint_df['frame_num'].min()
    max_frame = keypoint_df['frame_num'].max()
    all_frames = range(min_frame, max_frame + 1)
    # Create a DataFrame with all possible frame numbers
    all_frames_df = pd.DataFrame({'frame_num': all_frames})
    # Merge the existing df with the df of all frame numbers
    merged_df = pd.merge(all_frames_df, keypoint_df, on='frame_num', how='left')
    # Fill missing values
    merged_df['frame'] = merged_df['frame'].fillna(merged_df['frame_num'].apply(lambda x: f'frame{str(x).zfill(3)}'))
    merged_df['keypoint'] = merged_df['keypoint'].fillna(keypoint_name)
    merged_df['model'] = merged_df['model'].fillna('dlc') # Assume model is dlc if missing
    # Fill NaN for numeric columns explicitly
    for col in ['probability', 'pos_x', 'pos_y']:
        if col not in merged_df.columns:
             merged_df[col] = np.nan # Add column if it doesn't exist
        else:
            merged_df[col] = merged_df[col].fillna(np.nan)
    final = merged_df.drop(columns=['frame_num'])
    # Ensure correct column order
    final = final[['frame', 'keypoint', 'probability', 'pos_x', 'pos_y', 'model']]
    return final

def read_in_dlc_nose_butt(dlc_filepath):
    """ 
    Reads and processes DLC data, handling duplicates and missing frames for ONLY nose/butt.
    (Version used in gt-distribution.py)
    """
    try:
        dlc_df = pd.read_csv(dlc_filepath)
    except Exception as e:
        print(f"   ERROR: Failed to read DLC file {dlc_filepath}: {e}")
        return pd.DataFrame() # Return empty if read fails

    if 'frame' not in dlc_df.columns or dlc_df.empty:
        print(f"   WARN: DLC file {dlc_filepath} is empty or missing 'frame' column.")
        return pd.DataFrame()

    # Filter only nose and butt early
    dlc_df = dlc_df[dlc_df['keypoint'].isin(['nose', 'butt'])]
    if dlc_df.empty:
        print(f"   WARN: No 'nose' or 'butt' keypoints found in DLC file {dlc_filepath}.")
        return pd.DataFrame()

    dlc_df['frame_num'] = dlc_df['frame'].str.extract(r'(\d+)').astype(int)
    dlc_sorted = dlc_df.sort_values(by=['frame_num', 'probability'], ascending=[True, False])

    # Drop duplicates keeping the highest probability for nose/butt
    dlc_nose = dlc_sorted[dlc_sorted['keypoint'] == 'nose'].drop_duplicates(subset='frame_num', keep='first')
    dlc_butt = dlc_sorted[dlc_sorted['keypoint'] == 'butt'].drop_duplicates(subset='frame_num', keep='first')

    # Fill missing frames using the specific version of the fill function
    nose_filled = fill_empty_dlc_kpts_distribution(dlc_nose, 'nose')
    butt_filled = fill_empty_dlc_kpts_distribution(dlc_butt, 'butt')

    # Combine and sort
    full_dlc_df = pd.concat([nose_filled, butt_filled], ignore_index=True)
    # Need frame_num again briefly for sorting if frames are non-sequential after filling
    if not full_dlc_df.empty:
         full_dlc_df['frame_num'] = full_dlc_df['frame'].str.extract(r'(\d+)').astype(int)
         final_dlc = full_dlc_df.sort_values(by=['frame_num', 'keypoint'], ascending=[True, True]).drop(columns=['frame_num'])
    else:
         final_dlc = full_dlc_df # Return empty df if still empty
    return final_dlc

def filter_for_nose_butt(final_df):
    """ 
    Extracts only nose and butt keypoints by explicit name and sorts. 
    (Version used in gt-distribution.py)
    """
    if 'keypoint' not in final_df.columns:
         print("WARN: 'keypoint' column not found for extract_nose_butt_explicitly. Returning original DataFrame.")
         return final_df
    nose_butt = final_df[final_df['keypoint'].isin(['nose', 'butt'])]
    nose_butt = nose_butt.sort_values(['frame','keypoint'])
    return nose_butt

# --- End of functions added for gt-distribution.py ---
