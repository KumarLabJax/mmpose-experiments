"""
Script used to compare mmpose models on the OFA dataset with ground truth.
Calculates PCK metrics and RMSE, handling OFA-specific keypoint filtering and renaming.
Requires all input CSV files to be in the common format from upstream scripts.
Produces comparison plots.
"""
import pandas as pd
import numpy as np
import scipy
import plotnine as p9
import os
import sys
# Import necessary functions from models_utils
from models_utils import (
    read_in_data,
    filter_keypoints_ofa,      # Specific OFA filter
    rename_ofa_predictions,  # Specific OFA renaming
    ensure_complete_data,    # <-- Import the new function
    calculate_distance_between_keypoints, # General distance function
    compute_pck_for_thresholds,    # PCK calculation (relative)
    compute_pck_for_kpt_distance,  # PCK calculation (absolute)
    calculate_rmse,
    # We might not need calculate_all_metrics if logic differs significantly
    # Or we adapt calculate_all_metrics later
)

# --- Configuration ---
BASE_DATA_DIR = '/projects/kumar-lab/choij/maze-gt-evaluation/gt-data-frames/ofa/'
OUTPUT_PLOT_DIR = '/projects/kumar-lab/choij/maze-gt-evaluation/plots/'
GT_FILE = os.path.join(BASE_DATA_DIR, 'ofa_gt_all_data.csv')

# Keypoint mapping specific to OFA predictions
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

# Define models
MODEL_CONFIGS_OFA = [
    # Order: bu_dekr, td_defdetr_deeppose, td_defdetr_hrnet, td_retinanet_deeppose,
    #        td_retinanet_hrnet, td_yolo_deeppose, td_yolo_hrnet, superanimals
    {'name': 'bu_dekr', 'file': 'bu_dekr_all_data.csv', 'loader': read_in_data},
    {'name': 'td_defdetr_deeppose', 'file': 'td_defdetr_deeppose_all_data.csv', 'loader': read_in_data},
    {'name': 'td_defdetr_hrnet', 'file': 'td_defdetr_hrnet_all_data.csv', 'loader': read_in_data},
    {'name': 'td_retinanet_deeppose', 'file': 'td_retinanet_deeppose_all_data.csv', 'loader': read_in_data},
    {'name': 'td_retinanet_hrnet', 'file': 'td_retinanet_hrnet_all_data.csv', 'loader': read_in_data},
    {'name': 'td_yolo_deeppose', 'file': 'td_yolo_deeppose_all_data.csv', 'loader': read_in_data},
    {'name': 'td_yolo_hrnet', 'file': 'td_yolo_hrnet_all_data.csv', 'loader': read_in_data},
    {'name': 'superanimals', 'file': 'superanimals_all_data.csv', 'loader': read_in_data},
]

# Define analysis parameters
PCK_THRESHOLDS = np.arange(0.1, 1.1, 0.1)
PIXEL_THRESHOLDS = np.arange(10, 110, 10)
SPEED_PCK_THRESHOLD = 0.5
OFA_NUM_KEYPOINTS = 12 # Number of keypoints used in OFA comparison
# Keypoints used for body length normalization in OFA GT
OFA_BODY_LENGTH_KP1 = 'keypoint_0'
OFA_BODY_LENGTH_KP2 = 'keypoint_9'

# --- Helper Functions ---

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

# --- Main Script Logic ---
def main():
    """Runs the OFA model comparison workflow."""
    # Load GT data
    try:
        final_gt_raw = read_in_data(GT_FILE) # Load raw GT first
        print(f"Loaded ground truth data from {GT_FILE}")
        if final_gt_raw.empty:
            print("Error: Ground truth data is empty. Exiting.")
            sys.exit(1)
        # Ensure GT data contains only the relevant keypoints (important for total count)
        gt_keypoints_expected = list(KEYPOINT_RENAME_MAPPING_OFA.values())
        final_gt = final_gt_raw[final_gt_raw['keypoint'].isin(gt_keypoints_expected)].copy() # Use .copy()
        if final_gt.empty:
             print("Error: Ground truth data empty after filtering for expected keypoints. Exiting.")
             sys.exit(1)
        print(f"Filtered GT to {len(final_gt)} rows with expected keypoints.")

    except FileNotFoundError:
        print(f"Error: Ground truth file not found at {GT_FILE}. Exiting.")
        sys.exit(1)
    except Exception as e:
        print(f"Error loading/filtering ground truth data from {GT_FILE}: {e}. Exiting.")
        sys.exit(1)

    # Calculate GT body lengths map for normalization
    body_lengths_valid = False
    frame_to_length_map = pd.Series(dtype=float) # Initialize empty
    try:
        # Calculate raw lengths using only relevant GT data
        body_lengths_raw = calculate_distance_between_keypoints(
            final_gt, OFA_BODY_LENGTH_KP1, OFA_BODY_LENGTH_KP2
        )
        # Get frames where BOTH keypoints existed for the calculation
        gt_kpt1 = final_gt[final_gt['keypoint'] == OFA_BODY_LENGTH_KP1]
        gt_kpt2 = final_gt[final_gt['keypoint'] == OFA_BODY_LENGTH_KP2]
        common_frames_df = pd.merge(gt_kpt1[['frame']], gt_kpt2[['frame']], on='frame', how='inner')
        gt_body_length_frames = common_frames_df['frame'].unique()

        if len(gt_body_length_frames) == len(body_lengths_raw):
            frame_to_length_map = pd.Series(body_lengths_raw, index=gt_body_length_frames).dropna()
            if not frame_to_length_map.empty:
                body_lengths_valid = True
            else:
                 print("Warning: Body length calculation resulted in empty Series after dropna.")
        else:
            print("Warning: Mismatch calculating GT body lengths. Relative PCK may be inaccurate.")

        if not body_lengths_valid:
             print("Warning: Could not create valid GT body length map. Relative PCK will be skipped.")

    except Exception as e:
        print(f"Error calculating GT body lengths: {e}. Relative PCK will be skipped.")

    # Total GT keypoints (after filtering GT)
    total_gt_keypoints = len(final_gt)

    # --- Load Raw Model Data using Generic Loader ---
    print("\nLoading raw model data...")
    raw_models_data = load_all_models(MODEL_CONFIGS_OFA, BASE_DATA_DIR)
    if not raw_models_data:
        print("Error: No model data could be loaded successfully. Exiting.")
        sys.exit(1)

    # --- Preprocess Loaded Model Data ---
    print("\nPreprocessing loaded model data...")
    all_models_data = {}
    models_to_process = list(raw_models_data.keys()) # Iterate over keys that loaded successfully
    
    # Get the sorted list of unique frame names from the GT data
    # This assumes the GT frame names are the 'true' reference and ordered correctly
    gt_unique_frames_sorted = sorted(final_gt['frame'].unique())
    
    for model_name in models_to_process:
        try:
            df_raw = raw_models_data[model_name]
            
            # Debug original keypoints for bu_dekr
            if model_name == 'bu_dekr':
                print(f"\n--- DEBUG: Original {model_name} data ---")
                print(f"Raw Shape: {df_raw.shape}")
                
                # Count unique keypoint names and show most common
                keypoint_counts = df_raw['keypoint'].value_counts()
                print(f"Unique keypoint names ({len(keypoint_counts)}): {list(keypoint_counts.index[:20])}")
                print(f"Top 10 keypoints by count:")
                for kpt, count in keypoint_counts.head(10).items():
                    print(f"  {kpt}: {count} occurrences")
                
                # Count unique frames
                frame_counts = df_raw['frame'].nunique()
                print(f"Unique frames: {frame_counts}")
                print(f"First 10 frames: {sorted(df_raw['frame'].unique())[:10]}")
                print("-------------------------------------")
            
            # CUSTOM PROCESSING FOR BU_DEKR
            if model_name == 'bu_dekr':
                print(f"Using custom processing for {model_name}...")
                print(f"Raw shape: {df_raw.shape} rows")
                
                # 1. First, filter and rename keypoints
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
                
                all_models_data[model_name] = df_complete
                print(f"Successfully processed {model_name} with original approach.")
                
                # Skip standard processing
                continue
            
            # CUSTOM PROCESSING FOR SUPERANIMALS
            elif model_name == 'superanimals':
                print(f"Using custom processing for {model_name}...")
                
                # Skip filtering entirely for superanimals - assume its keypoints already match what we need
                print(f"Raw shape: {df_raw.shape} rows")
                
                # No need to rename keypoints for superanimals
                df_renamed = df_raw.copy()
                print(f"Keeping original keypoints for {model_name}")
                
                # Apply frame standardization mapping (no skip)
                model_unique_frames_sorted = sorted(df_renamed['frame'].unique())
                gt_unique_frames_sorted = sorted(final_gt['frame'].unique())
                
                if len(model_unique_frames_sorted) == len(gt_unique_frames_sorted):
                    print(f"Standardizing frames for {model_name}...")
                    frame_mapping = dict(zip(model_unique_frames_sorted, gt_unique_frames_sorted))
                    df_renamed['frame'] = df_renamed['frame'].map(frame_mapping)
                    df_renamed.dropna(subset=['frame'], inplace=True)
                    print(f"After frame mapping: {df_renamed.shape} rows, {len(df_renamed['frame'].unique())} unique frames")
                else:
                    print(f"Warning: Frame count mismatch for {model_name}. Proceeding without mapping.")
                
                # We still need to use ensure_complete_data to handle the GT format
                df_complete = ensure_complete_data(df_renamed, final_gt)
                print(f"After ensure_complete_data: {df_complete.shape} rows")
                
                # Store the result
                all_models_data[model_name] = df_complete
                print(f"Successfully processed {model_name} with custom flow.")
                
                # Skip the rest of the standard processing
                continue
                
            # STANDARD PROCESSING FOR OTHER MODELS (no changes)
            # 1. Filter relevant keypoints
            df_filtered = filter_keypoints_ofa(df_raw)
            if df_filtered.empty:
                 print("Warning: Filtered DF is empty! Skipping model.") 
                 continue
                 
            # 2. Rename keypoints (SKIP for superanimals)
            if model_name == 'superanimals':
                print(f"Skipping keypoint renaming for {model_name}.")
                # Use the filtered df directly if renaming is skipped
                df_processed_before_standardization = df_filtered 
            else:
                # Apply renaming for other models
                df_processed_before_standardization = rename_ofa_predictions(df_filtered, KEYPOINT_RENAME_MAPPING_OFA)
            
            # Ensure the dataframe is not empty after potential renaming step
            if df_processed_before_standardization.empty:
                print(f"Warning: DataFrame empty after filtering/renaming for {model_name}. Skipping.")
                continue
                
            # Assign back to a common variable name for standardization step
            df_renamed = df_processed_before_standardization
            
            # 3. Standardize Frame Names
            model_unique_frames_sorted = sorted(df_renamed['frame'].unique())
            gt_unique_frames_sorted = sorted(final_gt['frame'].unique())
            
            if model_unique_frames_sorted:
                if model_name == 'bu_dekr':
                    print(f"Attempting partial frame standardization for {model_name} based on order...")
                    num_model_frames = len(model_unique_frames_sorted)
                    if num_model_frames <= len(gt_unique_frames_sorted):
                        frame_mapping = dict(zip(model_unique_frames_sorted, gt_unique_frames_sorted[:num_model_frames]))
                        df_renamed['frame'] = df_renamed['frame'].map(frame_mapping)
                        original_rows = len(df_renamed)
                        df_renamed.dropna(subset=['frame'], inplace=True)
                        rows_after_drop = len(df_renamed)
                        if rows_after_drop < original_rows:
                            print(f"Warning: Some rows dropped during bu_dekr frame mapping ({original_rows - rows_after_drop} rows). Check input frame format.")
                        print(f"Mapped {len(df_renamed['frame'].unique())} frames for {model_name} based on sequence order.")
                    else:
                        print(f"Warning: {model_name} has more unique frames ({num_model_frames}) than GT ({len(gt_unique_frames_sorted)}). Skipping mapping.")
                elif len(model_unique_frames_sorted) == len(gt_unique_frames_sorted):
                    # Standard logic for matching counts (superanimals will now use this)
                    print(f"Standardizing frames for {model_name} based on matching counts ({len(model_unique_frames_sorted)} frames)...")
                    frame_mapping = dict(zip(model_unique_frames_sorted, gt_unique_frames_sorted))
                    df_renamed['frame'] = df_renamed['frame'].map(frame_mapping)
                    df_renamed.dropna(subset=['frame'], inplace=True)
                else: 
                    print(f"Warning: Frame count mismatch for {model_name} ({len(model_unique_frames_sorted)} vs {len(gt_unique_frames_sorted)} GT). Standardization mapping skipped; proceeding.")
            else:
                print(f"Warning: No unique frames found for {model_name} after renaming/filtering. Skipping standardization step.")
            
            # 4. Ensure all GT frame/keypoint pairs exist
            df_complete = ensure_complete_data(df_renamed, final_gt)

            if df_complete.empty:
                print(f"Warning: Model data empty after preprocessing/completing for {model_name}. Skipping.")
                continue
            else:
                 # Check if the completed data has the expected number of rows
                 if len(df_complete) != total_gt_keypoints:
                      print(f"Warning: Completed data length ({len(df_complete)}) != GT length ({total_gt_keypoints}) for {model_name}. Skipping.")
                      continue 
                 all_models_data[model_name] = df_complete
        except Exception as e:
             # Ensure it's removed if preprocessing failed
             if model_name in raw_models_data:
                 del raw_models_data[model_name]
             if model_name in all_models_data:
                 del all_models_data[model_name]

    if not all_models_data:
         print("Error: No model data remaining after preprocessing. Exiting.")
         sys.exit(1)

    # --- Calculate Metrics for each model ---
    print("\nCalculating metrics...")
    results_pck = []
    results_pixel = []
    results_rmse = []
    # Get speeds from config for RMSE reporting (if needed later)
    speed_map = {config['name']: config.get('speed', np.nan) for config in MODEL_CONFIGS_OFA}

    # Use keys from the successfully processed data
    for model_name in all_models_data.keys():
        final_model = all_models_data[model_name]
        # Initialize metrics
        pcks = [np.nan] * len(PCK_THRESHOLDS)
        pck_pixel = [np.nan] * len(PIXEL_THRESHOLDS)
        rmse = np.nan

        try:
            aligned_data = pd.merge(final_gt, final_model, on=['frame', 'keypoint'], how='left', suffixes=('_gt', '_pred'))
            
            if aligned_data.empty:
                print(f"Warning: Left merge resulted in empty DataFrame for {model_name}. Skipping metrics.")
                continue # Skip to next model

            # --- Error Calculation (penalizing misses) ---
            error_list = []
            gt_body_lengths_for_pck_calc = [] # Body lengths aligned with errors for relative PCK
            error_indices_for_relative_pck = [] # Indices corresponding to above errors/lengths

            # Map body lengths to the merged dataframe
            aligned_data['body_length'] = aligned_data['frame'].map(frame_to_length_map)

            for idx, row in aligned_data.iterrows():
                is_pred_missing = pd.isna(row['pos_x_pred']) or pd.isna(row['pos_y_pred'])
                error = np.nan # Default to NaN error
                if not is_pred_missing:
                    gt_pt = np.array([row['pos_x_gt'], row['pos_y_gt']])
                    pred_pt = np.array([row['pos_x_pred'], row['pos_y_pred']])
                    try:
                        error = scipy.spatial.distance.euclidean(gt_pt, pred_pt)
                    except ValueError:
                        pass # error remains NaN
                error_list.append(error)
                
                # Collect errors and body lengths for relative PCK where body length is valid
                if body_lengths_valid and not pd.isna(row['body_length']):
                    error_indices_for_relative_pck.append(idx)
                    gt_body_lengths_for_pck_calc.append(row['body_length'])

            error_array = np.array(error_list)

            # --- PCK Calculation ---
            # Relative PCK
            if body_lengths_valid and error_indices_for_relative_pck:
                # Extract the errors corresponding ONLY to the indices where body length was valid
                errors_for_relative_pck = error_array[error_indices_for_relative_pck]
                
                # Extract the corresponding aligned data subset to get frames and body lengths
                relative_pck_subset_df = aligned_data.iloc[error_indices_for_relative_pck]
                
                # Get the unique frames and their corresponding unique body length
                frame_body_length_map_subset = relative_pck_subset_df.drop_duplicates(subset=['frame'])[[ 
                    'frame', 'body_length' 
                ]].set_index('frame')[ 'body_length']
                
                if not frame_body_length_map_subset.empty:
                    # The per-frame body lengths to pass to the PCK function
                    frame_body_lengths = frame_body_length_map_subset.values
                    num_relative_frames = len(frame_body_lengths)
                    
                    # The number of errors should correspond to the number of keypoints in the valid subset
                    num_errors_relative = len(errors_for_relative_pck)
                    
                    # Check if the number of errors matches expected count based on the number of frames included
                    # Note: This assumes each frame in the subset contributed OFA_NUM_KEYPOINTS, which might not be true
                    # if GT was missing points. get_pck handles the denominator correctly based on norm_factors passed.
                    # The critical part is that len(errors_for_relative_pck) must match len(frame_body_lengths) * OFA_NUM_KEYPOINTS
                    # IF we assume every keypoint from those frames is included. 
                    
                    # Let's rely on get_pck's internal checks. Pass the per-frame lengths and the corresponding errors.
                    pcks = compute_pck_for_thresholds(frame_body_lengths, errors_for_relative_pck, OFA_NUM_KEYPOINTS, PCK_THRESHOLDS)
                else:
                    print(f"Skipping relative PCK for {model_name} (no valid frames/body lengths in subset).")
            else:
                 print(f"Skipping relative PCK for {model_name} (no valid body lengths or corresponding points found).")

            # Absolute PCK (Uses the full error_array calculated earlier)
            if len(error_array) == total_gt_keypoints:
                pck_pixel = compute_pck_for_kpt_distance(error_array, OFA_NUM_KEYPOINTS, PIXEL_THRESHOLDS)
            else:
                 print(f"Warning: Mismatch for absolute PCK for {model_name}. Errors: {len(error_array)}, Expected GT: {total_gt_keypoints}. Skipping.")

            # --- RMSE Calculation ---
            # Uses inner merge implicitly via calculate_rmse
            rmse = calculate_rmse(final_gt, final_model)
            
        except Exception as e:
            print(f"Error calculating metrics for {model_name}: {e}")

        # Append results
        results_rmse.append({'Model': model_name, 'Average RMSE': rmse, 'Speed': speed_map.get(model_name)})
        for i, threshold in enumerate(PCK_THRESHOLDS):
            results_pck.append({'Threshold': threshold, 'PCK': pcks[i], 'Model': model_name})
        for i, pixel_distance in enumerate(PIXEL_THRESHOLDS):
            results_pixel.append({'Threshold': pixel_distance, 'PCK': pck_pixel[i], 'Model': model_name})

    # --- Create DataFrames --- 
    pck_df = pd.DataFrame(results_pck).dropna(subset=['PCK'])
    pixel_df = pd.DataFrame(results_pixel).dropna(subset=['PCK'])
    rmse_df = pd.DataFrame(results_rmse) # Keep speed even if RMSE is NaN?

    if pck_df.empty and pixel_df.empty and rmse_df.empty:
        print("\nError: No metrics could be calculated for any model. Exiting.")
        sys.exit(1)

    # --- Enforce Plot Order ---
    model_order = [config['name'] for config in MODEL_CONFIGS_OFA]
    try:
        if not pck_df.empty:
            pck_df['Model'] = pd.Categorical(pck_df['Model'], categories=model_order, ordered=True)
        if not pixel_df.empty:
            pixel_df['Model'] = pd.Categorical(pixel_df['Model'], categories=model_order, ordered=True)
        if not rmse_df.empty:
            rmse_df['Model'] = pd.Categorical(rmse_df['Model'], categories=model_order, ordered=True)
            rmse_df = rmse_df.sort_values('Model')
        print(f"Enforced plot order: {model_order}")
    except Exception as e:
        print(f"Warning: Could not enforce plot order: {e}")

    # --- Create and Save Plots ---
    print("\nGenerating and saving plots...")
    # Note: Reusing create_pck_plot might need adjustment if axis limits differ
    # For now, assuming compare-models limits are okay or handled manually below

    # PCK vs. Body Length Threshold Plot
    if not pck_df.empty:
        plot_pck = (
            p9.ggplot(pck_df, p9.aes(x='Threshold', y='PCK', color='Model')) +
            p9.geom_line() +
            p9.geom_point() +
            p9.labs(x='Threshold (% Body Length)', y='PCK') +
            p9.ggtitle('OFA PCK vs. Body Length Threshold') +
            p9.scale_y_continuous(limits=(0, 1.0)) + # Set Y-axis limits 0-1
            p9.scale_color_brewer(type='qual', palette='Set1') +
            p9.theme_bw()
        )
        save_plot(plot_pck, OUTPUT_PLOT_DIR, 'ofa_pck_thresholds.png')
    else:
        print("Skipping OFA PCK (Body Length) plot: No data.")

    # PCK vs. Pixel Distance Threshold Plot
    if not pixel_df.empty:
        plot_pixel = (
            p9.ggplot(pixel_df, p9.aes(x='Threshold', y='PCK', color='Model')) +
            p9.geom_line() +
            p9.geom_point() +
            p9.labs(x='Threshold (Pixels)', y='PCK') +
            p9.ggtitle('OFA PCK vs. Pixel Distance Threshold') +
            p9.scale_y_continuous(limits=(0, 1.0)) + # Set Y-axis limits 0-1
            p9.scale_color_brewer(type='qual', palette='Set1') +
            p9.theme_bw()
        )
        save_plot(plot_pixel, OUTPUT_PLOT_DIR, 'ofa_pixel_threshold.png')
    else:
        print("Skipping OFA PCK (Pixel Distance) plot: No data.")

    # RMSE Plot
    if not rmse_df.empty:
        try:
            plot_rmse = (
                p9.ggplot(rmse_df, p9.aes(x='Model', y='Average RMSE', color='Model')) +
                p9.geom_point(size=3) +
                # p9.scale_y_continuous(limits=(0, 25)) +  # Optional: Set limits
                p9.labs(x='Model', y='Average RMSE (pixels)') +
                p9.ggtitle('OFA Average RMSE per Model') +
                p9.scale_color_brewer(type='qual', palette='Set1') +
                p9.theme_bw() +
                p9.theme(axis_text_x=p9.element_text(angle=45, ha='right'))
            )
            save_plot(plot_rmse, OUTPUT_PLOT_DIR, 'ofa_rmse_keypoints.png')
        except Exception as e:
            print(f"Error creating/saving OFA RMSE plot: {e}")
    else:
        print("Skipping OFA RMSE plot: No data.")

    print("\nOFA comparison script finished.")

if __name__ == "__main__":
    main()
