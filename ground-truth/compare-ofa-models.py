"""
Script used to compare mmpose models on the OFA dataset with ground truth.

This script loads and processes data from various pose estimation models on the OFA dataset,
calculates performance metrics (PCK, RMSE), and generates comparison plots.

Features:
- Handles specialized processing for models with different keypoint structures (bu_dekr, superanimals)
- Calculates both relative (body-length normalized) and absolute (pixel) PCK
- Generates comparison plots showing performance across thresholds
- Includes RMSE calculation for overall accuracy assessment
- Supports analysis of models from different data directories

Usage:
    python compare-ofa-models.py

Requirements:
    All input CSV files must be in the common format from upstream scripts.
    The ground truth file and model data files must exist in the specified directories.
"""
import pandas as pd
import numpy as np
import scipy
import plotnine as p9
import os
import sys
# Import necessary functions from models_utils
from models_utils import (
    # General utilities
    read_in_data,
    save_plot,
    load_all_models,
    
    # OFA-specific functions
    filter_keypoints_ofa,
    rename_ofa_predictions,
    ensure_complete_data,
    
    # Model-specific processing functions
    process_bu_dekr_data,
    process_superanimals_data,
    
    # Metric calculation functions
    calculate_distance_between_keypoints,
    compute_pck_for_thresholds,
    compute_pck_for_kpt_distance,
    calculate_rmse,
)

# --- Configuration ---
# Original data directory
OFA_DATA_DIR = '/projects/kumar-lab/choij/maze-gt-evaluation/gt-data-frames/ofa/'
# Additional data directory with trained_ofa_topview models
TOPVIEW_OFA_DATA_DIR = '/projects/kumar-lab/choij/maze-gt-evaluation/gt-data-frames/ofa/trained_ofa_topview_and_ofa_gt/'
# Third data directory with trained OFA models on OFA GT (without topview)
TRAINED_OFA_DATA_DIR = '/projects/kumar-lab/choij/maze-gt-evaluation/gt-data-frames/ofa/trained_ofa_and_ofa_gt/'
# Output directory for plots
OUTPUT_PLOT_DIR = '/projects/kumar-lab/choij/maze-gt-evaluation/plots/'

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
PCK_THRESHOLDS = np.arange(0.1, 1.1, 0.1)  # Body-length normalized thresholds
PIXEL_THRESHOLDS = np.arange(10, 110, 10)  # Absolute pixel thresholds
OFA_NUM_KEYPOINTS = 12  # Number of keypoints used in OFA comparison
# Keypoints used for body length normalization in OFA GT
OFA_BODY_LENGTH_KP1 = 'keypoint_0'
OFA_BODY_LENGTH_KP2 = 'keypoint_9'


def process_standard_model(df_raw, final_gt, model_name):
    """Process standard model data using the standard OFA workflow.
    
    This function applies standard preprocessing steps to model data:
    1. Filter keypoints
    2. Rename keypoints (unless it's superanimals)
    3. Standardize frame names
    4. Ensure complete data with NaN padding for missing values
    
    Args:
        df_raw (pd.DataFrame): Raw model prediction data
        final_gt (pd.DataFrame): Ground truth data
        model_name (str): Name of the model being processed
        
    Returns:
        pd.DataFrame: Processed and completed model data
    """
    # 1. Filter relevant keypoints
    df_filtered = filter_keypoints_ofa(df_raw)
    if df_filtered.empty:
        print(f"Warning: Filtered DF is empty for {model_name}! Skipping model.")
        return pd.DataFrame()  # Return empty DataFrame
    
    # 2. Rename keypoints
    df_renamed = rename_ofa_predictions(df_filtered, KEYPOINT_RENAME_MAPPING_OFA)
    
    # 3. Standardize Frame Names
    model_unique_frames_sorted = sorted(df_renamed['frame'].unique())
    gt_unique_frames_sorted = sorted(final_gt['frame'].unique())
    
    if len(model_unique_frames_sorted) == len(gt_unique_frames_sorted):
        print(f"Standardizing frames for {model_name} based on matching counts ({len(model_unique_frames_sorted)} frames)...")
        frame_mapping = dict(zip(model_unique_frames_sorted, gt_unique_frames_sorted))
        df_renamed['frame'] = df_renamed['frame'].map(frame_mapping)
        df_renamed.dropna(subset=['frame'], inplace=True)
    else:
        print(f"Warning: Frame count mismatch for {model_name} ({len(model_unique_frames_sorted)} vs {len(gt_unique_frames_sorted)} GT). Standardization mapping skipped; proceeding.")
    
    # 4. Ensure all GT frame/keypoint pairs exist
    df_complete = ensure_complete_data(df_renamed, final_gt)
    
    # Final validation
    if df_complete.empty:
        print(f"Warning: Model data empty after preprocessing/completing for {model_name}. Skipping.")
        return pd.DataFrame()
    
    total_gt_keypoints = len(final_gt)
    if len(df_complete) != total_gt_keypoints:
        print(f"Warning: Completed data length ({len(df_complete)}) != GT length ({total_gt_keypoints}) for {model_name}.")
    
    return df_complete


def run_ofa_analysis(data_dir, output_suffix):
    """Runs the OFA model comparison workflow for a specific data directory.
    
    This function:
    1. Loads ground truth data
    2. Loads and preprocesses model data from the specified directory
    3. Calculates performance metrics
    4. Generates and saves comparison plots with the specified suffix
    
    Args:
        data_dir (str): Directory containing the OFA data files
        output_suffix (str): Suffix to append to output filenames
    """
    print(f"\n{'='*80}\nRunning analysis for data in: {data_dir}\n{'='*80}")
    
    # GT file path for this analysis
    gt_file = os.path.join(data_dir, 'ofa_gt_all_data.csv')
    
    # Load GT data
    try:
        final_gt_raw = read_in_data(gt_file)  # Load raw GT first
        print(f"Loaded ground truth data from {gt_file}")
        if final_gt_raw.empty:
            print("Error: Ground truth data is empty. Skipping this analysis.")
            return
        
        # Ensure GT data contains only the relevant keypoints (important for total count)
        gt_keypoints_expected = list(KEYPOINT_RENAME_MAPPING_OFA.values())
        final_gt = final_gt_raw[final_gt_raw['keypoint'].isin(gt_keypoints_expected)].copy()
        
        if final_gt.empty:
            print("Error: Ground truth data empty after filtering for expected keypoints. Skipping this analysis.")
            return
        
        print(f"Filtered GT to {len(final_gt)} rows with expected keypoints.")
    except FileNotFoundError:
        print(f"Error: Ground truth file not found at {gt_file}. Skipping this analysis.")
        return
    except Exception as e:
        print(f"Error loading/filtering ground truth data from {gt_file}: {e}. Skipping this analysis.")
        return

    # Calculate GT body lengths map for normalization
    body_lengths_valid = False
    frame_to_length_map = pd.Series(dtype=float)
    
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

    # --- Load Raw Model Data using our helper function ---
    print("\nLoading raw model data...")
    raw_models_data = load_all_models(MODEL_CONFIGS_OFA, data_dir)
    if not raw_models_data:
        print(f"Error: No model data could be loaded successfully from {data_dir}. Skipping this analysis.")
        return

    # --- Preprocess Loaded Model Data ---
    print("\nPreprocessing loaded model data...")
    all_models_data = {}
    models_to_process = list(raw_models_data.keys())
    
    # Process each model with the appropriate method
    for model_name in models_to_process:
        try:
            df_raw = raw_models_data[model_name]
            
            # Use specialized processing for specific models
            if model_name == 'bu_dekr':
                df_complete = process_bu_dekr_data(df_raw, final_gt)
                if not df_complete.empty:
                    all_models_data[model_name] = df_complete
                    print(f"Successfully processed {model_name} with specialized flow.")
            elif model_name == 'superanimals':
                df_complete = process_superanimals_data(df_raw, final_gt)
                if not df_complete.empty:
                    all_models_data[model_name] = df_complete
                    print(f"Successfully processed {model_name} with specialized flow.")
            else:
                # Use standard processing for other models
                df_complete = process_standard_model(df_raw, final_gt, model_name)
                if not df_complete.empty:
                    all_models_data[model_name] = df_complete
                    print(f"Successfully processed {model_name} with standard flow.")
        except Exception as e:
            print(f"Error during preprocessing for model {model_name}: {e}. Skipping.")
            continue
    
    if not all_models_data:
        print(f"Error: No models could be successfully processed from {data_dir}. Skipping this analysis.")
        return

    # --- Calculate Metrics ---
    # Initialize result lists
    print("\nCalculating metrics...")
    results_pck = []
    results_pixel = []
    results_rmse = []
    
    # Dictionary to map models to speeds if available
    speed_map = {}

    for model_name in all_models_data.keys():
        final_model = all_models_data[model_name]
        # Initialize metrics
        pcks = [np.nan] * len(PCK_THRESHOLDS)
        pck_pixel = [np.nan] * len(PIXEL_THRESHOLDS)
        rmse = np.nan
        error_indices_for_relative_pck = []
        keypoints_per_frame = OFA_NUM_KEYPOINTS

        try:
            # Merge GT with model predictions for this model
            aligned_data = pd.merge(final_gt, final_model, on=['frame', 'keypoint'], how='left', suffixes=('_gt', '_pred'))
            if aligned_data.empty:
                print(f"Warning: Aligned data is empty for {model_name} after merge. Skipping metrics.")
                continue

            # Add body lengths from the previously calculated map
            if body_lengths_valid:
                aligned_data['body_length'] = aligned_data['frame'].map(frame_to_length_map)
                # Identify indices where body length is valid
                error_indices_for_relative_pck = aligned_data[~aligned_data['body_length'].isna()].index.tolist()

            # --- Error Calculation (penalizing misses) ---
            error_list = []
            for _, row in aligned_data.iterrows():
                if pd.isna(row['pos_x_pred']) or pd.isna(row['pos_y_pred']):
                    # Model didn't predict this keypoint - penalize with NaN
                    error_list.append(np.nan)
                else:
                    # Calculate Euclidean distance
                    error = np.sqrt((row['pos_x_gt'] - row['pos_x_pred'])**2 + (row['pos_y_gt'] - row['pos_y_pred'])**2)
                    error_list.append(error)

            error_array = np.array(error_list)

            # --- PCK Calculation ---
            # Relative PCK
            if body_lengths_valid and error_indices_for_relative_pck:
                # Extract the errors corresponding ONLY to the indices where body length was valid
                errors_for_relative_pck = error_array[error_indices_for_relative_pck]
                
                # Extract the corresponding aligned data subset to get frames and body lengths
                relative_pck_subset_df = aligned_data.iloc[error_indices_for_relative_pck]
                
                # Get the unique frames and their corresponding unique body length
                frame_body_length_map_subset = relative_pck_subset_df.drop_duplicates(subset=['frame'])[['frame', 'body_length']].set_index('frame')['body_length']
                
                if not frame_body_length_map_subset.empty:
                    # The per-frame body lengths to pass to the PCK function
                    frame_body_lengths = frame_body_length_map_subset.values
                    
                    # Calculate PCK using relative thresholds
                    pcks = compute_pck_for_thresholds(frame_body_lengths, errors_for_relative_pck, OFA_NUM_KEYPOINTS, PCK_THRESHOLDS)
                else:
                    print(f"Skipping relative PCK for {model_name} (no valid frames/body lengths in subset).")
            else:
                print(f"Skipping relative PCK for {model_name} (no valid body lengths or corresponding points found).")

            # Absolute PCK (Uses the full error_array calculated earlier)
            if len(error_array) == total_gt_keypoints:
                pck_pixel = compute_pck_for_kpt_distance(error_array, OFA_NUM_KEYPOINTS, PIXEL_THRESHOLDS)
            else:
                print(f"Warning: Mismatch for absolute PCK for {model_name}. Errors: {len(error_array)}, Expected GT: {total_gt_keypoints}.")

            # --- RMSE Calculation ---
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
    rmse_df = pd.DataFrame(results_rmse)

    if pck_df.empty and pixel_df.empty and rmse_df.empty:
        print(f"\nError: No metrics could be calculated for any model in {data_dir}. Skipping this analysis.")
        return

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
    
    # Create filenames with the specified suffix
    pck_filename = f'ofa_pck_thresholds{output_suffix}.png'
    pixel_filename = f'ofa_pixel_threshold{output_suffix}.png'
    rmse_filename = f'ofa_rmse_keypoints{output_suffix}.png'
    
    # Create plot title with the directory information
    dir_name = os.path.basename(os.path.normpath(data_dir))
    plot_title_prefix = f'OFA ({dir_name})'

    # PCK vs. Body Length Threshold Plot
    if not pck_df.empty:
        plot_pck = (
            p9.ggplot(pck_df, p9.aes(x='Threshold', y='PCK', color='Model')) +
            p9.geom_line() +
            p9.geom_point() +
            p9.labs(x='Threshold (% Body Length)', y='PCK') +
            p9.ggtitle(f'{plot_title_prefix} PCK vs. Body Length Threshold') +
            p9.scale_y_continuous(limits=(0, 1.0)) +
            p9.scale_color_brewer(type='qual', palette='Set1') +
            p9.theme_bw()
        )
        save_plot(plot_pck, OUTPUT_PLOT_DIR, pck_filename)
    else:
        print(f"Skipping {plot_title_prefix} PCK plot: No data.")

    # PCK vs. Pixel Distance Plot
    if not pixel_df.empty:
        plot_pixel = (
            p9.ggplot(pixel_df, p9.aes(x='Threshold', y='PCK', color='Model')) +
            p9.geom_line() +
            p9.geom_point() +
            p9.labs(x='Threshold (pixels)', y='PCK') +
            p9.ggtitle(f'{plot_title_prefix} PCK vs. Pixel Distance') +
            p9.scale_y_continuous(limits=(0, 1.0)) +
            p9.scale_color_brewer(type='qual', palette='Set1') +
            p9.theme_bw()
        )
        save_plot(plot_pixel, OUTPUT_PLOT_DIR, pixel_filename)
    else:
        print(f"Skipping {plot_title_prefix} Pixel plot: No data.")

    # RMSE Plot
    if not rmse_df.empty:
        try:
            plot_rmse = (
                p9.ggplot(rmse_df, p9.aes(x='Model', y='Average RMSE', color='Model')) +
                p9.geom_point(size=3) +
                p9.labs(x='Model', y='Average RMSE (pixels)') +
                p9.ggtitle(f'{plot_title_prefix} Average RMSE per Model') +
                p9.scale_color_brewer(type='qual', palette='Set1') +
                p9.theme_bw() +
                p9.theme(axis_text_x=p9.element_text(angle=45, ha='right'))
            )
            save_plot(plot_rmse, OUTPUT_PLOT_DIR, rmse_filename)
        except Exception as e:
            print(f"Error creating/saving {plot_title_prefix} RMSE plot: {e}")
    else:
        print(f"Skipping {plot_title_prefix} RMSE plot: No data.")

    print(f"\nOFA comparison for {data_dir} finished.")
    return True


def main():
    """Runs the OFA model comparison workflow for all data directories."""
    success = False
    
    # Run analysis on the original OFA data
    if run_ofa_analysis(OFA_DATA_DIR, '_original'):
        success = True
        
    # Run analysis on the topview+OFA data
    if run_ofa_analysis(TOPVIEW_OFA_DATA_DIR, '_topview'):
        success = True
        
    # Run analysis on the trained OFA models on OFA GT data
    if run_ofa_analysis(TRAINED_OFA_DATA_DIR, '_trained_ofa'):
        success = True
    
    if not success:
        print("\nError: No analysis could be completed successfully. Exiting.")
        sys.exit(1)
        
    print("\nAll OFA comparisons completed successfully.")


if __name__ == "__main__":
    main()
