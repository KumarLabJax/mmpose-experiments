"""
Script used to compare topview-trained mmpose models on maze dataset ground truth.

This script evaluates the performance of various pose estimation models that were 
trained on the topview dataset but are being applied to the maze dataset ground truth.
It calculates performance metrics (PCK, RMSE), and generates comparison plots.

Features:
- Evaluates topview-trained models against maze ground truth data
- Handles specialized filtering for nose and butt keypoints in cross-dataset evaluation
- Calculates both relative (body-length normalized) and absolute (pixel) PCK
- Generates comparison plots showing performance across thresholds
- Includes RMSE calculation for overall accuracy assessment
- Can compare multiple datasets (topview and maze-topview)

Usage:
    python compare-topview-maze.py

Requirements:
    All input CSV files must be in the common format from upstream scripts.
    The ground truth file must be from the maze dataset, while model files contain
    predictions from topview-trained models applied to maze data.
"""
# Pipeline step: produces topview-on-maze plots and metric CSVs (results_topview_on_maze_*.csv) read by compare-datasets-maze.py (Figure 2).
import pandas as pd
import numpy as np
import os
import sys
import traceback
from models_utils import (
    # General utilities
    read_in_data,
    save_plot,
    
    # Topview-specific functions
    filter_keypoints_topview_nb,
    get_gt_body_lengths,
    nose_butt_extract,
    reformat_model_data,
    process_topview_model,
    
    # Metric calculation functions
    calculate_metrics_for_model,
    create_comparison_plots
)

# -----------------------------------------------------------------------
# NOTE: Paths below are set to the internal cluster paths used during the
# experiments described in the paper. Update these to point to your local
# data if adapting this script for another environment.
# -----------------------------------------------------------------------

# --- Configuration ---
# Data directory with maze GT
DATA_DIR = '/projects/kumar-lab/choij/maze-gt-evaluation/gt-data-frames/'
OUTPUT_PLOT_DIR = '/projects/kumar-lab/choij/maze-gt-evaluation/plots/'
OUTPUT_CSV_DIR = '/projects/kumar-lab/choij/maze-gt-evaluation/pck_csv/'
GT_FILE = os.path.join(DATA_DIR, 'gt_all_data.csv')

# Dataset directories
TOPVIEW_DIR = 'topview'
MAZE_TOPVIEW_DIR = 'maze-topview'

# Model configs for maze-topview directory
MAZE_TOPVIEW_CONFIGS = [
    {'name': 'bu_dekr', 'file': f'{MAZE_TOPVIEW_DIR}/maze_bu_dekr_all_data.csv', 'speed': 11.74},
    {'name': 'td_defdetr_deeppose', 'file': f'{MAZE_TOPVIEW_DIR}/maze_td_defdetr_deeppose_all_data.csv', 'speed': 15.66},
    {'name': 'td_defdetr_hrnet', 'file': f'{MAZE_TOPVIEW_DIR}/maze_td_defdetr_hrnet_all_data.csv', 'speed': 8.27},
    {'name': 'td_retinanet_deeppose', 'file': f'{MAZE_TOPVIEW_DIR}/maze_td_retinanet_deeppose_all_data.csv', 'speed': 13.68},
    {'name': 'td_retinanet_hrnet', 'file': f'{MAZE_TOPVIEW_DIR}/maze_td_retinanet_hrnet_all_data.csv', 'speed': 7.39},
    {'name': 'td_yolo_deeppose', 'file': f'{MAZE_TOPVIEW_DIR}/maze_td_yolo_deeppose_all_data.csv', 'speed': 26.14},
    {'name': 'td_yolo_hrnet', 'file': f'{MAZE_TOPVIEW_DIR}/maze_td_yolo_hrnet_all_data.csv', 'speed': 9.71},
]

# Model configs for topview directory
TOPVIEW_CONFIGS = [
    {'name': 'bu_dekr', 'file': f'{TOPVIEW_DIR}/maze_bu_dekr_all_data.csv', 'speed': 11.74},
    {'name': 'td_defdetr_deeppose', 'file': f'{TOPVIEW_DIR}/maze_td_defdetr_deeppose_all_data.csv', 'speed': 15.66},
    {'name': 'td_defdetr_hrnet', 'file': f'{TOPVIEW_DIR}/maze_td_defdetr_hrnet_all_data.csv', 'speed': 8.27},
    {'name': 'td_retinanet_deeppose', 'file': f'{TOPVIEW_DIR}/maze_td_retinanet_deeppose_all_data.csv', 'speed': 13.68},
    {'name': 'td_retinanet_hrnet', 'file': f'{TOPVIEW_DIR}/maze_td_retinanet_hrnet_all_data.csv', 'speed': 7.39},
    {'name': 'td_yolo_deeppose', 'file': f'{TOPVIEW_DIR}/maze_td_yolo_deeppose_all_data.csv', 'speed': 26.14},
    {'name': 'td_yolo_hrnet', 'file': f'{TOPVIEW_DIR}/maze_td_yolo_hrnet_all_data.csv', 'speed': 9.71},
]

# Analysis parameters
PCK_THRESHOLDS = np.arange(0.1, 1.1, 0.1)  # Body-length normalized thresholds
PIXEL_THRESHOLDS = np.arange(10, 110, 10)  # Absolute pixel thresholds
NUM_KEYPOINTS = 2  # Number of keypoints (nose and butt)


def check_file_existence():
    """Check if all the model data files exist for both datasets.
    
    Returns:
        tuple: (topview_exists, maze_topview_exists, topview_count, maze_topview_count) booleans and counts
    """
    print("\n========== CHECKING FILE EXISTENCE ==========")
    
    # Check topview files
    print("\nChecking topview directory files:")
    topview_exists = False
    topview_count = 0
    for config in TOPVIEW_CONFIGS:
        file_path = os.path.join(DATA_DIR, config['file'])
        exists = os.path.exists(file_path)
        print(f"  {config['name']}: {file_path} - {'EXISTS' if exists else 'MISSING'}")
        if exists:
            topview_exists = True
            topview_count += 1
    
    # Check maze-topview files
    print("\nChecking maze-topview directory files:")
    maze_topview_exists = False
    maze_topview_count = 0
    for config in MAZE_TOPVIEW_CONFIGS:
        file_path = os.path.join(DATA_DIR, config['file'])
        exists = os.path.exists(file_path)
        print(f"  {config['name']}: {file_path} - {'EXISTS' if exists else 'MISSING'}")
        if exists:
            maze_topview_exists = True
            maze_topview_count += 1
    
    print(f"\nSummary: Topview files: {topview_count}/{len(TOPVIEW_CONFIGS)} PRESENT")
    print(f"Summary: Maze-topview files: {maze_topview_count}/{len(MAZE_TOPVIEW_CONFIGS)} PRESENT")
    print("=============================================\n")
    
    return topview_exists, maze_topview_exists, topview_count, maze_topview_count


def load_and_process_model(model_config, gt_data):
    """Load and process a topview-trained model's predictions on maze data.
    
    Args:
        model_config (dict): Model configuration with name and file path
        gt_data (pd.DataFrame): Maze ground truth data for reference
        
    Returns:
        pd.DataFrame: Processed model prediction data aligned with maze ground truth
    """
    file_path = os.path.join(DATA_DIR, model_config['file'])
    print(f"Loading and processing {model_config['name']} from {file_path}")
    
    try:
        # Check if file exists first
        if not os.path.exists(file_path):
            print(f"  ERROR: File does not exist: {file_path}")
            return pd.DataFrame()
        
        # Load the raw data
        model_data = read_in_data(file_path)
        
        # Check if data is empty
        if model_data.empty:
            print(f"  ERROR: Empty dataframe loaded from {file_path}")
            return pd.DataFrame()
        else:
            print(f"  Successfully loaded data with {len(model_data)} rows")
            
        # Process using the shared utility function
        processed_data = process_topview_model(model_data, gt_data)
        
        if processed_data.empty:
            print(f"  ERROR: Empty dataframe after processing {model_config['name']}")
            return pd.DataFrame()
            
        print(f"  Successfully processed data with {len(processed_data)} rows")
        return processed_data
    except Exception as e:
        print(f"ERROR processing {model_config['name']}: {str(e)}")
        traceback.print_exc()
        return pd.DataFrame()  # Return empty DataFrame on error


def process_dataset(model_configs, gt_data, dataset_name):
    """Process all models in a dataset and calculate metrics.
    
    Args:
        model_configs (list): List of model configurations to process
        gt_data (pd.DataFrame): Ground truth data
        dataset_name (str): Name of the dataset for reporting
        
    Returns:
        tuple: Tuple containing (pck_df, pixel_df, rmse_df) DataFrames with metrics
    """
    print(f"\n===== PROCESSING {dataset_name.upper()} DATASET =====")
    
    # Load and process all model predictions
    all_processed_models = {}
    success_count = 0
    total_models = len(model_configs)
    
    for config in model_configs:
        model_name = config['name']
        model_data = load_and_process_model(config, gt_data)
        
        if not model_data.empty:
            all_processed_models[model_name] = model_data
            print(f"Successfully processed {model_name} with {len(model_data)} rows")
            success_count += 1
        else:
            print(f"FAILED to process {model_name}")
    
    print(f"\nProcessed {success_count}/{total_models} models for {dataset_name}")
    
    if not all_processed_models:
        print(f"ERROR: No models could be successfully processed for {dataset_name}.")
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
        
    # Calculate metrics for all successfully processed models
    print(f"\nCalculating metrics for {dataset_name} dataset...")
    all_pck_results = []
    all_pixel_results = []
    all_rmse_results = []
    
    # Calculate body lengths for normalization using GT
    body_lengths = get_gt_body_lengths(gt_data)
    print(f"Calculated {len(body_lengths)} body lengths for normalization")
    
    metrics_success_count = 0
    for model_name, model_data in all_processed_models.items():
        print(f"Calculating metrics for {model_name}...")
        try:
            pck_results, pixel_results, rmse_result = calculate_metrics_for_model(
                gt_data, model_data, model_name, body_lengths, PCK_THRESHOLDS, PIXEL_THRESHOLDS, NUM_KEYPOINTS
            )
            
            all_pck_results.extend(pck_results)
            all_pixel_results.extend(pixel_results)
            all_rmse_results.append(rmse_result)
            metrics_success_count += 1
            print(f"  Successfully calculated metrics for {model_name}")
        except Exception as e:
            print(f"  ERROR calculating metrics for {model_name}: {str(e)}")
            traceback.print_exc()
    
    print(f"Successfully calculated metrics for {metrics_success_count}/{len(all_processed_models)} models")
        
    # Create DataFrames from results
    pck_df = pd.DataFrame(all_pck_results).dropna(subset=['PCK'])
    pixel_df = pd.DataFrame(all_pixel_results).dropna(subset=['PCK'])
    rmse_df = pd.DataFrame(all_rmse_results)
    
    # Debug information to verify dataframes have content
    print(f"PCK dataframe has {len(pck_df)} rows, {len(pck_df['Model'].unique() if not pck_df.empty else 0)} models")
    print(f"Pixel PCK dataframe has {len(pixel_df)} rows")
    print(f"RMSE dataframe has {len(rmse_df)} rows")
    
    if pck_df.empty:
        print(f"WARNING: PCK dataframe is empty for {dataset_name}")
    
    # Enforce model order based on configuration order
    model_order = [config['name'] for config in model_configs]
    for df in [pck_df, pixel_df, rmse_df]:
        if not df.empty and 'Model' in df.columns:
            df['Model'] = pd.Categorical(df['Model'], categories=model_order, ordered=True)
    
    print(f"===== FINISHED PROCESSING {dataset_name.upper()} DATASET =====\n")
    return pck_df, pixel_df, rmse_df


def main():
    """Run the topview maze model comparison workflow for both datasets."""
    print("Starting comparison of topview-trained models on maze ground truth...")
    
    try:
        # First check if all files exist in each directory
        topview_exists, maze_topview_exists, topview_count, maze_topview_count = check_file_existence()
        
        if not topview_exists and not maze_topview_exists:
            print("ERROR: No model files found in either directory. Please check paths.")
            sys.exit(1)
            
        # Load ground truth data
        print(f"Loading ground truth data from {GT_FILE}")
        if not os.path.exists(GT_FILE):
            print(f"ERROR: Ground truth file does not exist: {GT_FILE}")
            sys.exit(1)
            
        final_gt_raw = read_in_data(GT_FILE)
        
        if final_gt_raw.empty:
            print(f"ERROR: Ground truth data is empty. Exiting.")
            sys.exit(1)
        
        # Extract only nose and butt keypoints from GT
        final_gt = nose_butt_extract(final_gt_raw)
        print(f"Prepared ground truth data with {len(final_gt)} rows and {final_gt['keypoint'].nunique()} unique keypoints")
        
        # Process maze-topview dataset if any files exist
        if maze_topview_exists:
            maze_topview_pck_df, maze_topview_pixel_df, maze_topview_rmse_df = process_dataset(
                MAZE_TOPVIEW_CONFIGS, final_gt, "maze-topview"
            )
            # Save results
            print("\nSaving calculated maze-topview metrics to CSV...")
            try:
                # Ensure CSV output directory exists
                os.makedirs(OUTPUT_CSV_DIR, exist_ok=True)
                
                if not maze_topview_pck_df.empty:
                    maze_topview_pck_df.to_csv(os.path.join(OUTPUT_CSV_DIR, 'results_maze-topview_on_maze_pck_rel.csv'), index=False)
                    print(f"  Saved: results_maze-topview_on_maze_pck_rel.csv to {OUTPUT_CSV_DIR}")
                if not maze_topview_pixel_df.empty:
                    maze_topview_pixel_df.to_csv(os.path.join(OUTPUT_CSV_DIR, 'results_maze-topview_on_maze_pck_abs.csv'), index=False)
                    print(f"  Saved: results_maze-topview_on_maze_pck_abs.csv to {OUTPUT_CSV_DIR}")
                if not maze_topview_rmse_df.empty:
                     # Add speed column before saving if possible
                     speed_map_mt = {config['name']: config['speed'] for config in MAZE_TOPVIEW_CONFIGS if 'speed' in config}
                     if 'Model' in maze_topview_rmse_df.columns:
                         maze_topview_rmse_df['Speed'] = maze_topview_rmse_df['Model'].map(speed_map_mt)
                     maze_topview_rmse_df.to_csv(os.path.join(OUTPUT_CSV_DIR, 'results_maze-topview_on_maze_rmse.csv'), index=False)
                     print(f"  Saved: results_maze-topview_on_maze_rmse.csv to {OUTPUT_CSV_DIR}")
            except Exception as e:
                print(f"Error saving maze-topview metrics DataFrames: {e}")
        else:
            print("Skipping maze-topview dataset processing as no files were found")
            # Ensure dataframes exist even if empty to avoid errors later
            maze_topview_pck_df = pd.DataFrame()
            maze_topview_pixel_df = pd.DataFrame()
            maze_topview_rmse_df = pd.DataFrame()
        
        # Process topview dataset if any files exist
        if topview_exists:
            topview_pck_df, topview_pixel_df, topview_rmse_df = process_dataset(
                TOPVIEW_CONFIGS, final_gt, "topview"
            )
            # Save results
            print("\nSaving calculated topview metrics to CSV...")
            try:
                # Ensure CSV output directory exists (might be redundant but safe)
                os.makedirs(OUTPUT_CSV_DIR, exist_ok=True)
                
                if not topview_pck_df.empty:
                    topview_pck_df.to_csv(os.path.join(OUTPUT_CSV_DIR, 'results_topview_on_maze_pck_rel.csv'), index=False)
                    print(f"  Saved: results_topview_on_maze_pck_rel.csv to {OUTPUT_CSV_DIR}")
                if not topview_pixel_df.empty:
                    topview_pixel_df.to_csv(os.path.join(OUTPUT_CSV_DIR, 'results_topview_on_maze_pck_abs.csv'), index=False)
                    print(f"  Saved: results_topview_on_maze_pck_abs.csv to {OUTPUT_CSV_DIR}")
                if not topview_rmse_df.empty:
                     # Add speed column before saving if possible
                     speed_map_tv = {config['name']: config['speed'] for config in TOPVIEW_CONFIGS if 'speed' in config}
                     if 'Model' in topview_rmse_df.columns:
                         topview_rmse_df['Speed'] = topview_rmse_df['Model'].map(speed_map_tv)
                     topview_rmse_df.to_csv(os.path.join(OUTPUT_CSV_DIR, 'results_topview_on_maze_rmse.csv'), index=False)
                     print(f"  Saved: results_topview_on_maze_rmse.csv to {OUTPUT_CSV_DIR}")
            except Exception as e:
                print(f"Error saving topview metrics DataFrames: {e}")
        else:
            print("Skipping topview dataset processing as no files were found")
            # Ensure dataframes exist even if empty
            topview_pck_df = pd.DataFrame()
            topview_pixel_df = pd.DataFrame()
            topview_rmse_df = pd.DataFrame()
        
        # Create an output directory if it doesn't exist
        if not os.path.exists(OUTPUT_PLOT_DIR):
            os.makedirs(OUTPUT_PLOT_DIR)
            print(f"Created output directory: {OUTPUT_PLOT_DIR}")
        
        # Generate and save plots for maze-topview dataset
        if maze_topview_exists and not maze_topview_pck_df.empty:
            print("\nGenerating and saving plots for maze-topview dataset...")
            try:
                # Combine speed info into rmse_df if available
                speed_map_mt = {config['name']: config['speed'] for config in MAZE_TOPVIEW_CONFIGS if 'speed' in config}
                if 'Model' in maze_topview_rmse_df.columns:
                     maze_topview_rmse_df['Speed'] = maze_topview_rmse_df['Model'].map(speed_map_mt)
                else:
                     print("Warning: Cannot add Speed to maze_topview_rmse_df, 'Model' column missing.")
                
                create_comparison_plots(
                    pck_df=maze_topview_pck_df, 
                    pixel_df=maze_topview_pixel_df, 
                    rmse_df=maze_topview_rmse_df, # Now includes Speed if possible
                    model_configs=MAZE_TOPVIEW_CONFIGS,
                    output_dir=OUTPUT_PLOT_DIR, 
                    filename_prefix='maze_topview_on_maze', # More descriptive prefix
                    plot_title_prefix='Maze-Topview Models on Maze Data',
                    # Speed plot will be skipped if 'Speed' column is missing or has NaNs in rmse_df
                )
                
                print(f"Maze-topview plots saved with prefix 'maze_topview_on_maze' to {OUTPUT_PLOT_DIR}")
                # # Old check - remove if create_comparison_plots handles errors/skips well
                # for filename in ['maze_topview_dataset_pck_thresholds.png', 'maze_topview_dataset_pixel_threshold.png', 'maze_topview_dataset_rmse_keypoints.png']:
                #     full_path = os.path.join(OUTPUT_PLOT_DIR, filename)
                #     if os.path.exists(full_path):
                #         print(f"  Plot file created: {filename}")
                #     else:
                #         print(f"  WARNING: Plot file not created: {filename}")
            except Exception as e:
                print(f"ERROR creating maze-topview plots: {str(e)}")
                traceback.print_exc()
        elif maze_topview_exists:
            print("No metrics data available for maze-topview plots.")
        # else: # Already printed skipping message earlier
        
        # Generate and save plots for topview dataset
        if topview_exists and not topview_pck_df.empty:
            print("\nGenerating and saving plots for topview dataset...")
            try:
                # Combine speed info into rmse_df if available
                speed_map_tv = {config['name']: config['speed'] for config in TOPVIEW_CONFIGS if 'speed' in config}
                if 'Model' in topview_rmse_df.columns:
                     topview_rmse_df['Speed'] = topview_rmse_df['Model'].map(speed_map_tv)
                else:
                    print("Warning: Cannot add Speed to topview_rmse_df, 'Model' column missing.")
                    
                create_comparison_plots(
                    pck_df=topview_pck_df, 
                    pixel_df=topview_pixel_df, 
                    rmse_df=topview_rmse_df, # Now includes Speed if possible
                    model_configs=TOPVIEW_CONFIGS,
                    output_dir=OUTPUT_PLOT_DIR, 
                    filename_prefix='topview_on_maze', # More descriptive prefix 
                    plot_title_prefix='Topview Models on Maze Data'
                    # Speed plot will be skipped if 'Speed' column is missing or has NaNs in rmse_df
                )
                
                print(f"Topview plots saved with prefix 'topview_on_maze' to {OUTPUT_PLOT_DIR}")
                # # Old check - remove if create_comparison_plots handles errors/skips well
                # for filename in ['topview_maze_dataset_pck_thresholds.png', 'topview_maze_dataset_pixel_threshold.png', 'topview_maze_dataset_rmse_keypoints.png']:
                #     full_path = os.path.join(OUTPUT_PLOT_DIR, filename)
                #     if os.path.exists(full_path):
                #         print(f"  Plot file created: {filename}")
                #     else:
                #         print(f"  WARNING: Plot file not created: {filename}")
            except Exception as e:
                print(f"ERROR creating topview plots: {str(e)}")
                traceback.print_exc()
        elif topview_exists:
            print("No metrics data available for topview plots.")
        # else: # Already printed skipping message earlier
        
        print("\nTopview-to-maze comparison completed for both datasets.")
        
    except Exception as e:
        print(f"ERROR in script execution: {str(e)}")
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
