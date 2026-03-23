"""
Script to compare mmpose models on the Topview dataset.

This script evaluates various pose estimation models on the Topview dataset ground truth.
It calculates PCK metrics, RMSE, and produces comparison plots including speed vs. accuracy.

Usage:
    python compare-topview-models.py
"""
# Pipeline step: produces TopviewMouse5K comparison plots and metric CSVs (results_topview_*.csv).
import pandas as pd
import numpy as np
import os
import sys
from models_utils import (
    # General utilities
    read_in_data,
    save_plot,
    
    # Topview-specific functions
    filter_keypoints_topview,
    get_gt_body_lengths_topview,
    
    # Metric calculation functions
    calculate_pixel_error,
    compute_pck_for_thresholds,
    compute_pck_for_kpt_distance,
    calculate_rmse,
    create_comparison_plots
)

# -----------------------------------------------------------------------
# NOTE: Paths below are set to the internal cluster paths used during the
# experiments described in the paper. Update these to point to your local
# data if adapting this script for another environment.
# -----------------------------------------------------------------------

# --- Configuration ---
# Data directory
DATA_DIR = '/projects/kumar-lab/choij/maze-gt-evaluation/gt-data-frames/topview/'
OUTPUT_PLOT_DIR = '/projects/kumar-lab/choij/maze-gt-evaluation/plots/'
OUTPUT_CSV_DIR = '/projects/kumar-lab/choij/maze-gt-evaluation/pck_csv/'
GT_FILE = os.path.join(DATA_DIR, 'topview_gt_all_data.csv')

# Configuration for each model we want to compare
MODEL_CONFIGS = [
    {'name': 'bu_dekr', 'file': 'bu_dekr_all_data.csv', 'speed': 11.74},
    {'name': 'td_defdetr_deeppose', 'file': 'td_defdetr_deeppose_all_data.csv', 'speed': 15.66},
    {'name': 'td_defdetr_hrnet', 'file': 'td_defdetr_hrnet_all_data.csv', 'speed': 8.27},
    {'name': 'td_retinanet_deeppose', 'file': 'td_retinanet_deeppose_all_data.csv', 'speed': 13.68},
    {'name': 'td_retinanet_hrnet', 'file': 'td_retinanet_hrnet_all_data.csv', 'speed': 7.39},
    {'name': 'td_yolo_deeppose', 'file': 'td_yolo_deeppose_all_data.csv', 'speed': 26.14},
    {'name': 'td_yolo_hrnet', 'file': 'td_yolo_hrnet_all_data.csv', 'speed': 9.71}
]

# PCK thresholds to calculate metrics at
PCK_THRESHOLDS = np.arange(0.1, 1.1, 0.1)  # Body-length normalized thresholds
PIXEL_THRESHOLDS = np.arange(10, 110, 10)  # Pixel-based thresholds
# Number of keypoints in topview data - filter_keypoints_topview keeps 4 keypoints
# (keypoint_0, keypoint_1, keypoint_2, keypoint_13)
NUM_KEYPOINTS = 4


def main():
    """Run the topview model comparison workflow."""
    print("Starting comparison of mmpose models on Topview ground truth...")
    
    try:
        # Load and prepare ground truth data
        print(f"Loading ground truth data from {GT_FILE}")
        final_gt_raw = read_in_data(GT_FILE)
        
        if final_gt_raw.empty:
            print(f"Error: Ground truth data is empty. Exiting.")
            sys.exit(1)
            
        # Calculate body lengths for normalization using GT
        body_lengths = get_gt_body_lengths_topview(final_gt_raw)
        
        # Ensure body_lengths is a numpy array
        body_lengths = np.asarray(body_lengths)
        
        # Filter keypoints from GT
        final_gt = filter_keypoints_topview(final_gt_raw)
        print(f"Prepared ground truth data with {len(final_gt)} rows")
        
        # Load and process all model predictions
        all_processed_models = {}
        model_speeds = {}  # Store model speeds for plotting
        
        for model_config in MODEL_CONFIGS:
            model_name = model_config['name']
            file_path = os.path.join(DATA_DIR, model_config['file'])
            try:
                # Load raw data
                raw_data = read_in_data(file_path)
                if raw_data.empty:
                     print(f"Warning: Empty data loaded for {model_name}. Skipping.")
                     continue
                # Process using the topview filtering
                model_data = filter_keypoints_topview(raw_data)
            except Exception as e:
                print(f"Error loading/processing {model_name}: {e}")
                continue # Skip this model if loading/processing fails
            
            if not model_data.empty:
                all_processed_models[model_name] = model_data
                # Add speed if it exists in the config
                if 'speed' in model_config:
                     model_speeds[model_name] = model_config['speed']
                print(f"Successfully processed {model_name} with {len(model_data)} rows")
            else:
                print(f"Skipping {model_name} due to empty data after processing")
        
        if not all_processed_models:
            print(f"Error: No models could be successfully processed. Exiting.")
            sys.exit(1)
            
        # Calculate metrics for all successfully processed models
        print("\nCalculating metrics for topview models...")
        results_pck = []
        results_pixel = []
        results_rmse = []
        
        # Create ones array for pixel-based PCK
        ones = np.ones((1, NUM_KEYPOINTS))
        
        for model_name, model_data in all_processed_models.items():
            print(f"Calculating metrics for {model_name}...")
            
            # Calculate errors between GT and model predictions
            errors = calculate_pixel_error(final_gt, model_data)
            
            # Ensure errors is a numpy array 
            errors = np.asarray(errors)
            
            # Calculate PCK metrics
            pcks = compute_pck_for_thresholds(body_lengths, errors, NUM_KEYPOINTS, PCK_THRESHOLDS)
            pck_pixel = compute_pck_for_kpt_distance(errors, NUM_KEYPOINTS, PIXEL_THRESHOLDS, ones)
            
            # Calculate RMSE
            rmse = calculate_rmse(final_gt, model_data)
            
            # Store results
            # Include speed in the rmse_result dict if available
            rmse_result = {'Model': model_name, 'Average RMSE': rmse}
            if model_name in model_speeds:
                rmse_result['Speed'] = model_speeds[model_name]
            results_rmse.append(rmse_result)
            
            for i, threshold in enumerate(PCK_THRESHOLDS):
                results_pck.append({'Threshold': threshold, 'PCK': pcks[i], 'Model': model_name})
                
            for i, pixel_distance in enumerate(PIXEL_THRESHOLDS):
                results_pixel.append({
                    'Threshold': pixel_distance, 
                    'PCK': pck_pixel[i], 
                    'Model': model_name
                })
                
        # Create DataFrames from results
        pck_df = pd.DataFrame(results_pck)
        pixel_df = pd.DataFrame(results_pixel)
        rmse_df = pd.DataFrame(results_rmse)
        
        if pck_df.empty and pixel_df.empty and rmse_df.empty:
            print(f"Error: No metrics could be calculated. Exiting.")
            sys.exit(1)
            
        # --- Save Metrics DataFrames ---
        print("\nSaving calculated topview metrics to CSV...")
        try:
            # Ensure CSV output directory exists
            os.makedirs(OUTPUT_CSV_DIR, exist_ok=True)
            
            if not pck_df.empty:
                pck_df.to_csv(os.path.join(OUTPUT_CSV_DIR, 'results_topview_pck_rel.csv'), index=False)
                print(f"  Saved: results_topview_pck_rel.csv to {OUTPUT_CSV_DIR}")
            if not pixel_df.empty:
                pixel_df.to_csv(os.path.join(OUTPUT_CSV_DIR, 'results_topview_pck_abs.csv'), index=False)
                print(f"  Saved: results_topview_pck_abs.csv to {OUTPUT_CSV_DIR}")
            if not rmse_df.empty:
                rmse_df.to_csv(os.path.join(OUTPUT_CSV_DIR, 'results_topview_rmse.csv'), index=False)
                print(f"  Saved: results_topview_rmse.csv to {OUTPUT_CSV_DIR}")
        except Exception as e:
            print(f"Error saving topview metrics DataFrames: {e}")
            
        # Create and save plots using the central function
        print("\nGenerating and saving plots...")
        create_comparison_plots(
            pck_df=pck_df,
            pixel_df=pixel_df,
            rmse_df=rmse_df, # This now contains the 'Speed' column
            model_configs=MODEL_CONFIGS, # For ordering
            output_dir=OUTPUT_PLOT_DIR,
            filename_prefix="topview",
            plot_title_prefix="Topview Model Comparison",
            # speed_pck_threshold=0.5, # Default is 0.5
            pck_y_limits=(0, 1.0) # Default is (0, 1.0)
        )
        
        print("\nTopview model comparison completed.")
        
    except Exception as e:
        import traceback
        print(f"Error in script execution: {e}")
        print(traceback.format_exc())
        sys.exit(1)


if __name__ == "__main__":
    main()
