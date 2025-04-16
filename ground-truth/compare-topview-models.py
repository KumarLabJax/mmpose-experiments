"""
Script to compare mmpose models on the Topview dataset.

This script evaluates various pose estimation models on the Topview dataset ground truth.
It calculates PCK metrics, RMSE, and produces comparison plots including speed vs. accuracy.

Usage:
    python compare-topview-models.py
"""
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
    calculate_rmse
)

# --- Configuration ---
# Data directory 
DATA_DIR = '/projects/kumar-lab/choij/maze-gt-evaluation/gt-data-frames/topview/'
OUTPUT_PLOT_DIR = '/projects/kumar-lab/choij/maze-gt-evaluation/plots/'
GT_FILE = os.path.join(DATA_DIR, 'topview_gt_all_data.csv')

# Configuration for each model we want to compare
MODEL_CONFIGS = [
    {'name': 'td_yolo_hrnet', 'file': 'td_yolo_hrnet_all_data.csv', 'speed': 9.71},
    {'name': 'td_yolo_deeppose', 'file': 'td_yolo_deeppose_all_data.csv', 'speed': 26.14},
    {'name': 'td_defdetr_deeppose', 'file': 'td_defdetr_deeppose_all_data.csv', 'speed': 15.66},
    {'name': 'td_defdetr_hrnet', 'file': 'td_defdetr_hrnet_all_data.csv', 'speed': 8.27},
    {'name': 'td_retinanet_hrnet', 'file': 'td_retinanet_hrnet_all_data.csv', 'speed': 7.39},
    {'name': 'bu_dekr', 'file': 'bu_dekr_all_data.csv', 'speed': 11.74},
    {'name': 'td_retinanet_deeppose', 'file': 'td_retinanet_deeppose_all_data.csv', 'speed': 13.68}
]

# PCK thresholds to calculate metrics at
PCK_THRESHOLDS = np.arange(0.1, 1.1, 0.1)  # Body-length normalized thresholds
PIXEL_THRESHOLDS = np.arange(10, 110, 10)  # Pixel-based thresholds
# Number of keypoints in topview data - filter_keypoints_topview keeps 4 keypoints
# (keypoint_0, keypoint_1, keypoint_2, keypoint_13)
NUM_KEYPOINTS = 4


def load_and_process_model(model_config, gt_data=None):
    """Load and process a model's predictions.
    
    Args:
        model_config (dict): Model configuration with name and file path
        gt_data (pd.DataFrame, optional): Ground truth data for reference
        
    Returns:
        pd.DataFrame: Processed model prediction data
    """
    file_path = os.path.join(DATA_DIR, model_config['file'])
    print(f"Loading and processing {model_config['name']} from {file_path}")
    
    try:
        # Load the raw data
        model_data = read_in_data(file_path)
        
        # Process using the topview filtering
        return filter_keypoints_topview(model_data)
    except Exception as e:
        print(f"Error processing {model_config['name']}: {e}")
        return pd.DataFrame()  # Return empty DataFrame on error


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
            model_data = load_and_process_model(model_config)
            
            if not model_data.empty:
                all_processed_models[model_name] = model_data
                model_speeds[model_name] = model_config['speed']
                print(f"Successfully processed {model_name} with {len(model_data)} rows")
            else:
                print(f"Skipping {model_name} due to processing errors")
        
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
            results_rmse.append({'Model': model_name, 'Average RMSE': rmse})
            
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
            
        # Create and save plots
        print("\nGenerating and saving plots...")
        create_and_save_plots(pck_df, pixel_df, rmse_df, model_speeds)
        
        print("\nTopview model comparison completed.")
        
    except Exception as e:
        import traceback
        print(f"Error in script execution: {e}")
        print(traceback.format_exc())
        sys.exit(1)


def create_and_save_plots(pck_df, pixel_df, rmse_df, model_speeds):
    """Create and save all comparison plots.
    
    Args:
        pck_df (pd.DataFrame): PCK results dataframe
        pixel_df (pd.DataFrame): Pixel-based PCK results dataframe
        rmse_df (pd.DataFrame): RMSE results dataframe
        model_speeds (dict): Dictionary mapping model names to their speeds
    """
    import plotnine as p9
    
    # Plot 1: PCK vs Body Length Threshold
    plot_pck = (
        p9.ggplot(pck_df, p9.aes(x='Threshold', y='PCK', color='Model')) +
        p9.geom_line() +
        p9.geom_point() +
        p9.labs(x='Threshold (% Body Length)', y='PCK') +
        p9.ggtitle('PCK vs. threshold of body percent for keypoints') +
        p9.scale_color_brewer(type='qual', palette='Set1') +
        p9.theme_bw()
    )
    save_plot(plot_pck, OUTPUT_PLOT_DIR, 'topview_pck_thresholds.png')
    
    # Plot 2: PCK vs Pixel Distance
    plot_pixel = (
        p9.ggplot(pixel_df, p9.aes(x='Threshold', y='PCK', color='Model')) +
        p9.geom_line() +
        p9.geom_point() +
        p9.labs(x='Threshold (pixels)', y='PCK') +
        p9.ggtitle('PCK vs. threshold of pixel distance for keypoints') +
        p9.scale_color_brewer(type='qual', palette='Set1') +
        p9.theme_bw()
    )
    save_plot(plot_pixel, OUTPUT_PLOT_DIR, 'topview_pixel_threshold.png')
    
    # Plot 3: Speed vs Accuracy
    # Extract PCK at threshold 0.5 for speed comparison
    speed_plot_data = pck_df[pck_df['Threshold'] == 0.5].copy()
    speed_plot_data['Speed'] = speed_plot_data['Model'].map(model_speeds)
    
    plot_speed_accuracy = (
        p9.ggplot(speed_plot_data, p9.aes(x='Speed', y='PCK', color='Model')) +
        p9.geom_point(size=4) +
        p9.labs(x='Speed (fps)', y='PCK (0.5)') +
        p9.ggtitle('Speed vs. accuracy for keypoints') +
        p9.scale_color_brewer(type='qual', palette='Set1') +
        p9.theme_bw()
    )
    save_plot(plot_speed_accuracy, OUTPUT_PLOT_DIR, 'topview_speed_accuracy.png')
    
    # Plot 4: RMSE Comparison
    plot_rmse = (
        p9.ggplot(rmse_df, p9.aes(x='Model', y='Average RMSE', fill='Model')) +
        p9.geom_bar(stat='identity') +
        p9.coord_flip() +
        p9.labs(x='Model', y='Average RMSE (pixels)') +
        p9.ggtitle('Average RMSE for Each Model') +
        p9.scale_color_brewer(type='qual', palette='Set1') +
        p9.theme_bw()
    )
    save_plot(plot_rmse, OUTPUT_PLOT_DIR, 'topview_rmse_keypoints.png')


if __name__ == "__main__":
    main()
