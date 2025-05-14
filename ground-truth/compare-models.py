'''
Script used to compare DLC, mmpose models, and ground truth.
Calculates PCK metrics, pixel errors, and RMSE.
Requires all input CSV files to be in the common format from upstream scripts.
Produces comparison plots.
'''
import pandas as pd
import numpy as np
import plotnine as p9
import os
import sys # For sys.exit()
from models_utils import (
    read_in_data,
    read_in_dlc,
    nose_butt_extract,
    maze_corners_extract,
    get_gt_body_lengths,
    compute_pck_for_thresholds,
    compute_pck_for_kpt_distance,
    calculate_rmse,
    calculate_all_metrics,
    save_plot,
    load_all_models,
    create_comparison_plots
)

# --- Configuration ---
# Adjust these paths and parameters as needed
BASE_DATA_DIR = '/projects/kumar-lab/choij/maze-gt-evaluation/gt-data-frames/'
OUTPUT_PLOT_DIR = '/projects/kumar-lab/choij/maze-gt-evaluation/plots/'
OUTPUT_CSV_DIR = '/projects/kumar-lab/choij/maze-gt-evaluation/pck_csv/' # Added CSV output path
GT_FILE = os.path.join(BASE_DATA_DIR, 'gt_all_data.csv')

# Define models, their data files, loading functions, and speeds (FPS)
MODEL_CONFIGS = [
    # Order: bu_dekr, td_defdetr_deeppose, td_defdetr_hrnet, td_retinanet_deeppose,
    #        td_retinanet_hrnet, td_yolo_deeppose, td_yolo_hrnet, dlc, sleap
    {'name': 'bu_dekr', 'file': 'bu_dekr_mmpose_all_data.csv', 'speed': 11.74, 'loader': read_in_data},
    {'name': 'td_defdetr_deeppose', 'file': 'td_defdetr_deeppose_mmpose_all_data.csv', 'speed': 15.66, 'loader': read_in_data},
    {'name': 'td_defdetr_hrnet', 'file': 'td_defdetr_hrnet_mmpose_all_data.csv', 'speed': 8.27, 'loader': read_in_data},
    {'name': 'td_retinanet_deeppose', 'file': 'td_retinanet_deeppose_mmpose_all_data.csv', 'speed': 13.68, 'loader': read_in_data},
    {'name': 'td_retinanet_hrnet', 'file': 'td_retinanet_hrnet_mmpose_all_data.csv', 'speed': 7.39, 'loader': read_in_data},
    {'name': 'td_yolo_deeppose', 'file': 'td_yolo_deeppose_mmpose_all_data.csv', 'speed': 26.14, 'loader': read_in_data},
    {'name': 'td_yolo_hrnet', 'file': 'td_yolo_hrnet_mmpose_all_data.csv', 'speed': 9.71, 'loader': read_in_data},
    {'name': 'dlc', 'file': 'dlc_all_data.csv', 'speed': 42.21, 'loader': read_in_dlc},
    {'name': 'sleap', 'file': 'sleap_all_data.csv', 'speed': 52.77, 'loader': read_in_data},
]

# Define analysis parameters
PCK_THRESHOLDS = np.arange(0.1, 1.1, 0.1) # Body length percentage thresholds
PIXEL_THRESHOLDS = np.arange(10, 110, 10) # Pixel distance thresholds
SPEED_PCK_THRESHOLD = 0.5 # PCK threshold used for speed vs accuracy plot

# --- Helper Functions ---

# Removed local create_pck_plot function definition (was lines 53-80)

# --- Main Script Logic ---
def main():
    """Runs the main workflow for comparing model performance.

    Loads ground truth and model data, calculates various metrics (PCK, RMSE),
    enforces plot ordering, generates comparison plots using plotnine,
    and saves the plots to the specified output directory.
    Exits if critical data (GT, models) cannot be loaded or no metrics
    can be calculated.
    """
    # Load GT data
    try:
        final_gt = read_in_data(GT_FILE)
        print(f"Loaded ground truth data from {GT_FILE}")
        if final_gt.empty:
            print("Error: Ground truth data is empty. Exiting.")
            sys.exit(1)
    except FileNotFoundError:
         print(f"Error: Ground truth file not found at {GT_FILE}. Exiting.")
         sys.exit(1)
    except Exception as e:
        print(f"Error loading ground truth data from {GT_FILE}: {e}. Exiting.")
        sys.exit(1)

    # Load Model Data
    all_models_data = load_all_models(MODEL_CONFIGS, BASE_DATA_DIR)
    if not all_models_data:
         print("Error: No model data could be loaded successfully. Exiting.")
         sys.exit(1)

    # Calculate Metrics
    print("\nCalculating metrics...")
    pck_df, pixel_df, pixel_mc_df, rmse_df = calculate_all_metrics(
        final_gt, all_models_data, MODEL_CONFIGS, PCK_THRESHOLDS, PIXEL_THRESHOLDS
    )

    if pck_df.empty and pixel_df.empty and pixel_mc_df.empty and rmse_df.empty:
         print("\nError: No metrics could be calculated for any model. Check data alignment and content. Exiting.")
         sys.exit(1)
    else:
        print("Metrics calculation finished.")

    # --- Enforce Plot Order --- 
    # Convert 'Model' column to categorical with specified order for consistent plotting
    model_order = [config['name'] for config in MODEL_CONFIGS]
    
    try:
        if not pck_df.empty:
            pck_df['Model'] = pd.Categorical(pck_df['Model'], categories=model_order, ordered=True)
        if not pixel_df.empty:
             pixel_df['Model'] = pd.Categorical(pixel_df['Model'], categories=model_order, ordered=True)
        if not pixel_mc_df.empty:
             pixel_mc_df['Model'] = pd.Categorical(pixel_mc_df['Model'], categories=model_order, ordered=True)
        if not rmse_df.empty:
             rmse_df['Model'] = pd.Categorical(rmse_df['Model'], categories=model_order, ordered=True)
             # Sort rmse_df by the categorical model order for the RMSE plot
             rmse_df = rmse_df.sort_values('Model')

        print(f"Enforced plot order: {model_order}")
    except KeyError: 
        print("Warning: Could not find 'Model' column in one or more DataFrames to enforce categorical order.")
    except Exception as e:
        print(f"Warning: An error occurred while enforcing plot order: {e}")

    # --- Save Metrics DataFrames ---
    print("\nSaving calculated metrics to CSV...")
    try:
        # Ensure CSV output directory exists
        os.makedirs(OUTPUT_CSV_DIR, exist_ok=True)
        
        if not pck_df.empty:
            pck_df.to_csv(os.path.join(OUTPUT_CSV_DIR, 'results_maze_pck_rel.csv'), index=False)
            print(f"  Saved: {os.path.join(OUTPUT_CSV_DIR, 'results_maze_pck_rel.csv')}")
        if not pixel_df.empty:
            pixel_df.to_csv(os.path.join(OUTPUT_CSV_DIR, 'results_maze_pck_abs.csv'), index=False)
            print(f"  Saved: {os.path.join(OUTPUT_CSV_DIR, 'results_maze_pck_abs.csv')}")
        if not pixel_mc_df.empty:
            pixel_mc_df.to_csv(os.path.join(OUTPUT_CSV_DIR, 'results_maze_pck_abs_mc.csv'), index=False)
            print(f"  Saved: {os.path.join(OUTPUT_CSV_DIR, 'results_maze_pck_abs_mc.csv')}")
        if not rmse_df.empty:
            rmse_df.to_csv(os.path.join(OUTPUT_CSV_DIR, 'results_maze_rmse.csv'), index=False)
            print(f"  Saved: {os.path.join(OUTPUT_CSV_DIR, 'results_maze_rmse.csv')}")
    except Exception as e:
        print(f"Error saving metrics DataFrames: {e}")
        
    # --- Create and Save Plots ---
    print("\nGenerating and saving plots...")

    # --- Use Central Plotting Function --- 
    create_comparison_plots(
        pck_df=pck_df, # Relative PCK (nose-butt)
        pixel_df=pixel_df, # Absolute PCK (nose-butt)
        rmse_df=rmse_df, # RMSE (needs Speed column)
        model_configs=MODEL_CONFIGS, # For ordering and speed map
        output_dir=OUTPUT_PLOT_DIR,
        filename_prefix="maze", # Updated prefix
        plot_title_prefix="Model Comparison (Maze)", # Updated title prefix
        speed_pck_threshold=SPEED_PCK_THRESHOLD,
        pck_y_limits=(0.5, 1.0) # Adjust y-limit as needed, original was (0.5, 1.0)
    )

    # --- Plot Maze Corner PCK Separately (as it's specific to this script) ---
    if not pixel_mc_df.empty:
        try:
            # Ensure model order is applied to this df as well
            pixel_mc_df['Model'] = pd.Categorical(pixel_mc_df['Model'], categories=model_order, ordered=True)
            pixel_mc_df = pixel_mc_df.sort_values('Model')
            
            # Recreate the maze corner plot logic locally
            plot_mc_pixel = (
                 p9.ggplot(pixel_mc_df, p9.aes(x='Threshold', y='PCK', color='Model')) +
                 p9.geom_line() +
                 p9.geom_point() +
                 p9.scale_y_continuous(limits=(0.5, 1.0)) + # Match other PCK plots
                 p9.labs(x='Threshold (Pixels)', y='PCK') +
                 p9.ggtitle('PCK vs. Pixel Distance Threshold (Maze Corners)') +
                 p9.scale_color_brewer(type='qual', palette='Set1') +
                 p9.theme_bw()
            )
            # Keep the specific filename for this plot
            save_plot(plot_mc_pixel, OUTPUT_PLOT_DIR, 'maze_comparison_pixel_maze_corners.png')
        except Exception as e:
            print(f"Error creating or saving Maze Corner PCK plot: {e}")
    else:
         print("Skipping Maze Corner PCK plot due to lack of data.")

    print("\nScript finished.")

if __name__ == "__main__":
    main()

