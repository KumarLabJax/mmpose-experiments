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
    calculate_pixel_error,
    compute_pck_for_thresholds,
    compute_pck_for_kpt_distance,
    calculate_rmse,
    calculate_all_metrics
)

# --- Configuration ---
# Adjust these paths and parameters as needed
BASE_DATA_DIR = '/projects/kumar-lab/choij/maze-gt-evaluation/gt-data-frames/'
OUTPUT_PLOT_DIR = '/projects/kumar-lab/choij/maze-gt-evaluation/plots/'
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

def create_pck_plot(df, x_col, y_col, color_col, x_label, y_label, title, palette='Set1'):
    """Creates a standard PCK line and point plot using plotnine.

    Args:
        df (pd.DataFrame): DataFrame containing the data to plot.
        x_col (str): Name of the column for the x-axis.
        y_col (str): Name of the column for the y-axis.
        color_col (str): Name of the column to use for coloring lines/points.
        x_label (str): Label for the x-axis.
        y_label (str): Label for the y-axis.
        title (str): Title for the plot.
        palette (str, optional): Color Brewer palette name. Defaults to 'Set1'.

    Returns:
        p9.ggplot | None: A plotnine ggplot object if successful, None otherwise.
    """
    if df.empty:
        print(f"Cannot create plot '{title}': Input DataFrame is empty.")
        return None
    try:
        plot = (
            p9.ggplot(df, p9.aes(x=x_col, y=y_col, color=color_col)) +
            p9.geom_line() +
            p9.geom_point() +
            p9.scale_y_continuous(limits=(0.5, 1.0)) +
            p9.labs(x=x_label, y=y_label) +
            p9.ggtitle(title) +
            p9.scale_color_brewer(type='qual', palette=palette) +
            p9.theme_bw()
        )
        return plot
    except Exception as e:
        print(f"Error creating plot '{title}': {e}")
        return None

def load_all_models(configs, base_dir):
    """Loads data for all models specified in the configuration list.

    Iterates through the model configurations, constructs file paths,
    and calls the appropriate loading function specified in the config.
    Handles FileNotFoundError and other exceptions during loading.

    Args:
        configs (list[dict]): A list of dictionaries, where each dictionary
            defines a model and contains keys: 'name' (str), 'file' (str),
            'loader' (callable).
        base_dir (str): The base directory where model data files are located.

    Returns:
        dict[str, pd.DataFrame]: A dictionary mapping model names (str) to their
            loaded pandas DataFrames. Models that failed to load are omitted.
    """
    all_models_data = {}
    for config in configs:
        model_name = config['name']
        file_path = os.path.join(base_dir, config['file'])
        loader_func = config['loader']
        try:
            all_models_data[model_name] = loader_func(file_path)
            print(f"Loaded data for {model_name} from {file_path}")
        except FileNotFoundError:
            print(f"Error: File not found for model {model_name} at {file_path}. Skipping this model.")
        except Exception as e:
             print(f"Error loading data for model {model_name} from {file_path}: {e}. Skipping this model.")
    return all_models_data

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

    # --- Create and Save Plots ---
    print("\nGenerating and saving plots...")

    # PCK vs. Body Length Threshold Plot
    plot_pck = create_pck_plot(pck_df, 'Threshold', 'PCK', 'Model',
                               'Threshold (% Body Length)', 'PCK',
                               'PCK vs. Body Length Threshold (Nose-Butt)')
    if plot_pck:
        save_plot(plot_pck, OUTPUT_PLOT_DIR, 'pck_thresholds.png')

    # PCK vs. Pixel Distance Threshold Plot (Nose-Butt)
    plot_pixel = create_pck_plot(pixel_df, 'Threshold', 'PCK', 'Model',
                                 'Threshold (Pixels)', 'PCK',
                                 'PCK vs. Pixel Distance Threshold (Nose-Butt)')
    if plot_pixel:
        save_plot(plot_pixel, OUTPUT_PLOT_DIR, 'pixel_threshold.png')

    # PCK vs. Pixel Distance Threshold Plot (Maze Corners)
    plot_mc_pixel = create_pck_plot(pixel_mc_df, 'Threshold', 'PCK', 'Model',
                                    'Threshold (Pixels)', 'PCK',
                                    'PCK vs. Pixel Distance Threshold (Maze Corners)')
    if plot_mc_pixel:
        save_plot(plot_mc_pixel, OUTPUT_PLOT_DIR, 'pixel_maze_corners.png')

    # Speed vs Accuracy Plot
    speed_plot_data = pck_df[pck_df['Threshold'] == SPEED_PCK_THRESHOLD].copy()
    if not speed_plot_data.empty:
        # Add speed data (already present in rmse_df, but let's re-add here for clarity)
        speed_map = {config['name']: config['speed'] for config in MODEL_CONFIGS}
        speed_plot_data['Speed'] = speed_plot_data['Model'].map(speed_map)
        speed_plot_data.dropna(subset=['Speed', 'PCK'], inplace=True)

        # Explicitly convert to float after dropna to avoid type issues
        if not speed_plot_data.empty:
            speed_plot_data['Speed'] = speed_plot_data['Speed'].astype(float)
            speed_plot_data['PCK'] = speed_plot_data['PCK'].astype(float)

        if not speed_plot_data.empty:
            try:
                plot_speed_accuracy = (
                    p9.ggplot(speed_plot_data, p9.aes(x='Speed', y='PCK', color='Model')) +
                    p9.geom_point(size=4) +
                    p9.scale_y_continuous(limits=(0.5, 1.0)) +
                    p9.labs(x='Speed (fps)', y=f'PCK ({SPEED_PCK_THRESHOLD})') +
                    p9.ggtitle('Speed vs. Accuracy (Nose-Butt Keypoints)') +
                    p9.scale_color_brewer(type='qual', palette='Set1') +
                    p9.theme_bw()
                )
                save_plot(plot_speed_accuracy, OUTPUT_PLOT_DIR, 'speed_accuracy.png')
            except Exception as e:
                print(f"Error creating or saving Speed vs Accuracy plot: {e}")
        else:
            print("Skipping Speed vs Accuracy plot: No models with valid speed and PCK data found at the specified threshold.")
    else:
        print(f"Skipping Speed vs Accuracy plot: No PCK data available for threshold {SPEED_PCK_THRESHOLD}.")

    # RMSE Plot
    if not rmse_df.empty:
         try:
            plot_rmse = (
                p9.ggplot(rmse_df, p9.aes(x='Model', y='Average RMSE', color='Model')) +
                p9.geom_point(size=3) +
                p9.labs(x='Model', y='Average RMSE (pixels)') +
                p9.ggtitle('Average RMSE per Model (All Keypoints)') +
                p9.scale_color_brewer(type='qual', palette='Set1') +
                p9.theme_bw() +
                p9.theme(axis_text_x=p9.element_text(angle=45, ha='right'))
            )
            save_plot(plot_rmse, OUTPUT_PLOT_DIR, 'rmse_keypoints.png')
         except Exception as e:
            print(f"Error creating or saving RMSE plot: {e}")
    else:
         print("Skipping RMSE plot due to lack of data.")

    print("\nScript finished.")

if __name__ == "__main__":
    main()

