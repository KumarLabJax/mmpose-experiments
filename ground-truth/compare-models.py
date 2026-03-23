'''
Script used to compare DLC, mmpose models, and ground truth.
Calculates PCK metrics, pixel errors, and RMSE.
Requires all input CSV files to be in the common format from upstream scripts.
Produces comparison plots.
'''
# Produces: Figure 1 B/C/D (maze model comparison, PCK curves, speed vs accuracy).
# Also writes metric CSVs (results_maze_*.csv) read by compare-datasets-maze.py.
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

# -----------------------------------------------------------------------
# NOTE: Paths below are set to the internal cluster paths used during the
# experiments described in the paper. Update these to point to your local
# data if adapting this script for another environment.
# -----------------------------------------------------------------------

# --- Configuration ---
# Adjust these paths and parameters as needed
BASE_DATA_DIR = '/projects/kumar-lab/choij/maze-gt-evaluation/gt-data-frames/'
OUTPUT_PLOT_DIR = '/projects/kumar-lab/choij/maze-gt-evaluation/plots/'
OUTPUT_CSV_DIR = '/projects/kumar-lab/choij/maze-gt-evaluation/pck_csv/' # Added CSV output path
GT_FILE = os.path.join(BASE_DATA_DIR, 'gt_all_data.csv')

# Inference speed (FPS) was measured on an NVIDIA V100 GPU. We report FPS
# alongside PCK to show trade-offs between accuracy and throughput relevant
# for large-scale inference.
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
    model_order = [
        'td_defdetr_hrnet',
        'td_defdetr_deeppose',
        'td_retinanet_hrnet',
        'td_retinanet_deeppose',
        'td_yolo_hrnet',
        'td_yolo_deeppose',
        'bu_dekr',
        'dlc',
        'sleap'
    ]
    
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
        
    # --- Within/Outside Maze Analysis ---
    print("\nGenerating Within/Outside Maze analysis...")
    
    # Load metadata with maze region information
    metadata_path = "/projects/kumar-lab/choij/maze-gt-evaluation/gt-data-frames/metadata_frames.csv"
    try:
        metadata = pd.read_csv(metadata_path)
        print(f"    Loaded metadata with maze region information from {metadata_path}")
        print(f"    Available columns: {list(metadata.columns)}")
        print(f"    Maze region values: {metadata['maze'].unique()}")
        
        # Add framenumber column to metadata (frame000, frame001, etc.)
        metadata_with_framenumber = metadata.copy()
        metadata_with_framenumber['framenumber'] = [f'frame{str(i).zfill(3)}' for i in range(len(metadata_with_framenumber))]
        print(f"    Added framenumber column to metadata (frame000 to frame{str(len(metadata_with_framenumber)-1).zfill(3)})")
        
        # Create a mapping from frame to maze region
        frame_to_maze = dict(zip(metadata_with_framenumber['framenumber'], metadata_with_framenumber['maze']))
        
        # Separate the existing PCK data by maze regions
        within_maze_results = []
        outside_maze_results = []
        
        # Process the existing PCK data
        if not pck_df.empty:
            print("    Processing existing PCK data for maze regions...")
            
            # Extract nose-butt keypoints from GT to get frame information
            gt_nb = nose_butt_extract(final_gt)
            
            # Create a mapping from frame to maze region for each keypoint
            frame_keypoint_to_maze = {}
            for _, row in gt_nb.iterrows():
                frame_keypoint_to_maze[(row['frame'], row['keypoint'])] = frame_to_maze.get(row['frame'], 'unknown')
            
            # For each model and threshold, calculate separate PCK for within/outside maze
            for model_name in pck_df['Model'].unique():
                print(f"      Processing {model_name} for maze regions...")
                
                # Get model data
                model_data = all_models_data[model_name]
                model_nb = nose_butt_extract(model_data)
                
                # Merge GT and model data
                merged = pd.merge(gt_nb, model_nb, on=['frame', 'keypoint'], suffixes=('_gt', '_pred'))
                
                # Add maze region information
                merged['maze_region'] = merged.apply(lambda row: frame_keypoint_to_maze.get((row['frame'], row['keypoint']), 'unknown'), axis=1)
                
                # Separate within and outside maze data
                within_maze_data = merged[merged['maze_region'] == 'in'].copy()
                outside_maze_data = merged[merged['maze_region'] == 'out'].copy()
                
                print(f"        Within maze data points: {len(within_maze_data)}")
                print(f"        Outside maze data points: {len(outside_maze_data)}")
                
                # Calculate PCK for each threshold for within maze
                if not within_maze_data.empty:
                    for threshold in PCK_THRESHOLDS:
                        # Calculate errors for within maze data
                        errors = []
                        for _, row in within_maze_data.iterrows():
                            if pd.notna(row['pos_x_pred']) and pd.notna(row['pos_y_pred']):
                                gt_point = np.array([row['pos_x_gt'], row['pos_y_gt']])
                                pred_point = np.array([row['pos_x_pred'], row['pos_y_pred']])
                                error = np.linalg.norm(gt_point - pred_point)
                                errors.append(error)
                            else:
                                errors.append(np.nan)
                        
                        # Calculate PCK for this threshold
                        if len(errors) > 0:
                            # Get body lengths for within maze frames
                            within_frames = within_maze_data['frame'].unique()
                            within_body_lengths = []
                            for frame in within_frames:
                                frame_gt = final_gt[final_gt['frame'] == frame]
                                if len(frame_gt) >= 2:  # Need at least nose and butt
                                    nose_data = frame_gt[frame_gt['keypoint'] == 'nose']
                                    butt_data = frame_gt[frame_gt['keypoint'] == 'butt']
                                    if not nose_data.empty and not butt_data.empty:
                                        body_length = np.linalg.norm([
                                            nose_data.iloc[0]['pos_x'] - butt_data.iloc[0]['pos_x'],
                                            nose_data.iloc[0]['pos_y'] - butt_data.iloc[0]['pos_y']
                                        ])
                                        within_body_lengths.append(body_length)
                            
                            if len(within_body_lengths) > 0:
                                # Calculate PCK using the existing function
                                pck_values = compute_pck_for_thresholds(
                                    np.array(within_body_lengths), 
                                    np.array(errors), 
                                    2, 
                                    [threshold]
                                )
                                if len(pck_values) > 0 and not np.isnan(pck_values[0]):
                                    within_maze_results.append({
                                        'Threshold': threshold,
                                        'PCK': pck_values[0],
                                        'Model': model_name,
                                        'Region': 'Within Maze'
                                    })
                
                # Calculate PCK for each threshold for outside maze
                if not outside_maze_data.empty:
                    for threshold in PCK_THRESHOLDS:
                        # Calculate errors for outside maze data
                        errors = []
                        for _, row in outside_maze_data.iterrows():
                            if pd.notna(row['pos_x_pred']) and pd.notna(row['pos_y_pred']):
                                gt_point = np.array([row['pos_x_gt'], row['pos_y_gt']])
                                pred_point = np.array([row['pos_x_pred'], row['pos_y_pred']])
                                error = np.linalg.norm(gt_point - pred_point)
                                errors.append(error)
                            else:
                                errors.append(np.nan)
                        
                        # Calculate PCK for this threshold
                        if len(errors) > 0:
                            # Get body lengths for outside maze frames
                            outside_frames = outside_maze_data['frame'].unique()
                            outside_body_lengths = []
                            for frame in outside_frames:
                                frame_gt = final_gt[final_gt['frame'] == frame]
                                if len(frame_gt) >= 2:  # Need at least nose and butt
                                    nose_data = frame_gt[frame_gt['keypoint'] == 'nose']
                                    butt_data = frame_gt[frame_gt['keypoint'] == 'butt']
                                    if not nose_data.empty and not butt_data.empty:
                                        body_length = np.linalg.norm([
                                            nose_data.iloc[0]['pos_x'] - butt_data.iloc[0]['pos_x'],
                                            nose_data.iloc[0]['pos_y'] - butt_data.iloc[0]['pos_y']
                                        ])
                                        outside_body_lengths.append(body_length)
                            
                            if len(outside_body_lengths) > 0:
                                # Calculate PCK using the existing function
                                pck_values = compute_pck_for_thresholds(
                                    np.array(outside_body_lengths), 
                                    np.array(errors), 
                                    2, 
                                    [threshold]
                                )
                                if len(pck_values) > 0 and not np.isnan(pck_values[0]):
                                    outside_maze_results.append({
                                        'Threshold': threshold,
                                        'PCK': pck_values[0],
                                        'Model': model_name,
                                        'Region': 'Outside Maze'
                                    })
        
        # Create DataFrames for within/outside maze results
        within_df = pd.DataFrame(within_maze_results)
        outside_df = pd.DataFrame(outside_maze_results)
        combined_maze_df = pd.concat([within_df, outside_df], ignore_index=True)
        
        if not combined_maze_df.empty:
            # Enforce model order
            combined_maze_df['Model'] = pd.Categorical(combined_maze_df['Model'], categories=model_order, ordered=True)
            
            # Save the within/outside maze results
            combined_maze_df.to_csv(os.path.join(OUTPUT_CSV_DIR, 'results_maze_pck_rel_regions.csv'), index=False)
            print(f"    Saved: {os.path.join(OUTPUT_CSV_DIR, 'results_maze_pck_rel_regions.csv')}")
            
            # Create within/outside maze plots
            print("    Creating within/outside maze plots...")
            
            # Faceted plot showing within vs outside maze performance side by side
            plot_maze_regions_faceted = (
                p9.ggplot(combined_maze_df, p9.aes(x='Threshold', y='PCK', color='Model', shape='Region')) +
                p9.geom_line(size=1, alpha=0.5) +
                p9.geom_point(size=1, alpha=0.7, stroke=1.2) +
                p9.facet_wrap('~ Region', ncol=2, scales='fixed') +
                p9.scale_y_continuous(limits=(0.4, 1.0), breaks=np.arange(0.4, 1.1, 0.1)) +
                p9.scale_x_continuous(breaks=[0, 0.5, 1.0]) +
                p9.labs(x='Threshold (% Body Length)', y='PCK', color='') +
                p9.scale_color_manual(values={
                    'bu_dekr': '#e41a1c',
                    'td_defdetr_deeppose': '#4daf4a',
                    'td_defdetr_hrnet': '#377eb8',
                    'td_retinanet_deeppose': '#ff7f00',
                    'td_retinanet_hrnet': '#984ea3',
                    'td_yolo_deeppose': '#f781bf',
                    'td_yolo_hrnet': '#a65628',
                    'dlc': '#bfa900',
                    'sleap': '#000000'
                }) +
                p9.scale_shape_manual(values={'Within Maze': '^', 'Outside Maze': 'o'}) +
                p9.theme_bw() +
                p9.theme(
                    figure_size=(3, 3),
                    axis_text_x=p9.element_text(size=12, family='sans-serif'),
                    axis_text_y=p9.element_text(size=12, family='sans-serif'),
                    axis_title_x=p9.element_text(size=12, family='sans-serif'),
                    axis_title_y=p9.element_text(size=12, family='sans-serif'),
                    plot_title=p9.element_text(size=16, family='sans-serif'),
                    legend_title=p9.element_text(size=12, family='sans-serif'),
                    legend_text=p9.element_text(size=11, family='sans-serif'),
                    strip_text=p9.element_text(size=12, angle=0, hjust=0.5, color='white', family='sans-serif'),
                    strip_background=p9.element_rect(fill='grey', size=1),
                    panel_border=p9.element_rect(color='black', size=1),
                    panel_grid_major=p9.element_line(color='grey', alpha=0.3),
                    panel_grid_minor=p9.element_blank(),
                    legend_position='none'
                )
            )
            save_plot(plot_maze_regions_faceted, OUTPUT_PLOT_DIR, 'maze_performance_by_region_faceted.svg', dpi=300)
            save_plot(plot_maze_regions_faceted, OUTPUT_PLOT_DIR, 'maze_performance_by_region_faceted.pdf', dpi=300)
            print(f"    Saved: maze_performance_by_region_faceted.svg")
            print(f"    Saved: maze_performance_by_region_faceted.pdf")
            
            # Combined plot showing within vs outside maze performance on same panel
            plot_maze_regions_combined = (
                p9.ggplot(combined_maze_df, p9.aes(x='Threshold', y='PCK', color='Model', linetype='Region')) +
                p9.geom_line(size=2, alpha=0.7) +
                p9.geom_point(size=2, alpha=0.7, stroke=1.2) +
                p9.scale_y_continuous(limits=(0.4, 1.0), breaks=np.arange(0.4, 1.1, 0.1)) +
                p9.labs(x='Threshold (% Body Length)', y='PCK', color='', linetype='Maze Region', 
                       title='Within vs Outside Maze Performance') +
                p9.scale_color_manual(values={
                    'bu_dekr': '#e41a1c',
                    'td_defdetr_deeppose': '#4daf4a',
                    'td_defdetr_hrnet': '#377eb8',
                    'td_retinanet_deeppose': '#ff7f00',
                    'td_retinanet_hrnet': '#984ea3',
                    'td_yolo_deeppose': '#f781bf',
                    'td_yolo_hrnet': '#a65628',
                    'dlc': '#bfa900',
                    'sleap': '#000000'
                }) +
                p9.scale_linetype_manual(values={'Within Maze': 'solid', 'Outside Maze': 'dashed'}) +
                p9.theme_bw() +
                p9.theme(
                    figure_size=(6, 6),
                    axis_text_x=p9.element_text(size=9, family='sans-serif'),
                    axis_text_y=p9.element_text(size=9, family='sans-serif'),
                    axis_title_x=p9.element_text(size=10, family='sans-serif'),
                    axis_title_y=p9.element_text(size=10, family='sans-serif'),
                    plot_title=p9.element_text(size=11, family='sans-serif'),
                    legend_title=p9.element_text(size=10, family='sans-serif'),
                    legend_text=p9.element_text(size=9, family='sans-serif'),
                    panel_border=p9.element_rect(color='black', size=1),
                    panel_grid_major=p9.element_line(color='grey', alpha=0.3),
                    panel_grid_minor=p9.element_blank(),
                    legend_position='none'
                )
            )
            save_plot(plot_maze_regions_combined, OUTPUT_PLOT_DIR, 'maze_performance_by_region_combined.svg', dpi=300)
            save_plot(plot_maze_regions_combined, OUTPUT_PLOT_DIR, 'maze_performance_by_region_combined.pdf', dpi=300)
            print(f"    Saved: maze_performance_by_region_combined.svg")
            print(f"    Saved: maze_performance_by_region_combined.pdf")
            
            # Create within/outside maze speed vs accuracy plots
            print("    Creating within/outside maze speed vs accuracy plots...")
            
            # Get speed data from model configs
            speed_map = {config['name']: config['speed'] for config in MODEL_CONFIGS}
            
            # Create combined speed plot with both regions
            if not within_df.empty and not outside_df.empty:
                # Combine speed data from both regions
                within_speed_combined = within_df[within_df['Threshold'] == SPEED_PCK_THRESHOLD].copy()
                within_speed_combined['Speed'] = within_speed_combined['Model'].map(speed_map)
                within_speed_combined['Region'] = 'Within Maze'
                
                outside_speed_combined = outside_df[outside_df['Threshold'] == SPEED_PCK_THRESHOLD].copy()
                outside_speed_combined['Speed'] = outside_speed_combined['Model'].map(speed_map)
                outside_speed_combined['Region'] = 'Outside Maze'
                
                combined_speed_data = pd.concat([within_speed_combined, outside_speed_combined], ignore_index=True)
                combined_speed_data.dropna(subset=['Speed', 'PCK'], inplace=True)
                
                if not combined_speed_data.empty:
                    combined_speed_data['Model'] = pd.Categorical(combined_speed_data['Model'], categories=model_order, ordered=True)
                    
                    # Speed vs Accuracy plot with within/outside maze separation
                    plot_speed_accuracy_maze = (
                        p9.ggplot(combined_speed_data, p9.aes(x='Speed', y='PCK', color='Model', shape='Region')) +
                        p9.geom_line(p9.aes(group='Model'), alpha=1, size=2) +  # Add connecting lines
                        p9.geom_point(size=2, alpha=1, fill='white', stroke=1.5) +
                        p9.scale_y_continuous(limits=(0.6, 1.0), breaks=np.arange(0.6, 1.1, 0.1)) +
                        p9.labs(
                            x='Speed (fps)',
                            y=f'PCK ({SPEED_PCK_THRESHOLD * 100:.0f}% Body Length)',
                            color=None,  # Remove color legend
                            shape='Maze Region',
                            title='Speed vs Accuracy'
                        ) +
                        p9.scale_color_manual(values={
                            'bu_dekr': '#e41a1c',
                            'td_defdetr_deeppose': '#4daf4a',
                            'td_defdetr_hrnet': '#377eb8',
                            'td_retinanet_deeppose': '#ff7f00',
                            'td_retinanet_hrnet': '#984ea3',
                            'td_yolo_deeppose': '#f781bf',
                            'td_yolo_hrnet': '#a65628',
                            'dlc': '#bfa900',
                            'sleap': '#000000'
                        }, guide=False) +  # Hide color legend
                        p9.scale_shape_manual(values={'Within Maze': '^', 'Outside Maze': 'o'}) +
                        p9.theme_bw() +
                        p9.theme(
                            figure_size=(3, 3),
                            axis_text_x=p9.element_text(size=12, family='sans-serif'),
                            axis_text_y=p9.element_text(size=12, family='sans-serif'),
                            axis_title_x=p9.element_text(size=12, family='sans-serif'),
                            axis_title_y=p9.element_text(size=12, family='sans-serif'),
                            plot_title=p9.element_text(size=12, family='sans-serif'),
                            legend_title=p9.element_text(size=12, family='sans-serif'),
                            legend_text=p9.element_text(size=11, family='sans-serif'),
                            panel_border=p9.element_rect(color='black', size=1),
                            panel_grid_major=p9.element_line(color='grey', alpha=0.3),
                            panel_grid_minor=p9.element_blank(),
                            legend_position='none'
                        )
                    )
                    save_plot(plot_speed_accuracy_maze, OUTPUT_PLOT_DIR, 'maze_speed_accuracy_maze.svg', dpi=300)
                    save_plot(plot_speed_accuracy_maze, OUTPUT_PLOT_DIR, 'maze_speed_accuracy_maze.pdf', dpi=300)
                    print(f"    Saved: maze_speed_accuracy_maze.svg")
                    print(f"    Saved: maze_speed_accuracy_maze.pdf")
        else:
            print("    No data available for within/outside maze analysis.")
            
    except FileNotFoundError:
        print(f"    Error: Metadata file not found at {metadata_path}")
        print("    Skipping within/outside maze analysis.")
    except Exception as e:
        print(f"    Error in within/outside maze analysis: {e}")
        print("    Skipping within/outside maze analysis.")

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
                 p9.scale_y_continuous(limits=(0.5, 1.0), breaks=np.arange(0.5, 1.1, 0.1)) + # Match other PCK plots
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

