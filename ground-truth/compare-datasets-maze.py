"""
This script compares the performance of different models across different datasets on the maze dataset gt.
It generates plots for relative PCK, absolute PCK, and RMSE for each model and dataset combination.
"""
# Produces: Figure 2 (cross-dataset maze: Maze / Topview / Maze+Topview trained).
# Depends on metric CSVs from compare-models.py and compare-topview-maze.py — run those first.
import pandas as pd
import numpy as np
import plotnine as p9
import os
import sys
from models_utils import save_plot, read_in_data, read_in_dlc, nose_butt_extract, calculate_pixel_error, compute_pck_for_thresholds, get_gt_body_lengths # Import save_plot utility and additional functions

# -----------------------------------------------------------------------
# NOTE: Paths below are set to the internal cluster paths used during the
# experiments described in the paper. Update these to point to your local
# data if adapting this script for another environment.
# -----------------------------------------------------------------------

# --- Configuration ---
CSV_DIR = '/projects/kumar-lab/choij/maze-gt-evaluation/pck_csv/'
OUTPUT_PLOT_DIR = '/projects/kumar-lab/choij/maze-gt-evaluation/plots/'

# --- Define Models and Datasets to Compare ---

# Models you want to include in the Maze comparison plots
# Should match models present in the results_maze_* CSVs
MODELS_TO_COMPARE = [
    'td_defdetr_hrnet',
    'td_defdetr_deeppose',
    'td_retinanet_hrnet',
    'td_retinanet_deeppose',
    'td_yolo_hrnet',
    'td_yolo_deeppose',
    'bu_dekr',
    # 'superanimals' # Not included for Maze
]

# Model name mapping for facet labels (replace underscores with spaces)
MODEL_LABELS = {
    'bu_dekr': 'BU\nDEKR\n',
    'td_defdetr_hrnet': 'TD\nDef-DETR\nHRNet',
    'td_defdetr_deeppose': 'TD\nDef-DETR\nDeepPose',
    'td_retinanet_hrnet': 'TD\nRetinaNet\nHRNet',
    'td_retinanet_deeppose': 'TD\nRetinaNet\nDeepPose',
    'td_yolo_hrnet': 'TD\nYOLO\nHRNet',
    'td_yolo_deeppose': 'TD\nYOLO\nDeepPose',
    'superanimals': 'Superanimals',
    'dlc': 'DLC',
    'sleap': 'SLEAP'
}

# Dataset identifiers corresponding to the suffixes used in the saved Maze CSV filenames
# and descriptive names for the plot legend
DATASET_MAPPING = {
    'maze': 'Maze Trained',                      # results_maze_*.csv
    'topview_on_maze': 'Topview Trained',        # results_topview_on_maze_*.csv
    'maze-topview_on_maze': 'Maze+Topview Trained', # results_maze-topview_on_maze_*.csv
}

# --- Color Schemes and Styling ---

# Model colors for single panel plots (Set1 palette)
MODEL_COLORS = {
    'bu_dekr': '#e41a1c',
    'td_defdetr_deeppose': '#4daf4a',
    'td_defdetr_hrnet': '#377eb8',
    'td_retinanet_deeppose': '#ff7f00',
    'td_retinanet_hrnet': '#984ea3',
    'td_yolo_deeppose': '#f781bf',
    'td_yolo_hrnet': '#a65628',
    'dlc': '#bfa900',
    'sleap': '#000000'
}

# Dataset colors for faceted plots
DATASET_COLORS = {
    'Maze Trained': '#8b5a96',
    'Maze+Topview Trained': '#20b2aa',
    'Topview Trained': '#8b0000'
}

# Common theme settings
COMMON_THEME = p9.theme_bw() + p9.theme(
    axis_text_x=p9.element_text(size=9, family='sans-serif'),
    axis_text_y=p9.element_text(size=9, family='sans-serif'),
    axis_title_x=p9.element_text(size=10, family='sans-serif'),
    axis_title_y=p9.element_text(size=10, family='sans-serif'),
    plot_title=p9.element_text(size=11, family='sans-serif'),
    legend_title=p9.element_text(size=10, family='sans-serif'),
    legend_text=p9.element_text(size=9, family='sans-serif'),
    strip_text=p9.element_text(size=7, angle=0, hjust=0.5, color='white', family='sans-serif'),
    strip_background=p9.element_rect(fill='grey'),
    panel_border=p9.element_rect(color='black', size=1),
    panel_grid_major=p9.element_line(color='grey', alpha=0.3),
    panel_grid_minor=p9.element_blank()
)

# Single panel theme (no legend, larger axis titles)
SINGLE_PANEL_THEME = COMMON_THEME + p9.theme(
    figure_size=(3, 3),
    axis_title_x=p9.element_text(size=14, family='sans-serif'),
    axis_title_y=p9.element_text(size=14, family='sans-serif'),
    legend_position='none'
)

# Faceted plot theme
FACETED_THEME = COMMON_THEME + p9.theme(
    figure_size=(6, 2),
    legend_position='none',
    strip_text=p9.element_text(size=8, angle=0, hjust=0.5, color='white', family='sans-serif', weight='normal', margin={'t': 2, 'b': 2}),
    strip_background=p9.element_rect(fill='grey', size=1)
)

# --- Main Comparison Logic ---

def main():
    print(f"Starting cross-dataset comparison for models: {MODELS_TO_COMPARE}")
    print(f"Using datasets: {list(DATASET_MAPPING.keys())}")

    # Ensure output plot directory exists
    os.makedirs(OUTPUT_PLOT_DIR, exist_ok=True)

    # --- Load ALL relevant data first --- 
    all_pck_rel_dfs = []
    all_pck_abs_dfs = []
    all_rmse_dfs = []

    # Create extended model list for data loading (includes SLEAP and DLC)
    all_models_for_loading = MODELS_TO_COMPARE + ['sleap', 'dlc']

    for dataset_id, dataset_name in DATASET_MAPPING.items():
        print(f"\n--- Loading data for dataset: {dataset_id} ({dataset_name}) ---")

        # Construct file paths
        pck_rel_file = os.path.join(CSV_DIR, f'results_{dataset_id}_pck_rel.csv')
        pck_abs_file = os.path.join(CSV_DIR, f'results_{dataset_id}_pck_abs.csv')
        rmse_file = os.path.join(CSV_DIR, f'results_{dataset_id}_rmse.csv')

        # Load Relative PCK data
        try:
            df = pd.read_csv(pck_rel_file)
            # Filter for models we want to compare (including SLEAP and DLC for single panel plot)
            filtered_df = df[df['Model'].isin(all_models_for_loading)].copy()
            if not filtered_df.empty:
                filtered_df['Dataset'] = dataset_name # Add dataset label
                all_pck_rel_dfs.append(filtered_df)
                print(f"    Loaded Relative PCK data ({len(filtered_df)} rows for {len(filtered_df['Model'].unique())} models)")
            else:
                 print(f"    Warning: No data found for specified models in {pck_rel_file}")
        except FileNotFoundError:
            print(f"    Warning: File not found - {pck_rel_file}")
        except Exception as e:
            print(f"    Error loading {pck_rel_file}: {e}")

        # Load Absolute PCK data
        try:
            df = pd.read_csv(pck_abs_file)
            filtered_df = df[df['Model'].isin(all_models_for_loading)].copy()
            if not filtered_df.empty:
                filtered_df['Dataset'] = dataset_name
                all_pck_abs_dfs.append(filtered_df)
                print(f"    Loaded Absolute PCK data ({len(filtered_df)} rows for {len(filtered_df['Model'].unique())} models)")
            else:
                 print(f"    Warning: No data found for specified models in {pck_abs_file}")
        except FileNotFoundError:
            print(f"    Warning: File not found - {pck_abs_file}")
        except Exception as e:
             print(f"    Error loading {pck_abs_file}: {e}")

        # Load RMSE data
        try:
            df = pd.read_csv(rmse_file)
            filtered_df = df[df['Model'].isin(all_models_for_loading)].copy()
            if not filtered_df.empty:
                filtered_df['Dataset'] = dataset_name
                all_rmse_dfs.append(filtered_df)
                print(f"    Loaded RMSE data ({len(filtered_df)} rows for {len(filtered_df['Model'].unique())} models)")
            else:
                 print(f"    Warning: No data found for specified models in {rmse_file}")
        except FileNotFoundError:
             print(f"    Warning: File not found - {rmse_file}")
        except Exception as e:
             print(f"    Error loading {rmse_file}: {e}")

    # --- Aggregate data across all datasets and models ---
    if not all_pck_rel_dfs:
        print("\nError: No relative PCK data loaded for any specified model/dataset combination. Cannot generate plots.")
        sys.exit(1)

    all_models_pck_rel_agg = pd.concat(all_pck_rel_dfs, ignore_index=True)
    all_models_pck_abs_agg = pd.concat(all_pck_abs_dfs, ignore_index=True) if all_pck_abs_dfs else pd.DataFrame()
    all_models_rmse_agg = pd.concat(all_rmse_dfs, ignore_index=True) if all_rmse_dfs else pd.DataFrame()

    # --- Prepare for Plotting --- 
    print("\nPreparing data for plotting...")
    # Order Models and Datasets
    model_order = MODELS_TO_COMPARE
    dataset_order = list(DATASET_MAPPING.values())

    def enforce_order(df, col, order):
         """
         This function enforces the order of the models and datasets in the dataframe.
         Args:
             df (pd.DataFrame): The dataframe to enforce the order on.
             col (str): The column to enforce the order on.
             order (list): The order of the models and datasets.
         Returns:
             pd.DataFrame: The dataframe with the models and datasets in the specified order.
         """
         if not df.empty and col in df.columns:
              # Filter out unexpected values before setting category
              df = df[df[col].isin(order)]
              if not df.empty:
                  df[col] = pd.Categorical(df[col], categories=order, ordered=True)
         return df

    all_models_pck_rel_agg = enforce_order(all_models_pck_rel_agg, 'Model', model_order)
    all_models_pck_rel_agg = enforce_order(all_models_pck_rel_agg, 'Dataset', dataset_order)

    all_models_pck_abs_agg = enforce_order(all_models_pck_abs_agg, 'Model', model_order)
    all_models_pck_abs_agg = enforce_order(all_models_pck_abs_agg, 'Dataset', dataset_order)

    all_models_rmse_agg = enforce_order(all_models_rmse_agg, 'Model', model_order)
    all_models_rmse_agg = enforce_order(all_models_rmse_agg, 'Dataset', dataset_order)

    # --- Generate and Save Combined Plots --- 
    print("\nGenerating combined plots...")

    # Plot 1: Relative PCK (Faceted by Model)
    if not all_models_pck_rel_agg.empty:
        try:
            plot_rel = (
                 p9.ggplot(all_models_pck_rel_agg, p9.aes(x='Threshold', y='PCK', color='Dataset', shape='Dataset')) +
                 p9.geom_line(size=0.6, alpha=0.6) +
                 p9.geom_point(size=1.7, alpha=0.8, fill='none', stroke=0.7) +
                 p9.facet_wrap('~ Model', ncol=7, labeller=p9.labeller(Model=lambda x: MODEL_LABELS.get(x, x))) + # Create panel per model
                 p9.scale_y_continuous(limits=(0, 1), breaks=np.arange(0, 1.1, 0.2)) + 
                 p9.scale_x_continuous(limits=(0, 1), breaks=[0, 1], labels=[0, 1]) +
                 p9.labs(x='Threshold (% Body Length)', y='PCK', color='', shape='') + # Removed legend title
                 p9.scale_color_manual(values=DATASET_COLORS) +
                 p9.scale_shape_manual(values={
                     'Maze Trained': 'x',
                     'Maze+Topview Trained': 'D',
                     'Topview Trained': '+'
                 }) +
                 FACETED_THEME
            )
            save_plot(plot_rel, OUTPUT_PLOT_DIR, 'cross_dataset_all_models_pck_rel.svg', dpi=300)
            print(f"  Saved: cross_dataset_all_models_pck_rel.svg")
        except Exception as e:
            print(f"    Error creating Relative PCK plot: {e}")
    else:
        print("    Skipping Relative PCK plot: No data.")

    # Plot 2: Absolute PCK (Faceted by Model)
    if not all_models_pck_abs_agg.empty:
        try:
            plot_abs = (
                 p9.ggplot(all_models_pck_abs_agg, p9.aes(x='Threshold', y='PCK', color='Dataset')) +
                 p9.geom_line(size=1.5, alpha=0.6) +
                 p9.geom_point(size=2, alpha=0.6) +
                 p9.facet_wrap('~ Model', ncol=7, labeller=p9.labeller(Model=lambda x: MODEL_LABELS.get(x, x))) + # Create panel per model
                 p9.scale_y_continuous(limits=(0, 1), breaks=np.arange(0, 1.1, 0.2)) + 
                 p9.scale_x_continuous(breaks=[0, 0.5, 1]) +
                 p9.labs(x='Threshold (Pixels)', y='PCK', color='') +
                 p9.scale_color_manual(values=DATASET_COLORS) +
                 FACETED_THEME
            )
            save_plot(plot_abs, OUTPUT_PLOT_DIR, 'cross_dataset_all_models_pck_abs.svg', dpi=300)
            print(f"  Saved: cross_dataset_all_models_pck_abs.svg")
        except Exception as e:
            print(f"    Error creating Absolute PCK plot: {e}")
    else:
        print("    Skipping Absolute PCK plot: No data.")

    # Plot 3: RMSE (Faceted by Model)
    if not all_models_rmse_agg.empty and 'Average RMSE' in all_models_rmse_agg.columns:
        # Ensure RMSE is numeric
        all_models_rmse_agg['Average RMSE'] = pd.to_numeric(all_models_rmse_agg['Average RMSE'], errors='coerce')
        all_models_rmse_agg.dropna(subset=['Average RMSE'], inplace=True)
        
        if not all_models_rmse_agg.empty:
             try:
                  plot_rmse = (
                       p9.ggplot(all_models_rmse_agg, p9.aes(x='Dataset', y='Average RMSE', fill='Dataset')) +
                       p9.geom_bar(stat='identity', show_legend=False) +
                       p9.facet_wrap('~ Model', ncol=7, labeller=p9.labeller(Model=lambda x: MODEL_LABELS.get(x, x))) + 
                       p9.labs(x='Training Dataset', y='Average RMSE (pixels)') +
                       p9.scale_fill_manual(values=DATASET_COLORS) +
                       p9.theme_bw() +
                       FACETED_THEME + p9.theme(
                           axis_text_x=p9.element_text(angle=45, hjust=1, size=9, family='sans-serif'),
                           axis_title_x=p9.element_text(size=16, family='sans-serif'),
                           axis_title_y=p9.element_text(size=16, family='sans-serif')
                       )
                  )
                  save_plot(plot_rmse, OUTPUT_PLOT_DIR, 'cross_dataset_all_models_rmse.svg', dpi=300)
                  print(f"  Saved: cross_dataset_all_models_rmse.svg")
             except Exception as e:
                  print(f"    Error creating RMSE plot: {e}")
        else:
             print("    Skipping RMSE plot: No numeric RMSE data.")
    else:
        print("    Skipping RMSE plot: No data or 'Average RMSE' column missing.")

    print("\nCross-dataset comparison finished.")

    # --- Additional Plot: Maze on Maze GT Evaluation ---
    print("\nGenerating Maze on Maze GT evaluation plot...")
    
    # Filter existing data for Maze on Maze evaluation
    if not all_pck_rel_dfs:
        print("    Skipping Maze on Maze plot: No data available.")
    else:
        try:
            # Combine all data and filter for Maze on Maze
            all_data = pd.concat(all_pck_rel_dfs, ignore_index=True)
            maze_on_maze_data = all_data[all_data['Dataset'] == 'Maze Trained'].copy()
            
            # Create extended model list for single panel plot (includes SLEAP and DLC)
            extended_models = [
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
            # Change model order for legend: HRNet before DeepPose
            custom_model_order = extended_models
            maze_on_maze_data['Model'] = pd.Categorical(maze_on_maze_data['Model'], categories=custom_model_order, ordered=True)
            
            plot_maze_regions = (
                p9.ggplot(maze_on_maze_data, p9.aes(x='Threshold', y='PCK', color='Model')) +
                p9.geom_line(size=2, alpha=0.7) +
                p9.geom_point(size=2, alpha=0.7) +
                p9.scale_y_continuous(limits=(0.4, 1.0), breaks=np.arange(0.4, 1.1, 0.1)) +
                p9.scale_x_continuous(breaks=[0, 0.25, 0.5, 0.75, 1]) +
                p9.labs(x='Threshold (% Body Length)', y='PCK', color='', title='Model Accuracy') +
                p9.scale_color_manual(values=MODEL_COLORS, labels=lambda x: [MODEL_LABELS.get(val, val) for val in x]) +
                p9.guides(color=p9.guide_legend(nrow=2)) +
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
            save_plot(plot_maze_regions, OUTPUT_PLOT_DIR, 'maze_on_maze_gt_evaluation.svg', dpi=300)
            save_plot(plot_maze_regions, OUTPUT_PLOT_DIR, 'maze_on_maze_gt_evaluation.pdf', dpi=300)
            print(f"  Saved: maze_on_maze_gt_evaluation.svg")
            print(f"  Saved: maze_on_maze_gt_evaluation.pdf")
        except Exception as e:
            print(f"    Error creating Maze on Maze plot: {e}")

    # --- Additional Plot: Maze on Maze GT Evaluation with Pixel Thresholds ---
    print("\nGenerating Maze on Maze GT evaluation plot with pixel thresholds...")
    
    # Filter existing data for Maze on Maze evaluation with pixel thresholds
    if not all_pck_abs_dfs:
        print("    Skipping Maze on Maze pixel plot: No absolute PCK data available.")
    else:
        try:
            # Combine all absolute PCK data and filter for Maze on Maze
            all_abs_data = pd.concat(all_pck_abs_dfs, ignore_index=True)
            maze_on_maze_abs_data = all_abs_data[all_abs_data['Dataset'] == 'Maze Trained'].copy()
            
            if not maze_on_maze_abs_data.empty:
                # Filter for extended models and enforce order
                maze_on_maze_abs_data = maze_on_maze_abs_data[maze_on_maze_abs_data['Model'].isin(extended_models)].copy()
                maze_on_maze_abs_data = enforce_order(maze_on_maze_abs_data, 'Model', extended_models)
                
                plot_maze_pixel = (
                    p9.ggplot(maze_on_maze_abs_data, p9.aes(x='Threshold', y='PCK', color='Model', fill='Model')) +
                    p9.geom_line(size=2, alpha=0.7) +
                    p9.geom_point(size=2, alpha=0.7, stroke=1.2) +
                    p9.scale_y_continuous(limits=(0.4, 1.0), breaks=np.arange(0.4, 1.1, 0.1)) +
                    p9.labs(x='Threshold (Pixels)', y='PCK', color='', title='Maze Trained Models Performance (Pixel Thresholds)') +
                    p9.scale_fill_manual(values=MODEL_COLORS, labels=lambda x: [MODEL_LABELS.get(val, val) for val in x]) +
                    p9.scale_color_manual(values=MODEL_COLORS) +
                    SINGLE_PANEL_THEME + p9.theme(
                        axis_title_x=p9.element_text(size=16, family='sans-serif'),
                        axis_title_y=p9.element_text(size=16, family='sans-serif'),
                        plot_title=p9.element_text(size=16, family='sans-serif')
                    )
                )
                save_plot(plot_maze_pixel, OUTPUT_PLOT_DIR, 'maze_on_maze_gt_evaluation_pixel.svg', dpi=300)
                save_plot(plot_maze_pixel, OUTPUT_PLOT_DIR, 'maze_on_maze_gt_evaluation_pixel.pdf', dpi=300)
                print(f"  Saved: maze_on_maze_gt_evaluation_pixel.svg")
                print(f"  Saved: maze_on_maze_gt_evaluation_pixel.pdf")
            else:
                print("    Skipping Maze on Maze pixel plot: No Maze Trained absolute PCK data found.")
        except Exception as e:
            print(f"    Error creating Maze on Maze pixel plot: {e}")

if __name__ == "__main__":
    main() 