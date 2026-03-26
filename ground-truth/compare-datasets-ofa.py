"""
This script compares the performance of different models across different datasets on the OFA dataset gt.
It generates plots for relative PCK, absolute PCK, and RMSE for each model and dataset combination.
"""
# Produces: Figure 3 (cross-dataset OFA: OFA / Topview / OFA+Topview trained).
# Depends on metric CSVs from compare-ofa-models.py — run that first.
import pandas as pd
import numpy as np
import plotnine as p9
import os
import sys
from models_utils import save_plot # Import save_plot utility

# -----------------------------------------------------------------------
# NOTE: Paths below are set to the internal cluster paths used during the
# experiments described in the paper. Update these to point to your local
# data if adapting this script for another environment.
# -----------------------------------------------------------------------

# --- Configuration ---
CSV_DIR = '/projects/kumar-lab/choij/maze-gt-evaluation/pck_csv/'
OUTPUT_PLOT_DIR = '/projects/kumar-lab/choij/maze-gt-evaluation/plots/'

# --- Define Models and Datasets to Compare ---

# Models you want to include in the OFA comparison plots
# Should match models present in the results_ofa_* CSVs
MODELS_TO_COMPARE = [
    'td_defdetr_hrnet',
    'td_defdetr_deeppose',
    'td_retinanet_hrnet',
    'td_retinanet_deeppose',
    'td_yolo_hrnet',
    'td_yolo_deeppose',
    'bu_dekr',
    # 'superanimals' # Included for OFA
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
    'superanimals': 'Superanimals'
}

# Dataset identifiers corresponding to the suffixes used in the saved OFA CSV filenames
# and descriptive names for the plot legend
DATASET_MAPPING = {
    'ofa_trained_ofa': 'OFA Trained',      # results_ofa_trained_ofa_*.csv
    'ofa_topview': 'OFA + Topview Trained', # results_ofa_topview_*.csv
    'ofa_original': 'Topview',       # results_ofa_original_*.csv

}

# --- Main Comparison Logic ---

def main():
    print(f"Starting OFA training dataset comparison for models: {MODELS_TO_COMPARE}")
    print(f"Using training datasets (dataset IDs): {list(DATASET_MAPPING.keys())}")
    
    # Ensure output plot directory exists
    os.makedirs(OUTPUT_PLOT_DIR, exist_ok=True)

    # --- Load ALL relevant data first --- 
    all_pck_rel_dfs = []
    all_pck_abs_dfs = []
    all_rmse_dfs = []

    for dataset_id, dataset_name in DATASET_MAPPING.items():
        print(f"\n--- Loading data for dataset: {dataset_id} ({dataset_name}) ---")
        
        # Construct file paths using the OFA naming convention (now with single underscore)
        pck_rel_file = os.path.join(CSV_DIR, f'results_{dataset_id}_pck_rel.csv')
        pck_abs_file = os.path.join(CSV_DIR, f'results_{dataset_id}_pck_abs.csv')
        rmse_file = os.path.join(CSV_DIR, f'results_{dataset_id}_rmse.csv')

        # Load Relative PCK data
        try:
            df = pd.read_csv(pck_rel_file)
            # Filter for models we want to compare
            filtered_df = df[df['Model'].isin(MODELS_TO_COMPARE)].copy()
            if not filtered_df.empty:
                filtered_df['Dataset'] = dataset_name # Add dataset label (using the descriptive name)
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
            filtered_df = df[df['Model'].isin(MODELS_TO_COMPARE)].copy()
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
            filtered_df = df[df['Model'].isin(MODELS_TO_COMPARE)].copy()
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
    print("\nGenerating OFA training comparison plots...")

    # Plot 1: Relative PCK (Faceted by Model)
    if not all_models_pck_rel_agg.empty:
        try:
            plot_rel = (
                 p9.ggplot(all_models_pck_rel_agg, p9.aes(x='Threshold', y='PCK', color='Dataset', shape='Dataset')) +
                 p9.geom_line(size=0.6, alpha=0.6) +
                 p9.geom_point(size=1.7, alpha=0.8, fill='none', stroke=0.7) +
                 p9.facet_wrap('~ Model', ncol=7, scales='free_x', labeller=p9.labeller(Model=lambda x: MODEL_LABELS.get(x, x))) + # Create panel per model
                 p9.scale_y_continuous(limits=(0, 1), breaks=np.arange(0, 1.1, 0.2)) +
                 p9.scale_x_continuous(limits=(0, 1), breaks=[0, 1], labels=[0, 1]) +
                 p9.labs(x='Threshold (% Body Length)', y='PCK', color='', shape='') +
                 p9.scale_color_manual(values={
                     'OFA Trained': '#8b5a96',
                     'OFA + Topview Trained': '#20b2aa', 
                     'Topview': '#8b0000'
                 }) +
                 p9.scale_shape_manual(values={
                     'OFA Trained': 'x',
                     'OFA + Topview Trained': 'D',
                     'Topview': '+'
                 }) +
                 p9.theme_bw() +
                 p9.theme(figure_size=(6, 2), 
                          axis_text_x=p9.element_text(size=9, family='sans-serif'), 
                          axis_text_y=p9.element_text(size=9, family='sans-serif'),
                          axis_title_x=p9.element_text(size=10, family='sans-serif'),
                          axis_title_y=p9.element_text(size=10, family='sans-serif'),
                          plot_title=p9.element_text(size=11, family='sans-serif'),
                          legend_title=p9.element_text(size=10, family='sans-serif'),
                          legend_text=p9.element_text(size=9, family='sans-serif'),
                          strip_text=p9.element_text(size=8, angle=0, hjust=0.5, color='white', family='sans-serif', weight='normal', margin={'t': 2, 'b': 2}),
                          strip_background=p9.element_rect(fill='grey'),
                          panel_border=p9.element_rect(color='black', size=1),
                          panel_grid_major=p9.element_line(color='grey', alpha=0.3),
                          panel_grid_minor=p9.element_blank(),
                          legend_position='none')
            )
            save_plot(plot_rel, OUTPUT_PLOT_DIR, 'ofa_training_comparison_pck_rel.svg', dpi=300)
            print(f"  Saved: ofa_training_comparison_pck_rel.svg")
        except Exception as e:
            print(f"    Error creating OFA Relative PCK plot: {e}")
    else:
        print("    Skipping OFA Relative PCK plot: No data.")

    # Plot 2: Absolute PCK (Faceted by Model)
    if not all_models_pck_abs_agg.empty:
        try:
            plot_abs = (
                 p9.ggplot(all_models_pck_abs_agg, p9.aes(x='Threshold', y='PCK', color='Dataset')) +
                 p9.geom_line(size=1.5, alpha=0.6) +
                 p9.geom_point(size=2, alpha=0.6) +
                 p9.facet_wrap('~ Model', ncol=7, labeller=p9.labeller(Model=lambda x: MODEL_LABELS.get(x, x))) + 
                 p9.scale_y_continuous(limits=(0, 1), breaks=np.arange(0, 1.1, 0.2)) +
                 p9.scale_x_continuous(breaks=[0, 0.5, 1]) +
                 p9.labs(x='Threshold (Pixels)', y='PCK', color='') +
                 p9.scale_color_manual(values={
                     'OFA Trained': '#8b5a96',
                     'OFA + Topview Trained': '#20b2aa', 
                     'Topview': '#8b0000'
                 }) +
                 p9.theme_bw() +
                 p9.theme(figure_size=(6, 2),
                          axis_text_x=p9.element_text(size=9, family='sans-serif'),
                          axis_text_y=p9.element_text(size=9, family='sans-serif'),
                          axis_title_x=p9.element_text(size=10, family='sans-serif'),
                          axis_title_y=p9.element_text(size=10, family='sans-serif'),
                          plot_title=p9.element_text(size=11, family='sans-serif'),
                          legend_title=p9.element_text(size=10, family='sans-serif'),
                          legend_text=p9.element_text(size=9, family='sans-serif'),
                          strip_text=p9.element_text(size=8, angle=0, hjust=0.5, color='white', family='sans-serif', weight='normal', margin={'t': 2, 'b': 2}),
                          strip_background=p9.element_rect(fill='grey'),
                          panel_border=p9.element_rect(color='black', size=1),
                          panel_grid_major=p9.element_line(color='grey', alpha=0.3),
                          panel_grid_minor=p9.element_blank(),
                          legend_position='bottom',
                          legend_direction='horizontal')
            )
            save_plot(plot_abs, OUTPUT_PLOT_DIR, 'ofa_training_comparison_pck_abs.svg', dpi=300)
            print(f"  Saved: ofa_training_comparison_pck_abs.svg")
        except Exception as e:
            print(f"    Error creating OFA Absolute PCK plot: {e}")
    else:
        print("    Skipping OFA Absolute PCK plot: No data.")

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
                       p9.scale_fill_manual(values={
                           'OFA Trained': '#8b5a96',
                           'OFA + Topview Trained': '#20b2aa', 
                           'Topview': '#8b0000'
                       }) +
                       p9.theme_bw() +
                       p9.theme(figure_size=(6, 2),
                                axis_text_x=p9.element_text(angle=45, hjust=1, size=9, family='sans-serif'),
                                axis_text_y=p9.element_text(size=9, family='sans-serif'),
                                axis_title_x=p9.element_text(size=10, family='sans-serif'),
                                axis_title_y=p9.element_text(size=10, family='sans-serif'),
                                plot_title=p9.element_text(size=11, family='sans-serif'),
                                legend_title=p9.element_text(size=10, family='sans-serif'),
                                legend_text=p9.element_text(size=9, family='sans-serif'),
                                strip_text=p9.element_text(size=8, angle=0, hjust=0.5, color='white', family='sans-serif', weight='normal', margin={'t': 2, 'b': 2}),
                                strip_background=p9.element_rect(fill='grey'),
                                panel_border=p9.element_rect(color='black', size=1),
                                panel_grid_major=p9.element_line(color='grey', alpha=0.3),
                                panel_grid_minor=p9.element_blank(),
                                legend_position='bottom',
                                legend_direction='horizontal') 
                  )
                  save_plot(plot_rmse, OUTPUT_PLOT_DIR, 'ofa_training_comparison_rmse.svg', dpi=300)
                  print(f"  Saved: ofa_training_comparison_rmse.svg")
             except Exception as e:
                  print(f"    Error creating OFA RMSE plot: {e}")
        else:
             print("    Skipping OFA RMSE plot: No numeric RMSE data.")
    else:
        print("    Skipping OFA RMSE plot: No data or 'Average RMSE' column missing.")

    print("\nOFA Training Dataset comparison finished.")

    # --- Additional Plot: OFA on OFA GT Evaluation ---
    print("\nGenerating OFA on OFA GT evaluation plot...")
    
    # Filter existing data for OFA on OFA evaluation
    if not all_pck_rel_dfs:
        print("    Skipping OFA on OFA plot: No data available.")
    else:
        try:
            # Combine all data and filter for OFA on OFA
            all_data = pd.concat(all_pck_rel_dfs, ignore_index=True)
            ofa_on_ofa_data = all_data[all_data['Dataset'] == 'OFA Trained'].copy()
            
            if not ofa_on_ofa_data.empty:
                # Remove superanimals from the single panel plot
                ofa_on_ofa_data = ofa_on_ofa_data[ofa_on_ofa_data['Model'] != 'superanimals'].copy()
                
                # Define the order for OFA models (excluding DLC and SLEAP which aren't in OFA data)
                ofa_model_order = [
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
                
                # Enforce model order
                ofa_on_ofa_data = enforce_order(ofa_on_ofa_data, 'Model', ofa_model_order)
                
                plot_ofa_on_ofa = (
                    p9.ggplot(ofa_on_ofa_data, p9.aes(x='Threshold', y='PCK', color='Model')) +
                    p9.geom_line(size=2, alpha=0.7) +
                    p9.geom_point(size=2, alpha=0.7) +
                    p9.scale_y_continuous(limits=(0.5, 1.0), breaks=np.arange(0.5, 1.1, 0.1)) +
                    p9.labs(x='Threshold (% Body Length)', y='PCK', color='') +
                    p9.scale_color_manual(values={
                        'bu_dekr': '#e41a1c',
                        'td_defdetr_deeppose': '#4daf4a',
                        'td_defdetr_hrnet': '#377eb8', 
                        'td_retinanet_deeppose': '#ff7f00',
                        'td_retinanet_hrnet': '#984ea3',
                        'td_yolo_deeppose': '#f781bf',
                        'td_yolo_hrnet': '#a65628'
                    }, labels=lambda x: [MODEL_LABELS.get(val, val) for val in x]) +
                    p9.theme_bw() +
                    p9.theme(
                        figure_size=(6, 2),
                        axis_text_x=p9.element_text(size=9, family='sans-serif'),
                        axis_text_y=p9.element_text(size=9, family='sans-serif'),
                        axis_title_x=p9.element_text(size=14, family='sans-serif'),
                        axis_title_y=p9.element_text(size=14, family='sans-serif'),
                        plot_title=p9.element_text(size=11, family='sans-serif'),
                        legend_title=p9.element_text(size=10, family='sans-serif'),
                        legend_text=p9.element_text(size=9, family='sans-serif'),
                        strip_text=p9.element_text(size=8, angle=0, hjust=0.5, color='white', family='sans-serif', weight='normal', margin={'t': 2, 'b': 2}),
                        strip_background=p9.element_rect(fill='grey'),
                        panel_border=p9.element_rect(color='black', size=1),
                        panel_grid_major=p9.element_line(color='grey', alpha=0.3),
                        panel_grid_minor=p9.element_blank(),
                        legend_position='none'
                    )
                )
                save_plot(plot_ofa_on_ofa, OUTPUT_PLOT_DIR, 'ofa_on_ofa_gt_evaluation.svg', dpi=300)
                save_plot(plot_ofa_on_ofa, OUTPUT_PLOT_DIR, 'ofa_on_ofa_gt_evaluation.pdf', dpi=300)
                print(f"  Saved: ofa_on_ofa_gt_evaluation.svg")
                print(f"  Saved: ofa_on_ofa_gt_evaluation.pdf")
            else:
                print("    Skipping OFA on OFA plot: No OFA Trained data found.")
        except Exception as e:
            print(f"    Error creating OFA on OFA plot: {e}")

    # --- Additional Plot: OFA on OFA GT Evaluation with Pixel Thresholds ---
    print("\nGenerating OFA on OFA GT evaluation plot with pixel thresholds...")
    
    # Filter existing data for OFA on OFA evaluation with pixel thresholds
    if not all_pck_abs_dfs:
        print("    Skipping OFA on OFA pixel plot: No absolute PCK data available.")
    else:
        try:
            # Combine all absolute PCK data and filter for OFA on OFA
            all_abs_data = pd.concat(all_pck_abs_dfs, ignore_index=True)
            ofa_on_ofa_abs_data = all_abs_data[all_abs_data['Dataset'] == 'OFA Trained'].copy()
            
            if not ofa_on_ofa_abs_data.empty:
                # Remove superanimals from the single panel plot
                ofa_on_ofa_abs_data = ofa_on_ofa_abs_data[ofa_on_ofa_abs_data['Model'] != 'superanimals'].copy()
                
                # Define the order for OFA models (excluding DLC and SLEAP which aren't in OFA data)
                ofa_model_order = [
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
                
                # Enforce model order
                ofa_on_ofa_abs_data = enforce_order(ofa_on_ofa_abs_data, 'Model', ofa_model_order)
                
                plot_ofa_on_ofa_pixel = (
                    p9.ggplot(ofa_on_ofa_abs_data, p9.aes(x='Threshold', y='PCK', color='Model')) +
                    p9.geom_line(size=2, alpha=0.7) +
                    p9.geom_point(size=2, alpha=0.7) +
                    p9.scale_y_continuous(limits=(0.5, 1.0), breaks=np.arange(0.5, 1.1, 0.1)) +
                    p9.labs(x='Threshold (Pixels)', y='PCK', color='') +
                    p9.scale_color_manual(values={
                        'bu_dekr': '#e41a1c',
                        'td_defdetr_deeppose': '#4daf4a',
                        'td_defdetr_hrnet': '#377eb8', 
                        'td_retinanet_deeppose': '#ff7f00',
                        'td_retinanet_hrnet': '#984ea3',
                        'td_yolo_deeppose': '#f781bf',
                        'td_yolo_hrnet': '#a65628'
                    }, labels=lambda x: [MODEL_LABELS.get(val, val) for val in x]) +
                    p9.theme_bw() +
                    p9.theme(
                        figure_size=(6, 2),
                        axis_text_x=p9.element_text(size=9, family='sans-serif'),
                        axis_text_y=p9.element_text(size=9, family='sans-serif'),
                        axis_title_x=p9.element_text(size=14, family='sans-serif'),
                        axis_title_y=p9.element_text(size=14, family='sans-serif'),
                        plot_title=p9.element_text(size=11, family='sans-serif'),
                        legend_title=p9.element_text(size=10, family='sans-serif'),
                        legend_text=p9.element_text(size=9, family='sans-serif'),
                        strip_text=p9.element_text(size=8, angle=0, hjust=0.5, color='white', family='sans-serif', weight='normal', margin={'t': 2, 'b': 2}),
                        strip_background=p9.element_rect(fill='grey'),
                        panel_border=p9.element_rect(color='black', size=1),
                        panel_grid_major=p9.element_line(color='grey', alpha=0.3),
                        panel_grid_minor=p9.element_blank(),
                        legend_position='none'
                    )
                )
                save_plot(plot_ofa_on_ofa_pixel, OUTPUT_PLOT_DIR, 'ofa_on_ofa_gt_evaluation_pixel.svg', dpi=300)
                save_plot(plot_ofa_on_ofa_pixel, OUTPUT_PLOT_DIR, 'ofa_on_ofa_gt_evaluation_pixel.pdf', dpi=300)
                print(f"  Saved: ofa_on_ofa_gt_evaluation_pixel.svg")
                print(f"  Saved: ofa_on_ofa_gt_evaluation_pixel.pdf")
            else:
                print("    Skipping OFA on OFA pixel plot: No OFA Trained absolute PCK data found.")
        except Exception as e:
            print(f"    Error creating OFA on OFA pixel plot: {e}")

if __name__ == "__main__":
    main() 