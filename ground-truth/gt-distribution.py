import pandas as pd
import numpy as np
import plotnine as p9
from plotnine import (ggplot, aes, geom_point, stat_density_2d, annotate,
                    facet_grid, labs, theme_minimal, theme, element_text,
                    scale_color_manual, scale_fill_cmap, coord_fixed,
                    element_rect, geom_text, stat_bin_2d,
                    after_stat, geom_boxplot, geom_density,
                    position_dodge, scale_y_continuous, geom_violin, 
                    stat_ecdf) 
# Import helper functions from models_utils
from models_utils import (
    fill_empty_dlc_kpts_distribution,
    read_in_dlc_nose_butt,
    filter_for_nose_butt
)


# ---------------------------
# 1. Load and Filter Keypoints
# ---------------------------
def load_and_filter(filepath, keypoints=("nose", "butt")):
    try:
        df = pd.read_csv(filepath)
        return df[df["keypoint"].isin(keypoints)]
    except Exception as e:
        print(f"ERROR loading/filtering {filepath}: {e}")
    df = pd.read_csv(filepath)
    return df[df["keypoint"].isin(keypoints)]

# ---------------------------
# 2. Merge Model Predictions with Ground Truth
# ---------------------------
def merge_with_ground_truth(pred_df, gt_df, model_name):
    merged = pd.merge(
        pred_df, gt_df,
        on=["frame", "keypoint"],
        suffixes=("_pred", "_gt")
    )
    merged["model"] = model_name
    return merged

# ---------------------------
# 3. Compute Mean Nose-to-Butt Distance (for placing GT butt at (D, 0))
# ---------------------------
def compute_average_body_length(gt_df):
    nose = gt_df[gt_df["keypoint"] == "nose"].sort_values("frame")
    butt = gt_df[gt_df["keypoint"] == "butt"].sort_values("frame")
    dist = np.linalg.norm(nose[["pos_x", "pos_y"]].values - butt[["pos_x", "pos_y"]].values, axis=1)
    return np.mean(dist)

# ---------------------------
# 4. Normalize Predictions to Fixed Nose/Butt Ground Truth Pose & Calculate Error Distance
# ---------------------------
def normalize_predictions(df, average_body_len):
    """
    Shift predictions so:
    - GT nose is always at (0, 0)
    - GT butt is always at (D, 0)

    Then, normalize the aligned coordinates by the average body length.
    Also calculates the Euclidean error distance from the normalized GT position.
    """
    # Step 1: Calculate pixel-based aligned coordinates
    df["x_aligned_pix"] = np.where(
        df["keypoint"] == "nose",
        df["pos_x_pred"] - df["pos_x_gt"],
        df["pos_x_pred"] - df["pos_x_gt"] + average_body_len
    )
    df["y_aligned_pix"] = df["pos_y_pred"] - df["pos_y_gt"]

    # Step 2: Normalize by body length D
    if average_body_len and not np.isnan(average_body_len) and average_body_len != 0:
        df["x_aligned_norm"] = df["x_aligned_pix"] / average_body_len
        df["y_aligned_norm"] = df["y_aligned_pix"] / average_body_len
    else:
        # Handle case where D is invalid, set normalized coords to NaN or 0
        df["x_aligned_norm"] = np.nan
        df["y_aligned_norm"] = np.nan
        print("WARN: Average body length (D) is invalid. Cannot normalize by D.")

    # Step 3: Calculate Error Vector and Euclidean Distance relative to *TARGET* GT
    # Target GT is (0,0) for nose, (1,0) for butt in normalized coords
    target_gt_x = np.where(df["keypoint"] == "nose", 0, 1)
    target_gt_y = 0 # Always 0 for both

    # Calculate error components relative to target GT
    df["error_x_norm"] = df["x_aligned_norm"] - target_gt_x
    df["error_y_norm"] = df["y_aligned_norm"] - target_gt_y

    # Calculate Euclidean distance using the error components
    df["euclidean_error_norm"] = np.sqrt(
        df["error_x_norm"]**2 + df["error_y_norm"]**2
    )

    return df

# ---------------------------
# 5. Plot the Grid of Keypoint Distributions (2D Plots)
# ---------------------------
def plot_distributions(df, D, model_order, nan_annotations, xlim, ylim, plot_type='density', output_path=None):
    """
    Plots 2D keypoint prediction distributions relative to normalized GT positions.
    Includes count of NaN predictions per facet (relative to total GT frames).
    Supports different plot types: 'density', 'scatter', 'hexbin' (log count), 'hexbin_norm' (facet-normalized count).
    Applies provided xlim and ylim for consistent axes across plots.

    Accepts pre-calculated nan_annotations DataFrame.
    Returns: plot object.
    """
    # Ensure model and keypoint are categorical for proper faceting order
    keypoint_cats = ['nose', 'butt']
    df['model'] = pd.Categorical(df['model'], categories=model_order, ordered=True)
    df['keypoint'] = pd.Categorical(df['keypoint'], categories=keypoint_cats, ordered=True)
    # Ensure nan_annotations also use the same categorical order
    nan_annotations['model'] = pd.Categorical(nan_annotations['model'], categories=model_order, ordered=True)
    nan_annotations['keypoint'] = pd.Categorical(nan_annotations['keypoint'], categories=keypoint_cats, ordered=True)


    # --- Define text positions for this plot layout ---
    nan_annotations['text_x'] = -np.inf
    nan_annotations['text_y'] = np.inf

    # Create DataFrame for GT annotations (Back to Nose at 0, Butt at 1)
    gt_annotations_list = []
    for model in model_order:
        gt_annotations_list.append(pd.DataFrame({
            'model': pd.Categorical([model] * 2, categories=model_order, ordered=True),
            'keypoint': pd.Categorical(['nose', 'butt'], categories=keypoint_cats, ordered=True),
            'gt_x': [0, 1], # GT Nose at 0, GT Butt at 1
            'gt_y': [0, 0], # Both on y=0 axis
            'gt_label': ['GT Nose', 'GT Butt'], # Distinct labels
        }))
    gt_annotations = pd.concat(gt_annotations_list, ignore_index=True)

    # Base plot plotting aligned positions
    p_base = (
        p9.ggplot(df, p9.aes(x='x_aligned_norm', y='y_aligned_norm')) # Use aligned position columns
        + p9.geom_point(alpha=0.05, size=0.3, color='grey') # Faint background scatter
    )

    # Add main plot layer based on plot_type
    if plot_type == 'scatter':
        p = (
            p_base
            # Use geom_point for main data, more visible than the faint background scatter
            + p9.geom_point(alpha=0.3, size=0.5, color='black') 
            # No fill scale needed for scatter
        )
    elif plot_type == 'hexbin': # Log Count
        print("WARN: Using stat_bin_2d (rectangular bins) with log10(count+1) fill for hexbin.")
        p = (
            p_base
            # Map fill to log10 of count
            + p9.stat_bin_2d(p9.aes(fill='stat(np.log10(count+1))'), bins=40) 
            + p9.scale_fill_cmap(cmap_name='viridis', name="Log10(Count+1)") 
        )
    else:
        raise ValueError(f"Unsupported plot_type: {plot_type}. Choose 'scatter' or 'hexbin'.")

    # Add common layers (GT markers, NaN text, facets, theme)
    p = (
        p
        # GT markers (on top, Nose at 0,0, Butt at 1,0)
        + p9.geom_point(data=gt_annotations, mapping=p9.aes(x='gt_x', y='gt_y', color='gt_label'), size=1.0, stroke=0.5, inherit_aes=False) 
        + p9.scale_color_manual(name='Ground Truth', values={'GT Nose': 'red', 'GT Butt': 'blue'}) 
        # NaN count text (uses pre-calculated nan_annotations)
        + p9.geom_text(data=nan_annotations, mapping=p9.aes(x='text_x', y='text_y', label='nan_label'),
                       size=7, color='black', inherit_aes=False, ha='left', va='top', nudge_x=0.02, nudge_y=-0.02)
        # Facet grid
        + p9.facet_grid('model ~ keypoint', labeller='label_value')
        # Ensure equal scaling AND apply limits
        + p9.coord_fixed(ratio=1, xlim=xlim, ylim=ylim)
        # Labels and Theme
        + p9.labs(
            title=f"Normalized Keypoint Prediction Distribution ({plot_type.capitalize()})", 
            x="Aligned X Position (normalized)", 
            y="Aligned Y Position (normalized)", 
          )
        + p9.theme_minimal()
        + p9.theme(
              figure_size=(8, 10),
              plot_title=p9.element_text(hjust=0.5, size=16, weight='bold'),
              axis_text=p9.element_text(size=8),
              axis_title=p9.element_text(size=12),
              strip_text=p9.element_text(weight='bold', size=10),
              strip_background=p9.element_rect(fill="#F0F0F0", color="grey"),
              legend_position='bottom',
              legend_box='horizontal',
              panel_grid_major=p9.element_line(color='#EAEAEA', size=0.5),
              panel_grid_minor=p9.element_blank()
          )
    )

    if output_path:
        p.save(output_path, dpi=300)
        print(f"Plot saved to {output_path}")
    else:
        print(p)

    return p # Only return the plot object

# ---------------------------
# 6. Putting It All Together
# ---------------------------
if __name__ == "__main__":
    # Define base path for data files
    data_base_path = "/projects/kumar-lab/choij/maze-gt-evaluation/gt-data-frames/"

    # Define models and their order
    model_names = [
        "bu_dekr",
        "td_defdetr_deeppose",
        "td_defdetr_hrnet",
        "td_retinanet_deeppose",
        "td_retinanet_hrnet",
        "td_yolo_deeppose",
        "td_yolo_hrnet",
        "dlc",
        "sleap"
    ]

    # Construct file paths with correct suffixes
    models = {}
    for name in model_names:
        if name in ["dlc", "sleap"]:
            suffix = "_all_data.csv"
        else:
            suffix = "_mmpose_all_data.csv"
        models[name] = f"{data_base_path}{name}{suffix}"

    # File path for ground truth
    gt_path = f"{data_base_path}gt_all_data.csv"

    print("Loading Ground Truth...")
    gt_df = load_and_filter(gt_path)
    num_gt_frames_per_keypoint = len(gt_df[gt_df['keypoint'] == 'nose']) # Assumes same # frames for nose/butt GT
    print(f"Found {num_gt_frames_per_keypoint} GT frames per keypoint.")

    print("Loading and Merging Model Predictions...")
    all_data = []
    loaded_model_names = [] # Keep track of models successfully loaded
    for model_name, path in models.items():
        print(f" - Processing {model_name} from {path}...")
        model_df = pd.DataFrame() # Initialize empty DataFrame
        try:
            # --- Corrected Loading Logic (Using imported functions) ---
            if model_name == 'dlc':
                model_df = read_in_dlc_nose_butt(path) # Use imported function
            else:
                temp_df = pd.read_csv(path)
                # Use explicit extraction for non-DLC models too, assuming they might have other kpts
                model_df = filter_for_nose_butt(temp_df) # Use imported function
                if 'model' not in model_df.columns:
                     model_df['model'] = model_name
            # --- End Corrected Loading Logic ---

            # --- Start Pre-Merge Debug Prints (DLC/SLEAP only) ---
            if model_name in ['dlc', 'sleap']:
                if not model_df.empty:
                    pre_merge_nose_count = len(model_df[model_df['keypoint'] == 'nose'])
                    pre_merge_butt_count = len(model_df[model_df['keypoint'] == 'butt'])
                    print(f"   DEBUG ({model_name}): Pre-merge counts -> Nose: {pre_merge_nose_count}, Butt: {pre_merge_butt_count}")
                else:
                    print(f"   DEBUG ({model_name}): Pre-merge counts -> Empty DataFrame")
            # --- End Pre-Merge Debug Prints ---

            if not model_df.empty:
                model_df_nb = filter_for_nose_butt(model_df)
                if not model_df_nb.empty:
                    merged = merge_with_ground_truth(model_df_nb, gt_df, model_name)

                    # --- Start Post-Merge Debug Prints (DLC/SLEAP only) ---
                    if model_name in ['dlc', 'sleap']:
                        if not merged.empty:
                            post_merge_nose_count = len(merged[merged['keypoint'] == 'nose'])
                            post_merge_butt_count = len(merged[merged['keypoint'] == 'butt'])
                            print(f"   DEBUG ({model_name}): Post-merge counts -> Nose: {post_merge_nose_count}, Butt: {post_merge_butt_count}")
                        else:
                            print(f"   DEBUG ({model_name}): Post-merge counts -> Empty DataFrame after merge")
                    # --- End Post-Merge Debug Prints ---

                    if not merged.empty:
                        all_data.append(merged)
                        loaded_model_names.append(model_name)
                else:
                    print(f"   WARN: No nose/butt data found for {model_name} after filtering.")
            else:
                print(f"   WARN: No data loaded or processed for {model_name} from {path}")

        except FileNotFoundError:
            print(f"   ERROR: File not found: {path}")
        except Exception as e:
            print(f"   ERROR: Failed to process {model_name} from {path}: {e}")
            import traceback
            traceback.print_exc() # Print detailed traceback for debugging

    if not all_data:
        print("ERROR: No model data loaded successfully. Exiting.")
        exit()

    print("Combining and Normalizing Data...")
    combined_df = pd.concat(all_data, ignore_index=True)
    D = compute_average_body_length(gt_df)
    aligned_df = normalize_predictions(combined_df, D) # Now calculates euclidean_error_norm

    # --- Calculate Consistent Axis Limits for 2D plots --- 
    # Use fixed limits appropriate for aligned position plot (GTs at 0,0 and 1,0)
    xlim = (-2, 3)
    ylim = (-1, 1)
    print(f"Using fixed axis limits for 2D plots: xlim={xlim}, ylim={ylim}")
    # --- End Axis Limit Calculation ---

    # --- Calculate NaN Annotations Data (Once) --- 
    print("\n--- Calculating NaN Annotation Data ---")
    keypoint_cats = ['nose', 'butt']
    final_model_order = [m for m in model_names if m in combined_df['model'].unique()]
    if not final_model_order:
         print("ERROR: No models found in combined data. Cannot calculate NaNs.")
         exit()

    # 1. Count valid rows (use aligned_df)
    valid_counts = aligned_df.dropna(subset=['x_aligned_norm', 'y_aligned_norm']).groupby(['model', 'keypoint'], observed=False).size()
    # 2. Reindex
    all_combinations = pd.MultiIndex.from_product([final_model_order, keypoint_cats], names=['model', 'keypoint'])
    valid_counts = valid_counts.reindex(all_combinations, fill_value=0)
    # 3. Calculate NaNs
    nan_counts = num_gt_frames_per_keypoint - valid_counts
    nan_counts = nan_counts.clip(lower=0)
    nan_annotations_df = nan_counts.reset_index()
    nan_annotations_df.columns = ['model', 'keypoint', 'nan_count']
    nan_annotations_df['nan_label'] = "NaNs: " + nan_annotations_df['nan_count'].astype(str)
    print("NaN Annotation Data Prepared.")
    # --- End NaN Annotation Calculation ---

    print("\nGenerating Plots...")
    output_base_path = "/projects/kumar-lab/choij/maze-gt-evaluation/plots/keypoint_distribution_comparison"
    missing_frames_dict = {} # Initialize dict for missing frames
    # Only generate scatter and hexbin plots
    distribution_plot_types = ['scatter', 'hexbin']

    # Generate 2D Distribution Plots
    if final_model_order:
        for plot_type in distribution_plot_types:
            print(f"- Generating {plot_type} plot...")
            output_plot_path_typed = f"{output_base_path}_{plot_type}.svg"
            plot_distributions(
                aligned_df, D, final_model_order,
                nan_annotations=nan_annotations_df.copy(),
                xlim=xlim, ylim=ylim, # Pass calculated limits
                plot_type=plot_type,
                output_path=output_plot_path_typed
            )
            # Get missing frame info (just need to do once)
            if not missing_frames_dict:
                 nan_rows = aligned_df[aligned_df['x_aligned_norm'].isna() | aligned_df['y_aligned_norm'].isna()].copy()
                 if not nan_rows.empty:
                     nan_rows['model'] = pd.Categorical(nan_rows['model'], categories=final_model_order, ordered=True)
                     nan_rows['keypoint'] = pd.Categorical(nan_rows['keypoint'], categories=keypoint_cats, ordered=True)
                     missing_info_series = nan_rows.groupby(['model', 'keypoint'], observed=False).apply(lambda x: list(x['frame'].unique()))
                     missing_frames_dict = missing_info_series.to_dict()
    else:
        print("ERROR: No models with data remaining to plot distributions.")

    # --- Print Missing Frame Summary (once) --- 
    print("\n--- Summary of Frames with NaN Predictions (Post-Merge & Normalization) ---")
    if not missing_frames_dict:
        print("No NaN predictions found in the final merged and normalized data.")
    else:
        # Create all combinations to report 0 if no NaNs found for a pair
        all_combinations_report = pd.MultiIndex.from_product([final_model_order, ['nose', 'butt']], names=['model', 'keypoint'])
        for model, keypoint in all_combinations_report:
            frames = missing_frames_dict.get((model, keypoint), [])
            count = len(frames)
            if count > 0:
                print(f"Model: {model:<20} Keypoint: {keypoint:<5} -> {count} NaN Frames. First 5: {frames[:5]}")
            else:
                print(f"Model: {model:<20} Keypoint: {keypoint:<5} -> 0 NaN Frames.")
    print("--- End Summary ---")

    print("Script Finished.")
