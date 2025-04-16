"""
Script to compare mmpose models on OFA dataset.

This script evaluates various pose estimation models on the OFA (Open Field Arena)
dataset ground truth. It calculates PCK metrics and RMSE, and produces comparison plots.

Usage:
    python compare-ofa-models.py
"""
import pandas as pd
import numpy as np
import os
import sys
from models_utils import (
    # General utilities
    read_in_data,
    ensure_complete_data,
    save_plot,
    load_all_models,
    
    # Model-specific processing functions
    process_bu_dekr_data,
    process_superanimals_data,
    
    # Metric calculation
    calculate_metrics,
    calculate_error_for_keypointid
)

# --- Configuration ---
# Data directory 
DATA_DIR = '/projects/kumar-lab/choij/maze-gt-evaluation/gt-data-frames/ofa/'
OUTPUT_PLOT_DIR = '/projects/kumar-lab/choij/maze-gt-evaluation/plots/'
GT_FILE = os.path.join(DATA_DIR, 'gt_all_data.csv')

# These files still use our unified keypoints (l_ear, r_ear, nose, neck, l_shoulder, r_shoulder... butt)
KEYPOINT_MAPPING = {
    'OFA': 'OFA',
    # bu_dekr has keypoints from 0-26, but we only care about the ones that map to our expected format
    'bu_dekr': {
        'keypoint_0': 'nose',
        'keypoint_1': 'r_ear',
        'keypoint_2': 'l_ear',
        'keypoint_7': 'neck',
        'keypoint_8': 'r_shoulder',
        'keypoint_9': 'l_shoulder',
        'keypoint_10': 'butt'
    },
    # Superanimals directly uses our expected format
    'superanimals': 'superanimals'
}

# Configuration for each model we want to compare
MODEL_CONFIGS = [
    # mmpose models
    {'name': 'bu_dekr', 'file': 'bu_dekr_all_data.csv', 'speed': 11.74},
    {'name': 'superanimals', 'file': 'superanimals_all_data.csv', 'speed': 3.32},
    {'name': 'td_defdetr_deeppose', 'file': 'td_defdetr_deeppose_all_data.csv', 'speed': 15.66},
    {'name': 'td_defdetr_hrnet', 'file': 'td_defdetr_hrnet_all_data.csv', 'speed': 8.27},
    {'name': 'td_retinanet_deeppose', 'file': 'td_retinanet_deeppose_all_data.csv', 'speed': 13.68},
    {'name': 'td_retinanet_hrnet', 'file': 'td_retinanet_hrnet_all_data.csv', 'speed': 7.39},
    {'name': 'td_yolo_deeppose', 'file': 'td_yolo_deeppose_all_data.csv', 'speed': 26.14},
    {'name': 'td_yolo_hrnet', 'file': 'td_yolo_hrnet_all_data.csv', 'speed': 9.71},
]

# PCK thresholds to calculate metrics at
PCK_THRESHOLDS = np.arange(0.1, 1.1, 0.1)  # Body-length normalized thresholds
PIXEL_THRESHOLDS = np.arange(10, 110, 10)  # Pixel-based thresholds
NUM_KEYPOINTS = 7  # l_ear, r_ear, nose, neck, l_shoulder, r_shoulder, butt


def process_model_data(model_name, model_data, reference_data):
    """Process model data based on its specific requirements.
    
    Args:
        model_name (str): Name of the model
        model_data (pd.DataFrame): Raw model data
        reference_data (pd.DataFrame): Ground truth data for reference
        
    Returns:
        pd.DataFrame: Processed model data ready for evaluation
    """
    print(f"Custom processing for model: {model_name}")
    
    if model_name == 'bu_dekr':
        return process_bu_dekr_data(model_data)
    elif model_name == 'superanimals':
        return process_superanimals_data(model_data, reference_data)
    else:
        # Standard processing for most models
        print(f"Using standard processing for {model_name}")
        model_data = model_data.copy()
        
        # Standardize frame names to match ground truth
        model_data['frame'] = model_data['frame'].str.replace('frame', 'frame_').str.zfill(len('frame_000'))
        
        # Ensure complete data with NaNs for any missing frames/keypoints
        model_data = ensure_complete_data(model_data)
        return model_data


def main():
    """Run the OFA model comparison workflow."""
    print("Starting comparison of mmpose models on OFA ground truth...")
    
    try:
        # Load ground truth data
        print(f"Loading ground truth data from {GT_FILE}")
        gt_data = read_in_data(GT_FILE)
        
        if gt_data.empty:
            print(f"Error: Ground truth data is empty. Exiting.")
            sys.exit(1)
            
        print(f"Loaded ground truth data with {len(gt_data)} rows")
        
        # Calculate body lengths for normalization
        gt_body_lengths = calculate_body_lengths(gt_data)
        print(f"Calculated body lengths for {len(gt_body_lengths)} frames")
        
        # Load all model data
        all_models = load_all_models(DATA_DIR, MODEL_CONFIGS, process_model_data, gt_data)
        
        if not all_models:
            print(f"Error: No models could be successfully loaded. Exiting.")
            sys.exit(1)
            
        # Calculate metrics for all loaded models
        print("\nCalculating metrics for all models...")
        all_pck_results = []
        all_pixel_results = []
        all_rmse_results = []
        
        for model_name, model_data in all_models.items():
            print(f"Calculating metrics for {model_name}...")
            
            # Align model data with ground truth
            aligned_data = align_with_ground_truth(gt_data, model_data)
            if model_name == 'superanimals':
                print(f"Aligned data head for superanimals:\n{aligned_data.head(3)}")
                print(f"NaN count in superanimals aligned data: {aligned_data.isna().sum().sum()}")
            
            if aligned_data.empty:
                print(f"Warning: No valid data could be aligned for {model_name}. Skipping.")
                continue
                
            # Calculate metrics
            pck_results, pixel_results, rmse = calculate_model_metrics(
                model_name, aligned_data, gt_body_lengths, 
                PCK_THRESHOLDS, PIXEL_THRESHOLDS, 
                is_superanimals=(model_name=='superanimals')
            )
            
            all_pck_results.extend(pck_results)
            all_pixel_results.extend(pixel_results)
            all_rmse_results.append({'Model': model_name, 'RMSE': rmse})
            
        # Create DataFrames from results
        pck_df = pd.DataFrame(all_pck_results)
        pixel_df = pd.DataFrame(all_pixel_results)
        rmse_df = pd.DataFrame(all_rmse_results)
        
        if pck_df.empty and pixel_df.empty and rmse_df.empty:
            print(f"Error: No metrics could be calculated. Exiting.")
            sys.exit(1)
            
        # Enforce model order based on configuration order
        model_order = [config['name'] for config in MODEL_CONFIGS]
        for df in [pck_df, pixel_df, rmse_df]:
            if not df.empty and 'Model' in df.columns:
                df['Model'] = pd.Categorical(df['Model'], categories=model_order, ordered=True)
                
        # Create and save plots
        print("\nGenerating and saving plots...")
        create_and_save_plots(pck_df, pixel_df, rmse_df)
        
        print("\nOFA model comparison completed.")
        
    except Exception as e:
        print(f"Error in script execution: {e}")
        sys.exit(1)


def calculate_body_lengths(data):
    """Calculate body lengths from nose to butt for each frame.
    
    Args:
        data (pd.DataFrame): Ground truth data with keypoints
        
    Returns:
        dict: Mapping from frame name to body length
    """
    body_lengths = {}
    frames = data['frame'].unique()
    
    for frame in frames:
        frame_data = data[data['frame'] == frame]
        
        # Get nose and butt positions
        nose_data = frame_data[frame_data['keypoint'] == 'nose']
        butt_data = frame_data[frame_data['keypoint'] == 'butt']
        
        if len(nose_data) > 0 and len(butt_data) > 0:
            nose_x, nose_y = nose_data.iloc[0]['x'], nose_data.iloc[0]['y']
            butt_x, butt_y = butt_data.iloc[0]['x'], butt_data.iloc[0]['y']
            
            # Calculate Euclidean distance
            length = np.sqrt((nose_x - butt_x)**2 + (nose_y - butt_y)**2)
            body_lengths[frame] = length
            
    return body_lengths


def align_with_ground_truth(gt_data, model_data):
    """Align model predictions with ground truth data.
    
    Args:
        gt_data (pd.DataFrame): Ground truth data
        model_data (pd.DataFrame): Model prediction data
        
    Returns:
        pd.DataFrame: Data frame with ground truth and predictions aligned
    """
    # Combine GT and model data
    aligned = pd.merge(
        gt_data, model_data,
        on=['frame', 'keypoint'],
        how='inner',
        suffixes=('_gt', '')
    )
    
    return aligned


def calculate_model_metrics(model_name, aligned_data, body_lengths, pck_thresholds, pixel_thresholds, is_superanimals=False):
    """Calculate PCK metrics and RMSE for a model.
    
    Args:
        model_name (str): Name of the model
        aligned_data (pd.DataFrame): Aligned ground truth and model predictions
        body_lengths (dict): Body lengths per frame for normalization
        pck_thresholds (list): Thresholds for body-length normalized PCK
        pixel_thresholds (list): Thresholds for absolute pixel PCK
        is_superanimals (bool): Whether this is the superanimals model (for debugging)
        
    Returns:
        tuple: Lists of PCK results, pixel PCK results, and RMSE
    """
    # Calculate errors
    aligned_data['error'] = aligned_data.apply(
        lambda row: calculate_error_for_keypointid(row), axis=1
    )
    
    if is_superanimals:
        print(f"First 20 errors for superanimals:\n{aligned_data['error'].head(20)}")
    
    # Calculate RMSE
    rmse = np.sqrt(np.mean(aligned_data['error']**2))
    
    # Calculate PCK at different thresholds
    pck_results = []
    pixel_results = []
    
    # For each keypoint
    keypoints = aligned_data['keypoint'].unique()
    
    # For body-length normalized thresholds
    for threshold in pck_thresholds:
        # For each keypoint
        for keypoint in keypoints:
            keypoint_data = aligned_data[aligned_data['keypoint'] == keypoint]
            
            if keypoint_data.empty:
                continue
                
            # Calculate normalized errors
            normalized_errors = []
            for _, row in keypoint_data.iterrows():
                if row['frame'] in body_lengths and body_lengths[row['frame']] > 0:
                    normalized_errors.append(row['error'] / body_lengths[row['frame']])
                    
            if normalized_errors:
                # Calculate PCK - percentage of keypoints detected within threshold
                pck = sum(e <= threshold for e in normalized_errors) / len(normalized_errors)
                
                # Record result
                pck_results.append({
                    'Model': model_name,
                    'Threshold': threshold,
                    'Keypoint': keypoint,
                    'PCK': pck
                })
                
    # For absolute pixel thresholds
    for threshold in pixel_thresholds:
        # For each keypoint
        for keypoint in keypoints:
            keypoint_data = aligned_data[aligned_data['keypoint'] == keypoint]
            
            if keypoint_data.empty:
                continue
                
            # Calculate PCK directly from errors in pixels
            errors = keypoint_data['error'].values
            pck = sum(e <= threshold for e in errors) / len(errors)
            
            # Record result
            pixel_results.append({
                'Model': model_name,
                'Threshold': threshold,
                'Keypoint': keypoint,
                'PCK': pck
            })
            
    if is_superanimals:
        # Debug print PCK values for superanimals
        pck_df = pd.DataFrame(pck_results)
        pixel_df = pd.DataFrame(pixel_results)
        print(f"PCK values for superanimals:\n{pck_df[pck_df['Model']=='superanimals'].head(10)}")
        print(f"Pixel PCK values for superanimals:\n{pixel_df[pixel_df['Model']=='superanimals'].head(10)}")
    
    return pck_results, pixel_results, rmse


def create_and_save_plots(pck_df, pixel_df, rmse_df):
    """Create and save all comparison plots.
    
    Args:
        pck_df (pd.DataFrame): Body-length normalized PCK results
        pixel_df (pd.DataFrame): Absolute pixel PCK results
        rmse_df (pd.DataFrame): RMSE results
    """
    from plotnine import (
        ggplot, aes, geom_line, geom_point, facet_wrap, 
        labs, theme_minimal, scale_color_brewer, theme, element_text,
        geom_bar, coord_flip, scale_fill_brewer
    )
    
    # Sort by model name
    pck_df = pck_df.sort_values('Model')
    pixel_df = pixel_df.sort_values('Model')
    rmse_df = rmse_df.sort_values('Model')
    
    # Plot 1: PCK vs Threshold by keypoint
    p1 = (
        ggplot(pck_df, aes('Threshold', 'PCK', color='Model')) +
        geom_line() +
        geom_point() +
        facet_wrap('~ Keypoint') +
        labs(
            title='PCK vs Normalized Threshold by Keypoint',
            x='Threshold (proportion of body length)',
            y='PCK'
        ) +
        theme_minimal() +
        scale_color_brewer(type='qual', palette='Set1')
    )
    save_plot(p1, os.path.join(OUTPUT_PLOT_DIR, 'ofa_pck_by_keypoint.png'))
    
    # Plot 2: PCK vs Threshold across all keypoints
    all_keypoints_pck = pck_df.groupby(['Model', 'Threshold']).mean(numeric_only=True).reset_index()
    p2 = (
        ggplot(all_keypoints_pck, aes('Threshold', 'PCK', color='Model')) +
        geom_line() +
        geom_point() +
        labs(
            title='PCK vs Normalized Threshold (All Keypoints)',
            x='Threshold (proportion of body length)',
            y='PCK'
        ) +
        theme_minimal() +
        scale_color_brewer(type='qual', palette='Set1')
    )
    save_plot(p2, os.path.join(OUTPUT_PLOT_DIR, 'ofa_pck_all_keypoints.png'))
    
    # Plot 3: PCK vs Pixel Threshold by keypoint
    p3 = (
        ggplot(pixel_df, aes('Threshold', 'PCK', color='Model')) +
        geom_line() +
        geom_point() +
        facet_wrap('~ Keypoint') +
        labs(
            title='PCK vs Pixel Threshold by Keypoint',
            x='Threshold (pixels)',
            y='PCK'
        ) +
        theme_minimal() +
        scale_color_brewer(type='qual', palette='Set1')
    )
    save_plot(p3, os.path.join(OUTPUT_PLOT_DIR, 'ofa_pixel_pck_by_keypoint.png'))
    
    # Plot 4: PCK vs Pixel Threshold across all keypoints
    all_keypoints_pixel = pixel_df.groupby(['Model', 'Threshold']).mean(numeric_only=True).reset_index()
    p4 = (
        ggplot(all_keypoints_pixel, aes('Threshold', 'PCK', color='Model')) +
        geom_line() +
        geom_point() +
        labs(
            title='PCK vs Pixel Threshold (All Keypoints)',
            x='Threshold (pixels)',
            y='PCK'
        ) +
        theme_minimal() +
        scale_color_brewer(type='qual', palette='Set1')
    )
    save_plot(p4, os.path.join(OUTPUT_PLOT_DIR, 'ofa_pixel_pck_all_keypoints.png'))
    
    # Plot 5: RMSE comparison
    p5 = (
        ggplot(rmse_df, aes(x='Model', y='RMSE', fill='Model')) +
        geom_bar(stat='identity') +
        coord_flip() +
        labs(
            title='RMSE Comparison',
            x='Model',
            y='RMSE (pixels)'
        ) +
        theme_minimal() +
        scale_fill_brewer(type='qual', palette='Set1')
    )
    save_plot(p5, os.path.join(OUTPUT_PLOT_DIR, 'ofa_rmse_comparison.png'))


if __name__ == "__main__":
    main()
