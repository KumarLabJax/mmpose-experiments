
'''
Script used to compare DLC, mmpose, and ground truth. Calculates PCK metrics and pixel errors. Requires all of the files to be in the common format from upstream scripts. Produces figure comparing PCK for nose-butt keypoints between DLC and mmpose.
'''
import pandas as pd
import numpy as np
import scipy
import plotnine as p9
from models_utils import *
import os
import cv2
import matplotlib.pyplot as plt


def log_pck_values(results_pck, filename="/projects/kumar-lab/choij/maze-gt-evaluation/gt-data-frames/pck_values/maze-models-pck.csv"):
    """Logs the PCK values for all models at different thresholds into a CSV file."""
    df = pd.DataFrame(results_pck)
    df.to_csv(filename, index=False)


# Define paths
gt_frames_directory = "/projects/kumar-lab/choij/maze-gt-evaluation/gt-data-frames/frames/"
output_dir = "/projects/kumar-lab/choij/maze-gt-evaluation/plots/keypoint_visualizations/"
os.makedirs(output_dir, exist_ok=True)

metadata_path = "/projects/kumar-lab/choij/maze-gt-evaluation/gt-data-frames/metadata_frames.csv"
metadata = pd.read_csv(metadata_path)

# Ensure metadata order matches sorted frame_files
frame_files = sorted(os.listdir(gt_frames_directory))
metadata['frame'] = [f"frame{i:03d}" for i in range(len(frame_files))]  # Add frame column


# Define colors for each model
colors = {
    "bu_dekr": (255, 0, 0), "td_defdetr_deeppose": (0, 255, 0), "td_defdetr_hrnet": (0, 0, 255),
    "td_retinanet_deeppose": (255, 255, 0), "td_retinanet_hrnet": (255, 0, 255), "td_yolo_deeppose": (0, 255, 255),
    "td_yolo_hrnet": (128, 128, 0), "dlc": (0, 128, 128), "sleap": (128, 0, 128)
}

def visualize_nose_butt_keypoints(frame_path, frame_keypoints, output_path):
    """Plots the keypoints (nose and butt) on the given frame."""
    # Read the image
    frame = cv2.imread(frame_path)
    if frame is None:
        print(f"Error: Unable to read {frame_path}")
        return
    # Extract and draw keypoints on the frame
    for _, row in frame_keypoints.iterrows():
        x, y = row["pos_x"], row["pos_y"]
        # Check if the keypoint is valid (not NaN)
        if pd.isna(x) or pd.isna(y):
            print(f"Skipping NaN keypoint in frame {frame_path}")
            continue  # Skip NaN keypoints
        # Draw the keypoint (nose or butt)
        cv2.circle(frame, (int(x), int(y)), 5, (255, 0, 0), -1)  # Red color for keypoints
    # Save the annotated frame to the output directory
    cv2.imwrite(output_path, frame)
    print(f"Saved annotated frame to {output_path}")

prefix_df_locations = '/projects/kumar-lab/choij/maze-gt-evaluation/gt-data-frames/'
gt = str(prefix_df_locations) + 'gt_all_data.csv'
dlc = str(prefix_df_locations) + 'dlc_all_data.csv'
td_yolo_hrnet = str(prefix_df_locations) + 'td_yolo_hrnet_mmpose_all_data.csv'
bu_dekr = str(prefix_df_locations) + 'bu_dekr_mmpose_all_data.csv'
td_retinanet_hrnet = str(prefix_df_locations) + 'td_retinanet_hrnet_mmpose_all_data.csv'
td_defdetr_hrnet = str(prefix_df_locations) + 'td_defdetr_hrnet_mmpose_all_data.csv'
td_yolo_deeppose = str(prefix_df_locations) + 'td_yolo_deeppose_mmpose_all_data.csv'
td_retinanet_deeppose = str(prefix_df_locations) + 'td_retinanet_deeppose_mmpose_all_data.csv'
td_defdetr_deeppose = str(prefix_df_locations) + 'td_defdetr_deeppose_mmpose_all_data.csv'
sleap = str(prefix_df_locations) + 'sleap_all_data.csv'

final_gt = read_in_data(gt)
gt_nose_butt = nose_butt_extract(final_gt)
gt_maze_corners = maze_corners_extract(final_gt)
# need the body lengths for a pck comparison
body_lengths = get_gt_body_lengths(final_gt)

# read in csvs
final_dlc = read_in_dlc(dlc)
final_td_yolo_hrnet = read_in_data(td_yolo_hrnet)
final_bu_dekr = read_in_data(bu_dekr)
final_td_retinanet_hrnet = read_in_data(td_retinanet_hrnet)
final_td_defdetr_hrnet = read_in_data(td_defdetr_hrnet)
final_td_yolo_deeppose = read_in_data(td_yolo_deeppose)
final_td_retinanet_deeppose = read_in_data(td_retinanet_deeppose)
final_td_defdetr_deeppose = read_in_data(td_defdetr_deeppose)
final_sleap = read_in_data(sleap)

# add in metadata for coat color to each final dataframe
final_dlc = pd.merge(final_dlc, metadata[['frame', 'coat', 'maze']], on='frame', how='left')
final_td_yolo_hrnet = pd.merge(final_td_yolo_hrnet, metadata[['frame', 'coat', 'maze']], on='frame', how='left')
final_bu_dekr = pd.merge(final_bu_dekr, metadata[['frame', 'coat', 'maze']], on='frame', how='left')
final_td_retinanet_hrnet = pd.merge(final_td_retinanet_hrnet, metadata[['frame', 'coat', 'maze']], on='frame', how='left')
final_td_defdetr_hrnet = pd.merge(final_td_defdetr_hrnet, metadata[['frame', 'coat', 'maze']], on='frame', how='left')
final_td_yolo_deeppose = pd.merge(final_td_yolo_deeppose, metadata[['frame', 'coat', 'maze']], on='frame', how='left')
final_td_retinanet_deeppose = pd.merge(final_td_retinanet_deeppose, metadata[['frame', 'coat', 'maze']], on='frame', how='left')
final_td_defdetr_deeppose = pd.merge(final_td_defdetr_deeppose, metadata[['frame', 'coat', 'maze']], on='frame', how='left')
final_sleap = pd.merge(final_sleap, metadata[['frame', 'coat', 'maze']], on='frame', how='left')
final_gt = pd.merge(final_gt, metadata[['frame', 'coat', 'maze']], on='frame', how='left')

all_models = [final_bu_dekr, final_td_defdetr_deeppose, final_td_defdetr_hrnet, final_td_retinanet_deeppose, final_td_retinanet_hrnet, final_td_yolo_deeppose, final_td_yolo_hrnet, final_dlc, final_sleap]

model_names = ['bu_dekr', 'td_defdetr_deeppose', 'td_defdetr_hrnet', 'td_retinanet_deeppose', 'td_retinanet_hrnet', 'td_yolo_deeppose', 'td_yolo_hrnet', 'dlc', 'sleap']
model_speeds = ['11.74', '15.66', '8.27', '13.68', '7.39', '26.14', '9.71', '42.21', '52.77']

frame_files = sorted(os.listdir(gt_frames_directory))  # Ensure order
# Process each frame in order
for i, frame_file in enumerate(frame_files):
    frame_path = os.path.join(gt_frames_directory, frame_file)
    frame_keypoints_all_models = {}
    for model_name, model_data in zip(model_names, all_models):
        if model_name == 'sleap':
            nose_butt = model_data
        else:
            nose_butt = nose_butt_extract(model_data)  # Extract nose-butt keypoints
        frame_keypoints = nose_butt[nose_butt['frame'] == f"frame{i:03d}"]  # Filter by frame name
        if frame_keypoints.empty:
            print(f"Warning: No keypoints found for {model_name} in {frame_file}")
            continue  # Skip this frame if no keypoints
        # Set the output path for the image with keypoints
        frame_file_prefix = os.path.splitext(frame_file)[0]  # Remove the file extension
        output_path = os.path.join(output_dir, f"{frame_file_prefix}_{model_name}.png")
        # Visualize keypoints on the image
        # visualize_nose_butt_keypoints(frame_path, frame_keypoints, output_path)



results_pck = []
results_pixel = []
results_mc_pixel = []
results_rmse = []
results_pck_coat = []
results_pixel_coat = []
results_rmse_coat = []
results_pck_maze = []
results_pixel_maze = []
results_rmse_maze = []

# thresholds for pck computation
thresholds = np.round(np.arange(0.1, 1.1, 0.1), 1)
# plot for pixel distance instead of % body length
ones = np.ones((1,163))
pixel_distances = np.arange(10, 110, 10)
for model_name, final_model in zip(model_names, all_models):
    if model_name == 'sleap':
        nose_butt = final_model
    else:
        # calculate pixel errors
        errors = calculate_pixel_error(final_gt, final_model)
        # extract out just the nose and butts for each model to look at pck specifically for nose-butt
        nose_butt = nose_butt_extract(final_model)
    # get pixel errors to be able to then calculate pck after
    nb_error = calculate_pixel_error(gt_nose_butt, nose_butt)
    # compute PCK values for the range of thresholds
    nb_pcks = compute_pck_for_thresholds(body_lengths, nb_error, 2, thresholds)
    nb_pck_pixel = compute_pck_for_kpt_distance(pixel_distances, nb_error, 2, ones)
    if model_name != 'sleap':
        maze_corners = maze_corners_extract(final_model)
        mc_error = calculate_pixel_error(gt_maze_corners, maze_corners)
        mc_pck_pixel = compute_pck_for_kpt_distance(pixel_distances, mc_error, 4, ones)
    rmse = calculate_rmse(final_gt, final_model)
    results_rmse.append({'Model': model_name, 'Average RMSE': rmse})
    for i, threshold in enumerate(thresholds):
        results_pck.append({'Threshold':threshold, 'PCK':nb_pcks[i], 'Model': model_name})
    for i, pixel_distance in enumerate(pixel_distances):
        results_pixel.append({'Threshold':pixel_distance, 'PCK':nb_pck_pixel[i], 'Model': model_name})
    for coat_color in final_model['coat'].unique():
        final_model_coat = final_model[final_model['coat'] == coat_color]
        final_gt_coat = final_gt[final_gt['coat'] == coat_color]
        nose_butt_coat = nose_butt_extract(final_model_coat)
        gt_nose_butt_coat = nose_butt_extract(final_gt_coat)
        nb_error_coat = calculate_pixel_error(gt_nose_butt_coat, nose_butt_coat)
        nb_pcks_coat = compute_pck_for_thresholds(body_lengths, nb_error_coat, 2, thresholds)
        nb_pck_pixel_coat = compute_pck_for_kpt_distance(pixel_distances, nb_error_coat, 2, ones)
        rmse_coat = calculate_rmse(gt_nose_butt_coat, nose_butt_coat)
        results_rmse_coat.append({'Model': model_name, 'Coat': coat_color, 'Average RMSE': rmse_coat})
        for i, threshold in enumerate(thresholds):
            results_pck_coat.append({'Threshold': threshold, 'PCK': nb_pcks_coat[i], 'Model': model_name, 'Coat': coat_color})
        for i, pixel_distance in enumerate(pixel_distances):
            results_pixel_coat.append({'Threshold': pixel_distance, 'PCK': nb_pck_pixel_coat[i], 'Model': model_name, 'Coat': coat_color})
    for maze_location in final_model['maze'].unique():
        final_model_maze = final_model[final_model['maze'] == maze_location]
        final_gt_maze = final_gt[final_gt['maze'] == maze_location]
        nose_butt_maze = nose_butt_extract(final_model_maze)
        gt_nose_butt_maze = nose_butt_extract(final_gt_maze)
        nb_error_maze = calculate_pixel_error(gt_nose_butt_maze, nose_butt_maze)
        nb_pcks_maze = compute_pck_for_thresholds(body_lengths, nb_error_maze, 2, thresholds)
        nb_pck_pixel_maze = compute_pck_for_kpt_distance(pixel_distances, nb_error_maze, 2, ones)
        rmse_maze = calculate_rmse(gt_nose_butt_maze, nose_butt_maze)
        results_rmse_maze.append({'Model': model_name, 'Maze': maze_location, 'Average RMSE': rmse_maze})
        for i, threshold in enumerate(thresholds):
            results_pck_maze.append({'Threshold': threshold, 'PCK': nb_pcks_maze[i], 'Model': model_name, 'Maze': maze_location})
        for i, pixel_distance in enumerate(pixel_distances):
            results_pixel_maze.append({'Threshold': pixel_distance, 'PCK': nb_pck_pixel_maze[i], 'Model': model_name, 'Maze': maze_location})


pck_df = pd.DataFrame(results_pck)
log_pck_values(results_pck)
pixel_df = pd.DataFrame(results_pixel)
pixel_mc_df = pd.DataFrame(results_mc_pixel)
rmse_df = pd.DataFrame(results_rmse)

pck_df['Model'] = pd.Categorical(pck_df['Model'], categories=model_names, ordered=True)
pixel_df['Model'] = pd.Categorical(pixel_df['Model'], categories=model_names, ordered=True)
pixel_mc_df['Model'] = pd.Categorical(pixel_mc_df['Model'], categories=model_names, ordered=True)
rmse_df['Model'] = pd.Categorical(rmse_df['Model'], categories=model_names, ordered=True)

# plot the pck threshold
plot_pck = (
    p9.ggplot(pck_df, p9.aes(x='Threshold', y='PCK', color='Model')) +
    p9.geom_line() +
    p9.geom_point() +
    p9.ylim(0.5, 1) +
    p9.labs(x='Threshold', y='PCK') +
    p9.ggtitle('PCK vs. threshold of body percent for nose-butt keypoints') +
    p9.scale_color_brewer(type='qual', palette='Set1') +
    p9.theme_bw()
)

pck_coat_df = pd.DataFrame(results_pck_coat)
pck_coat_df['Model'] = pd.Categorical(pck_coat_df['Model'], categories=model_names, ordered=True)

plot_pck_coat = (
    p9.ggplot(pck_coat_df, p9.aes(x='Threshold', y='PCK', color='Model')) +
    p9.geom_line() +
    p9.geom_point() +
    p9.ylim(0.5, 1) +
    p9.labs(x='Threshold', y='PCK') +
    p9.ggtitle('PCK vs. threshold of body percent for nose-butt keypoints by Coat Color') +
    p9.scale_color_brewer(type='qual', palette='Set1') +
    p9.theme_bw() +
    p9.facet_wrap('~Coat')
)

plot_pck_coat.save('/projects/kumar-lab/choij/maze-gt-evaluation/plots/pck_thresholds_coat.svg')

pck_maze_df = pd.DataFrame(results_pck_maze)
pck_maze_df['Model'] = pd.Categorical(pck_maze_df['Model'], categories=model_names, ordered=True)
plot_pck_maze = (
    p9.ggplot(pck_maze_df, p9.aes(x='Threshold', y='PCK', color='Model')) +
    p9.geom_line() +
    p9.geom_point() +
    p9.ylim(0.5, 1) +
    p9.labs(x='Threshold', y='PCK') +
    p9.ggtitle('PCK vs. threshold of body percent for nose-butt keypoints by Maze Location') +
    p9.scale_color_brewer(type='qual', palette='Set1') +
    p9.theme_bw() +
    p9.facet_wrap('~Maze')
)
plot_pck_maze.save('/projects/kumar-lab/choij/maze-gt-evaluation/plots/pck_thresholds_maze.svg')

plot_pixel = (
    p9.ggplot(pixel_df, p9.aes(x='Threshold', y='PCK', color='Model')) +
    p9.geom_line() +
    p9.geom_point() +
    p9.ylim(0.5, 1) +
    p9.labs(x='Pixel', y='PCK') +
    p9.ggtitle('PCK vs. threshold of pixel distance for nose-butt keypoints') +
    p9.scale_color_brewer(type='qual', palette='Set1') +
    p9.theme_bw()
)

pixel_coat_df = pd.DataFrame(results_pixel_coat)
pixel_coat_df['Model'] = pd.Categorical(pixel_coat_df['Model'], categories=model_names, ordered=True)

plot_pixel_coat = (
    p9.ggplot(pixel_coat_df, p9.aes(x='Threshold', y='PCK', color='Model')) +
    p9.geom_line() +
    p9.geom_point() +
    p9.ylim(0.5, 1) +
    p9.labs(x='Pixel', y='PCK') +
    p9.ggtitle('PCK vs. threshold of pixel distance for nose-butt keypoints by Coat Color') +
    p9.scale_color_brewer(type='qual', palette='Set1') +
    p9.theme_bw() +
    p9.facet_wrap('~Coat')
)

plot_pixel_coat.save('/projects/kumar-lab/choij/maze-gt-evaluation/plots/pixel_thresholds_coat.svg')


speed_plot = pck_df[pck_df['Threshold']==0.5]
speed_plot['Speed'] = model_speeds
speed_plot['Speed'] = speed_plot['Speed'].astype(float)
# plot speed vs accuracy
plot_speed_accuracy = (
    p9.ggplot(speed_plot, p9.aes(x='Speed', y='PCK', color='Model')) +
    p9.geom_point(size=4) +
    p9.ylim(0.5, 1) +
    p9.labs(x='Speed (fps)', y='PCK (0.5)') +
    p9.ggtitle('Speed vs. accuracy for nose-butt keypoints') +
    p9.scale_color_brewer(type='qual', palette='Set1') +
    p9.theme_bw()
)


plot_rmse = (
    p9.ggplot(rmse_df, p9.aes(x='Model', y='Average RMSE')) +
    p9.geom_point() +
    # p9.scale_y_continuous(limits=(0, 25)) +  # Set y-axis limits
    p9.labs(x='Model', y='Average RMSE') +
    p9.ggtitle('Average RMSE for Each Model') +
    p9.scale_color_brewer(type='qual', palette='Set1') +
    p9.theme_bw() +
    p9.theme(axis_text_x=p9.element_text(angle=45, ha='right'))  
)

rmse_coat_df = pd.DataFrame(results_rmse_coat)
rmse_coat_df['Model'] = pd.Categorical(rmse_coat_df['Model'], categories=model_names, ordered=True)

plot_rmse_coat = (
    p9.ggplot(rmse_coat_df, p9.aes(x='Model', y='Average RMSE', fill='Coat')) +
    p9.geom_bar(stat='identity', position='dodge') +
    p9.labs(x='Model', y='Average RMSE') +
    p9.ggtitle('Average RMSE for Each Model by Coat Color') +
    p9.scale_fill_brewer(type='qual', palette='Set1') +
    p9.theme_bw() +
    p9.theme(axis_text_x=p9.element_text(angle=45, ha='right'))
)

plot_rmse_coat.save('/projects/kumar-lab/choij/maze-gt-evaluation/plots/rmse_by_coat.svg')

rmse_maze_df = pd.DataFrame(results_rmse_maze)
rmse_maze_df['Model'] = pd.Categorical(rmse_maze_df['Model'], categories=model_names, ordered=True)
plot_rmse_maze = (
    p9.ggplot(rmse_maze_df, p9.aes(x='Model', y='Average RMSE', fill='Maze')) +
    p9.geom_bar(stat='identity', position='dodge') +
    p9.labs(x='Model', y='Average RMSE') +
    p9.ggtitle('Average RMSE for Each Model by Maze Location') +
    p9.scale_fill_brewer(type='qual', palette='Set1') +
    p9.theme_bw() +
    p9.theme(axis_text_x=p9.element_text(angle=45, ha='right'))
)
plot_rmse_maze.save('/projects/kumar-lab/choij/maze-gt-evaluation/plots/rmse_by_maze.svg')

plot_rmse_box = (
    p9.ggplot(rmse_df, p9.aes(x='Model', y='Average RMSE')) +
    p9.geom_boxplot() +
    p9.geom_jitter(width=0.2, alpha=0.5) +
    p9.labs(x='Model', y='Average RMSE') +
    p9.ggtitle('RMSE Distribution for Each Model') +
    p9.theme_bw() +
    p9.theme(axis_text_x=p9.element_text(angle=45, ha='right'))
)

plot_rmse_box.save('/projects/kumar-lab/choij/maze-gt-evaluation/plots/rmse_boxplot.svg')


plot_pck.save('/projects/kumar-lab/choij/maze-gt-evaluation/plots/pck_thresholds.svg')
plot_pixel.save('/projects/kumar-lab/choij/maze-gt-evaluation/plots/pixel_threshold.svg')
plot_speed_accuracy.save('/projects/kumar-lab/choij/maze-gt-evaluation/plots/speed_accuracy.svg')
plot_rmse.save('/projects/kumar-lab/choij/maze-gt-evaluation/plots/rmse_keypoints.svg')

