'''
Script used to compare DLC, mmpose, and ground truth. Calculates PCK metrics and pixel errors. Requires all of the files to be in the common format from upstream scripts. Produces figure comparing PCK for nose-butt keypoints between DLC and mmpose.
'''
import pandas as pd
import numpy as np
import scipy
import plotnine as p9
from models_utils import *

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
sleap_unet = str(prefix_df_locations) + 'sleap_unet_all_data.csv'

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
final_sleap_unet = read_in_data(sleap_unet)

all_models = [final_dlc, final_td_yolo_hrnet, final_bu_dekr, final_td_retinanet_hrnet, final_td_defdetr_hrnet, final_td_yolo_deeppose, final_td_retinanet_deeppose, final_td_defdetr_deeppose, final_sleap_unet]
model_names = ['dlc', 'td_yolo_hrnet', 'bu_dekr', 'td_retinanet_hrnet', 'td_defdetr_hrnet', 'td_yolo_deeppose', 'td_retinanet_deeppose', 'td_defdetr_deeppose', 'sleap_unet']
model_speeds = ['42.21', '9.71', '11.74', '7.39', '8.27', '26.14', '13.68', '15.66', '116.35']


results_pck = []
results_pixel = []
results_mc_pixel = []
results_rmse = []
# thresholds for pck computation
thresholds = np.arange(0.1, 1.1, 0.1)
# plot for pixel distance instead of % body length
ones = np.ones((1,163))
pixel_distances = np.arange(10, 110, 10)
for model_name, final_model in zip(model_names, all_models):
    if model_name == 'sleap_unet':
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
    if model_name != 'sleap_unet':
        maze_corners = maze_corners_extract(final_model)
        mc_error = calculate_pixel_error(gt_maze_corners, maze_corners)
        mc_pck_pixel = compute_pck_for_kpt_distance(pixel_distances, mc_error, 4, ones)
    rmse = calculate_rmse(final_gt, final_model)
    results_rmse.append({'Model': model_name, 'Average RMSE': rmse})
    for i, threshold in enumerate(thresholds):
        results_pck.append({'Threshold':threshold, 'PCK':nb_pcks[i], 'Model': model_name})
    for i, pixel_distance in enumerate(pixel_distances):
        results_pixel.append({'Threshold':pixel_distance, 'PCK':nb_pck_pixel[i], 'Model': model_name})
        if model_name != 'sleap_unet':
            results_mc_pixel.append({'Threshold':pixel_distance, 'PCK':mc_pck_pixel[i], 'Model': model_name})




pck_df = pd.DataFrame(results_pck)
pixel_df = pd.DataFrame(results_pixel)
pixel_mc_df = pd.DataFrame(results_mc_pixel)
rmse_df = pd.DataFrame(results_rmse)

# plot the pck threshold
plot_pck = (
    p9.ggplot(pck_df, p9.aes(x='Threshold', y='PCK', color='Model')) +
    p9.geom_line() +
    p9.geom_point() +
    p9.labs(x='Threshold', y='PCK') +
    p9.ggtitle('PCK vs. threshold of body percent for nose-butt keypoints') +
    p9.scale_color_brewer(type='qual', palette='Set1') +
    p9.theme_bw()
)

plot_pixel = (
    p9.ggplot(pixel_df, p9.aes(x='Threshold', y='PCK', color='Model')) +
    p9.geom_line() +
    p9.geom_point() +
    p9.labs(x='Pixel', y='PCK') +
    p9.ggtitle('PCK vs. threshold of pixel distance for nose-butt keypoints') +
    p9.scale_color_brewer(type='qual', palette='Set1') +
    p9.theme_bw()
)


plot_mc_pixel = (
    p9.ggplot(pixel_mc_df, p9.aes(x='Threshold', y='PCK', color='Model')) +
    p9.geom_line() +
    p9.geom_point() +
    p9.labs(x='Pixel', y='PCK') +
    p9.ggtitle('PCK vs. threshold of pixel distance for maze corner keypoints') +
    p9.scale_color_brewer(type='qual', palette='Set1') +
    p9.theme_bw()
)


speed_plot = pck_df[pck_df['Threshold']==0.5]
speed_plot['Speed'] = model_speeds
speed_plot['Speed'] = speed_plot['Speed'].astype(float)
# plot speed vs accuracy
plot_speed_accuracy = (
    p9.ggplot(speed_plot, p9.aes(x='Speed', y='PCK', color='Model')) +
    p9.geom_point(size=4) +
    p9.ylim(0, 1) +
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


plot_pck.save('/projects/kumar-lab/choij/maze-gt-evaluation/plots/pck_thresholds.svg')
plot_pixel.save('/projects/kumar-lab/choij/maze-gt-evaluation/plots/pixel_threshold.svg')
plot_mc_pixel.save('/projects/kumar-lab/choij/maze-gt-evaluation/plots/pixel_maze_corners.svg')
plot_speed_accuracy.save('/projects/kumar-lab/choij/maze-gt-evaluation/plots/speed_accuracy.svg')
plot_rmse.save('/projects/kumar-lab/choij/maze-gt-evaluation/plots/rmse_keypoints.svg')

