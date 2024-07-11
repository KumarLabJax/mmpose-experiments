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


final_gt = read_in_data(gt)
gt_nose_butt = nose_butt_extract(final_gt)
# need the body lengths for a pck comparison
body_lengths = get_gt_body_lengths(final_gt)

# read in csvs
final_dlc = read_in_dlc(dlc)
final_td_yolo_hrnet = read_in_data(td_yolo_hrnet)
final_bu_dekr = read_in_data(bu_dekr)

all_models = [final_dlc, final_td_yolo_hrnet, final_bu_dekr]


# Calculate pixel errors for DLC
dlc_errors = calculate_pixel_error(final_gt, final_dlc)
# Calculate pixel errors for mmpose networks
td_yolo_hrnet_errors = calculate_pixel_error(final_gt, final_td_yolo_hrnet)
bu_dekr_errors = calculate_pixel_error(final_gt, final_bu_dekr)


# extract out just the nose and butts for each model to look at pck specifically for nose-butt
dlc_nose_butt = nose_butt_extract(final_dlc)
td_yolo_hrnet_nose_butt = nose_butt_extract(final_td_yolo_hrnet)
bu_dekr_nose_butt = nose_butt_extract(final_bu_dekr)


# get pixel errors to be able to then calculate pck after
dlc_nb_error = calculate_pixel_error(gt_nose_butt, dlc_nose_butt)
td_yolo_hrnet_nb_error = calculate_pixel_error(gt_nose_butt, td_yolo_hrnet_nose_butt)
bu_dekr_nb_error = calculate_pixel_error(gt_nose_butt, bu_dekr_nose_butt)



# thresholds for pck computation
thresholds = np.arange(0.1, 1.1, 0.1)
# Compute PCK values for dlc and mmpose for the range of thresholds
dlc_nb_pcks = compute_pck_for_thresholds(body_lengths, dlc_nb_error, 2, thresholds)
td_yolo_hrnet_nb_pcks = compute_pck_for_thresholds(body_lengths, td_yolo_hrnet_nb_error, 2, thresholds)
bu_dekr_nb_pcks = compute_pck_for_thresholds(body_lengths, bu_dekr_nb_error, 2, thresholds)

# Combine results into a DataFrame
df = pd.DataFrame({
    'Threshold': np.tile(thresholds, 3),  # Adjust the number based on the number of models
    'PCK': np.concatenate([dlc_nb_pcks, td_yolo_hrnet_nb_pcks, bu_dekr_nb_pcks]),
    'Model': ['dlc'] * len(thresholds) + ['td_yolo_hrnet'] * len(thresholds) + ['bu_dekr'] * len(thresholds)
})

# Plot using plotnine
plot = (
    p9.ggplot(df, p9.aes(x='Threshold', y='PCK', color='Model')) +
    p9.geom_line() +
    p9.geom_point() +
    p9.labs(x='Threshold', y='PCK') +
    p9.ggtitle('PCK vs. threshold of body percent for nose-butt keypoints') +
    p9.theme_bw()
)

# Save the plot
plot.save('pck_thresholds.png')




# plot for pixel distance instead of % body length
ones = np.ones((1,163))
pixel_distances = np.arange(10, 110, 10)
dlc_nb_pck_pixel = compute_pck_for_kpt_distance(pixel_distances, dlc_nb_error, 2, ones)
td_yolo_hrnet_nb_pck_pixel = compute_pck_for_kpt_distance(pixel_distances, td_yolo_hrnet_nb_error, 2, ones)
bu_dekr_nb_pck_pixel = compute_pck_for_kpt_distance(pixel_distances, bu_dekr_nb_error, 2, ones)


df_pixel = pd.DataFrame({
    'Pixel Error Distance': np.tile(pixel_distances, 3),
    'PCK': np.concatenate([dlc_nb_pck_pixel, td_yolo_hrnet_nb_pck_pixel, bu_dekr_nb_pck_pixel]),
    'Model': ['dlc'] * len(thresholds) + ['td_yolo_hrnet'] * len(thresholds) + ['bu_dekr'] * len(thresholds)
})

plot_pixel = (
    p9.ggplot(df_pixel, p9.aes(x='Pixel Error Distance', y='PCK', color='Model')) +
    p9.geom_line() +
    p9.geom_point() +
    p9.labs(x='Threshold', y='PCK') +
    p9.ggtitle('PCK vs. threshold of pixel distance for nose-butt keypoints') +
    p9.theme_bw()
)


plot_pixel.save('pixel_threshold.png')
