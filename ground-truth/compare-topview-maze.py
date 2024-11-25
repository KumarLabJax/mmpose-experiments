
import pandas as pd
import numpy as np
import scipy
import plotnine as p9
from models_utils import *

# Set up paths for the new dataset
prefix_df_locations = '/projects/kumar-lab/choij/maze-gt-evaluation/gt-data-frames/'
gt = str(prefix_df_locations) + 'gt_all_data.csv'
td_yolo_hrnet = str(prefix_df_locations) + 'maze-topview/maze_td_yolo_hrnet_all_data.csv'
td_yolo_deeppose = str(prefix_df_locations) + 'maze-topview/maze_td_yolo_deeppose_all_data.csv'
td_defdetr_deeppose = str(prefix_df_locations) + 'maze-topview/maze_td_defdetr_deeppose_all_data.csv'
td_defdetr_hrnet = str(prefix_df_locations) + 'maze-topview/maze_td_defdetr_hrnet_all_data.csv'
td_retinanet_deeppose = str(prefix_df_locations) + 'maze-topview/maze_td_retinanet_deeppose_all_data.csv'
bu_dekr = str(prefix_df_locations) + 'maze-topview/maze_bu_dekr_all_data.csv'
td_retinanet_hrnet = str(prefix_df_locations) + 'maze-topview/maze_td_retinanet_hrnet_all_data.csv'


# Read in the ground truth and model data
final_gt = read_in_data(gt)
body_lengths = get_gt_body_lengths(final_gt)
final_gt = nose_butt_extract(final_gt)

# Read in the model CSVs
final_td_yolo_hrnet = read_in_data(td_yolo_hrnet)
final_td_yolo_hrnet = filter_keypoints_topview_nb(final_td_yolo_hrnet)
final_td_yolo_hrnet = reformat_model_data(final_td_yolo_hrnet,final_gt)

final_td_yolo_deeppose = read_in_data(td_yolo_deeppose)
final_td_yolo_deeppose = filter_keypoints_topview_nb(final_td_yolo_deeppose)
final_td_yolo_deeppose = reformat_model_data(final_td_yolo_deeppose,final_gt)

final_td_defdetr_deeppose = read_in_data(td_defdetr_deeppose)
final_td_defdetr_deeppose = filter_keypoints_topview_nb(final_td_defdetr_deeppose)
final_td_defdetr_deeppose = reformat_model_data(final_td_defdetr_deeppose,final_gt)

final_td_defdetr_hrnet = read_in_data(td_defdetr_hrnet)
final_td_defdetr_hrnet = filter_keypoints_topview_nb(final_td_defdetr_hrnet)
final_td_defdetr_hrnet = reformat_model_data(final_td_defdetr_hrnet,final_gt)

final_td_retinanet_deeppose = read_in_data(td_retinanet_deeppose)
final_td_retinanet_deeppose = filter_keypoints_topview_nb(final_td_retinanet_deeppose)
final_td_retinanet_deeppose = reformat_model_data(final_td_retinanet_deeppose,final_gt)

final_bu_dekr = read_in_data(bu_dekr)
final_bu_dekr = filter_keypoints_topview_nb(final_bu_dekr)
final_bu_dekr = reformat_model_data(final_bu_dekr,final_gt)

final_td_retinanet_hrnet = read_in_data(td_retinanet_hrnet)
final_td_retinanet_hrnet = filter_keypoints_topview_nb(final_td_retinanet_hrnet)
final_td_retinanet_hrnet = reformat_model_data(final_td_retinanet_hrnet,final_gt)

all_models = [final_td_yolo_hrnet, final_td_yolo_deeppose, final_td_defdetr_deeppose, final_td_defdetr_hrnet, final_td_retinanet_deeppose, final_bu_dekr, final_td_retinanet_hrnet]  # Add other models here
model_names = ['td_yolo_hrnet', 'td_yolo_deeppose', 'td_defdetr_deeppose', 'td_defdetr_hrnet', 'td_retinanet_deeppose', 'bu_dekr', 'td_retinanet_hrnet']  # Add other model names here
model_speeds = ['9.71', '26.14', '15.66', '8.27', '13.68', '11.74', '7.39']  # Add other model speeds here

results_pck = []
results_pixel = []
results_rmse = []
thresholds = np.arange(0.1, 1.1, 0.1)
pixel_distances = np.arange(10, 110, 10)
num_keypoints = 2
ones = np.ones((1,163))
for model_name, final_model in zip(model_names, all_models):
    errors = calculate_pixel_error(final_gt, final_model)
    pcks = compute_pck_for_thresholds(body_lengths, errors, num_keypoints, thresholds)
    pck_pixel = compute_pck_for_kpt_distance(pixel_distances, errors, num_keypoints, ones)
    rmse = calculate_rmse(final_gt, final_model)
    results_rmse.append({'Model': model_name, 'Average RMSE': rmse})
    for i, threshold in enumerate(thresholds):
        results_pck.append({'Threshold': threshold, 'PCK': pcks[i], 'Model': model_name})
    for i, pixel_distance in enumerate(pixel_distances):
        results_pixel.append({'Threshold': pixel_distance, 'PCK': pck_pixel[i], 'Model': model_name})


pck_df = pd.DataFrame(results_pck)
pixel_df = pd.DataFrame(results_pixel)
rmse_df = pd.DataFrame(results_rmse)

plot_pck = (
    p9.ggplot(pck_df, p9.aes(x='Threshold', y='PCK', color='Model')) +
    p9.geom_line() +
    p9.geom_point() +
    p9.labs(x='Threshold', y='PCK') +
    p9.ggtitle('PCK vs. threshold of body percent for keypoints') +
    p9.ylim(0, 1) +
    p9.scale_color_brewer(type='qual', palette='Set1') +
    p9.theme_bw()
)

plot_pixel = (
    p9.ggplot(pixel_df, p9.aes(x='Threshold', y='PCK', color='Model')) +
    p9.geom_line() +
    p9.geom_point() +
    p9.labs(x='Pixel', y='PCK') +
    p9.ggtitle('PCK vs. threshold of pixel distance for keypoints') +
    p9.ylim(0, 1) +
    p9.scale_color_brewer(type='qual', palette='Set1') +
    p9.theme_bw()
)

# If you have speed information
speed_plot = pck_df[pck_df['Threshold'] == 0.5]
speed_plot['Speed'] = model_speeds
speed_plot['Speed'] = speed_plot['Speed'].astype(float)
plot_speed_accuracy = (
    p9.ggplot(speed_plot, p9.aes(x='Speed', y='PCK', color='Model')) +
    p9.geom_point(size=4) +
    p9.labs(x='Speed (fps)', y='PCK (0.5)') +
    p9.ggtitle('Speed vs. accuracy for keypoints') +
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
    p9.theme_bw()
)



# Save the plots
plot_pck.save('/projects/kumar-lab/choij/maze-gt-evaluation/plots/maze_topview_maze_pck_thresholds.png')
plot_pixel.save('/projects/kumar-lab/choij/maze-gt-evaluation/plots/maze_topview_maze_pixel_threshold.png')
plot_speed_accuracy.save('/projects/kumar-lab/choij/maze-gt-evaluation/plots/maze_topview_maze_speed_accuracy.png')
plot_rmse.save('/projects/kumar-lab/choij/maze-gt-evaluation/plots/maze_topview_maze_rmse_keypoints.png')
