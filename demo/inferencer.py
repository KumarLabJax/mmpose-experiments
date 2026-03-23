"""
Run top-down inference (HRNet + YOLOv3) on a TopviewMouse5K image.

Uses trained Kumar Lab model checkpoints to run detection and pose estimation on a
single TopviewMouse5K frame. Intended as an interactive diagnostic script rather
than a batch pipeline. For batch inference see demo/batch_infer_topview.sh and
topdown_demo_with_mmdet.py.
"""

import mmcv
from mmcv import imread
import mmengine
from mmengine.registry import init_default_scope
import numpy as np

from mmpose.apis import inference_topdown
from mmpose.apis import init_model as init_pose_estimator
from mmpose.evaluation.functional import nms
from mmpose.registry import VISUALIZERS
from mmpose.structures import merge_data_samples

try:
    from mmdet.apis import inference_detector, init_detector
    has_mmdet = True
except (ImportError, ModuleNotFoundError):
    has_mmdet = False

local_runtime = False


# -----------------------------------------------------------------------
# NOTE: Paths below are set to the internal cluster paths used during the
# experiments described in the paper. Update these to point to your local
# data if adapting this script for another environment.
# -----------------------------------------------------------------------
img = '/projects/kumar-lab/choij/mmpose/TopviewMouse5K/openfield_images_test_split/img0003_4632.png'
pose_config = '/projects/kumar-lab/choij/mmpose/config_files/topview-hrnet-config.py'
pose_checkpoint = '/projects/kumar-lab/choij/mmpose/final_models/test-hrnet-best_coco_AP_epoch_60.pth'
det_config = '/projects/kumar-lab/choij/mmpose/config_files/topview-yolov3-config.py'
det_checkpoint = '/projects/kumar-lab/choij/mmpose/final_models/test-yolo-best_coco_bbox_mAP_epoch_266.pth'

device = 'cuda:0'
cfg_options = dict(model=dict(test_cfg=dict(output_heatmaps=True)))


# build detector
detector = init_detector(
    det_config,
    det_checkpoint,
    device=device
)


# build pose estimator
pose_estimator = init_pose_estimator(
    pose_config,
    pose_checkpoint,
    device=device,
    cfg_options=cfg_options
)

# init visualizer
pose_estimator.cfg.visualizer.radius = 3
pose_estimator.cfg.visualizer.line_width = 1
visualizer = VISUALIZERS.build(pose_estimator.cfg.visualizer)
# the dataset_meta is loaded from the checkpoint and
# then pass to the model in init_pose_estimator
visualizer.set_dataset_meta(pose_estimator.dataset_meta)


def visualize_img(img_path, detector, pose_estimator, visualizer,
                  show_interval, out_file):
    """Visualize predicted keypoints (and heatmaps) of one image."""
    # predict bbox
    scope = detector.cfg.get('default_scope', 'mmdet')
    if scope is not None:
        init_default_scope(scope)
    detect_result = inference_detector(detector, img_path)
    pred_instance = detect_result.pred_instances.cpu().numpy()
    bboxes = np.concatenate(
        (pred_instance.bboxes, pred_instance.scores[:, None]), axis=1)
    bboxes = bboxes[np.logical_and(pred_instance.labels == 0,
                                   pred_instance.scores > 0.3)]
    bboxes = bboxes[nms(bboxes, 0.3)][:, :4]
    # predict keypoints
    pose_results = inference_topdown(pose_estimator, img_path, bboxes)
    data_samples = merge_data_samples(pose_results)
    # show the results
    img = mmcv.imread(img_path, channel_order='rgb')
    visualizer.add_datasample(
        'result',
        img,
        data_sample=data_samples,
        draw_gt=False,
        draw_heatmap=True,
        draw_bbox=True,
        show=False,
        wait_time=show_interval,
        out_file=out_file,
        kpt_thr=0.3)


visualize_img(
    img,
    detector,
    pose_estimator,
    visualizer,
    show_interval=0,
    out_file='/projects/kumar-lab/choij/maze-gt-evaluation/gt-data-frames/topview/vis/test.png')

vis_result = visualizer.get_image()