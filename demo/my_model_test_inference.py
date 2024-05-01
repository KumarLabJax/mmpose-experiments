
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

try:
    from google.colab.patches import cv2_imshow  # for image visualization in colab
except:
    local_runtime = True

import re, os
project_folder='/projects/kumar-lab/choij/mmpose/test-inference/compare-dlc-mmpose/segmented/all_frames/'
all_files = os.listdir(project_folder)
# cur_file='/projects/kumar-lab/choij/mmpose/test-inference/compare-dlc-mmpose/segmented/all_frames/000321.png'
for cur_file in all_files:
    pose_config = '/projects/kumar-lab/choij/mmpose/config_file.py'
    pose_checkpoint = '/projects/kumar-lab/choij/mmpose//work_dirs/best_coco_AP_epoch_120.pth'
    det_config = '/projects/kumar-lab/choij/mmpose/bbox_config_file.py'
    det_checkpoint = '/projects/kumar-lab/choij/mmpose//work_dirs/bbox/best_coco_bbox_mAP_epoch_259.pth'
    img = cur_file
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
                                    pred_instance.scores > 0.1)]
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
        out_file=None)
    vis_result = visualizer.get_image()
    if local_runtime:
        from IPython.display import Image, display
        import tempfile
        import os.path as osp
        import cv2
        tmpdir = '/projects/kumar-lab/choij/mmpose/test-inference/compare-dlc-mmpose/segmented/all_frames/output/0.1-confidence/'
        file_name = osp.join(tmpdir, str(cur_file) + '-out.png')
        cv2.imwrite(file_name, vis_result[:,:,::-1])
        display(Image(file_name))
    else:
        cv2_imshow(vis_result[:,:,::-1]) #RGB2BGR to fit cv2





