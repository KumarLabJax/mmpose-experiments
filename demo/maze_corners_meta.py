"""
Dataset metadata definition for the maze corners dataset.

Defines the MMPose dataset_info dict for the 4-keypoint maze corners dataset:
top-left (tl), top-right (tr), bottom-right (br), bottom-left (bl). This dict
is referenced by MMPose config files in configs-maze-corners/ that use a custom
dataset class instead of the built-in COCO dataset. These models are trained and
used as part of the batch inference pipeline (vm/extract-bottom-up.sh) to spatially
normalize mouse positions within the maze, but corner detection accuracy is not
reported in the manuscript.
"""

dataset_info = dict(
    dataset_name='MazeCorners',
    keypoint_info={
        0:
        dict(
            name='tl', 
             id=0, 
             color=[51, 153, 255], 
             type='upper', 
             swap='tr'),
        1:
        dict(
            name='tr',
            id=1,
            color=[51, 153, 255],
            type='upper',
            swap='tl'),
        2:
        dict(
            name='br',
            id=1,
            color=[51, 153, 255],
            type='lower',
            swap='bl'),
        3:
        dict(
            name='bl',
            id=1,
            color=[51, 153, 255],
            type='lower',
            swap='br')
    },
    skeleton_info={
        0:
        dict(link=('tl','tr','br','bl'), id=0, color=[0, 255, 0])
    },
    joint_weights=[
        1., 1., 1., 1.
    ],
    sigmas=[
        0.05, 0.05, 0.05, 0.05
    ])
