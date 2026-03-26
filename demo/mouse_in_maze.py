"""
Dataset metadata definition for the mouse-in-maze dataset.

Defines the MMPose dataset_info dict for the 2-keypoint mouse pose dataset:
nose (id=0) and butt (id=1), connected by a single skeleton link. This dict
is referenced by MMPose config files in configs-maze-mouse/ that use a custom
dataset class instead of the built-in COCO dataset.
"""

dataset_info = dict(
    dataset_name='MouseInMaze',
    keypoint_info={
        0:
        dict(
            name='nose', 
             id=0, 
             color=[51, 153, 255], 
             type='upper', 
             swap=''),
        1:
        dict(
            name='butt',
            id=1,
            color=[51, 153, 255],
            type='lower',
            swap='')
    },
    skeleton_info={
        0:
        dict(link=('nose', 'butt'), id=0, color=[0, 255, 0])
    },
    joint_weights=[
        1., 1.
    ],
    sigmas=[
        0.05, 0.05
    ])
