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
