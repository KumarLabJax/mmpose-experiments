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
