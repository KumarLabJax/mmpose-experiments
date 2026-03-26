# MMPose config: DeepPose on Maze-Corners dataset (4 keypoints: tl, tr, br, bl)
# Part of the configs-maze-corners/ experiment set.
# See README.md for training instructions and path setup.
# -----------------------------------------------------------------------
# NOTE: data_root and annotation paths below are set to internal cluster
# paths used during the experiments. Update them for your environment.
# -----------------------------------------------------------------------
_base_ = ['/mmpose/configs/_base_/default_runtime.py']

# runtime
train_cfg = dict(max_epochs=210, val_interval=10)

# optimizer
optim_wrapper = dict(optimizer=dict(
    type='Adam',
    lr=1e-3,
))

# learning policy
param_scheduler = [
    dict(
        type='LinearLR', begin=0, end=500, start_factor=0.001,
        by_epoch=False),  # warm-up
    dict(
        type='MultiStepLR',
        begin=0,
        end=train_cfg['max_epochs'],
        milestones=[170, 200],
        gamma=0.1,
        by_epoch=True)
]

# automatically scaling LR based on the actual training batch size
auto_scale_lr = dict(base_batch_size=512)

# codec settings
codec = dict(type='RegressionLabel', input_size=(192, 256))

# model settings
model = dict(
    type='TopdownPoseEstimator',
    data_preprocessor=dict(
        type='PoseDataPreprocessor',
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        bgr_to_rgb=True),
    backbone=dict(
        type='MobileNetV2',
        widen_factor=1.,
        out_indices=(7, ),
        init_cfg=dict(
            type='Pretrained',
            prefix='backbone.',
            checkpoint='https://download.openmmlab.com/mmpose/top_down/'
            'mobilenetv2/mobilenetv2_coco_256x192-d1e58e7b_20200727.pth')),
    neck=dict(type='GlobalAveragePooling'),
    head=dict(
        type='RLEHead',
        in_channels=1280,
        num_joints=4,
        loss=dict(type='RLELoss', use_target_weight=True),
        decoder=codec),
    test_cfg=dict(
        flip_test=False,
        shift_coords=True,
    ),
)

# base dataset settings
dataset_type = 'CocoDataset'
data_mode = 'topdown'
data_root = '/projects/kumar-lab/choij/mmpose/dataset/' # root of the dataset

# pipelines
train_pipeline = [
    dict(type='LoadImage'),
    dict(type='GetBBoxCenterScale'),
    dict(type='RandomBBoxTransform'),
    dict(type='TopdownAffine', input_size=codec['input_size']),
    dict(type='GenerateTarget', encoder=codec),
    dict(type='PackPoseInputs')
]
val_pipeline = [
    dict(type='LoadImage'),
    dict(type='GetBBoxCenterScale'),
    dict(type='TopdownAffine', input_size=codec['input_size']),
    dict(type='PackPoseInputs',
        meta_keys=('id', 'img_id', 'img_path', 'crowd_index', 'ori_shape',
                    'img_shape', 'input_size', 'input_center', 'input_scale', 'raw_ann_info', 'skeleton_links'))
]

# data loaders
train_dataloader = dict(
    batch_size=64,
    num_workers=2,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        data_mode=data_mode,
        ann_file='/projects/kumar-lab/choij/mmpose/coco-format/maze_corners/annotations/train_split.json', # path to annotation file
        data_prefix=dict(img='/projects/kumar-lab/choij/mmpose/coco-format/images/'), # path to images
        pipeline=train_pipeline,
    ))
val_dataloader = dict(
    batch_size=32,
    num_workers=2,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False, round_up=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        data_mode=data_mode,
        ann_file='/projects/kumar-lab/choij/mmpose/coco-format/maze_corners/annotations/val_split.json', # path to annotation file
        # bbox_file='/projects/kumar-lab/choij/mmpose/coco-format/annotations/val_split.json', # bbox file use for evaluation, not sure if this is right?
        data_prefix=dict(img='/projects/kumar-lab/choij/mmpose/coco-format/images/'), # path to images
        metainfo=dict(from_file='/projects/kumar-lab/choij/mmpose/dataset/maze_corners_meta.py'),
        test_mode=True,
        pipeline=val_pipeline,
    ))
test_dataloader = val_dataloader

# hooks
default_hooks = dict(checkpoint=dict(save_best='coco/AP', rule='greater'))

# evaluators
val_evaluator = dict(
    type='CocoMetric',
    ann_file='/projects/kumar-lab/choij/mmpose/coco-format/maze_corners/annotations/val_split.json') # path to annotation file
test_evaluator = val_evaluator