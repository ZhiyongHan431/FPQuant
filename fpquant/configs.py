"""Inference settings for the fingerprint detector and landmark heads."""


def detector_config():
    """RTMDet-tiny with a single fingerprint class."""
    common = dict(
        norm_cfg=dict(type="SyncBN"),
        act_cfg=dict(type="SiLU", inplace=True),
    )
    model = dict(
        type="RTMDet",
        data_preprocessor=dict(
            type="DetDataPreprocessor",
            mean=[103.53, 116.28, 123.675],
            std=[57.375, 57.12, 58.395],
            bgr_to_rgb=False,
        ),
        backbone=dict(
            type="CSPNeXt", arch="P5", expand_ratio=0.5,
            deepen_factor=0.167, widen_factor=0.375, channel_attention=True,
            **common,
        ),
        neck=dict(
            type="CSPNeXtPAFPN", in_channels=[96, 192, 384], out_channels=96,
            num_csp_blocks=1, expand_ratio=0.5, **common,
        ),
        bbox_head=dict(
            type="RTMDetSepBNHead", num_classes=1, in_channels=96,
            stacked_convs=2, feat_channels=96, with_objectness=False,
            exp_on_reg=False, share_conv=True, pred_kernel_size=1,
            anchor_generator=dict(type="MlvlPointGenerator", offset=0, strides=[8, 16, 32]),
            bbox_coder=dict(type="DistancePointBBoxCoder"),
            # The head reads use_sigmoid when constructing the class channels.
            loss_cls=dict(type="QualityFocalLoss", use_sigmoid=True, beta=2.0),
            **common,
        ),
        test_cfg=dict(
            nms_pre=30000, min_bbox_size=0, score_thr=0.001,
            nms=dict(type="nms", iou_threshold=0.65), max_per_img=300,
        ),
    )
    pipeline = [
        dict(type="mmdet.LoadImageFromNDArray"),
        dict(type="Resize", scale=(640, 640), keep_ratio=True),
        dict(type="Pad", size=(640, 640), pad_val=dict(img=(114, 114, 114))),
        dict(type="PackDetInputs", meta_keys=(
            "img_id", "img_path", "ori_shape", "img_shape", "scale_factor",
        )),
    ]
    return dict(default_scope="mmdet", model=model,
                test_dataloader=dict(dataset=dict(pipeline=pipeline)))


def pose_config(num_points):
    """RTMPose-X with one output channel per core or delta.

    A one-channel head requires a separate model trained on arch cores.
    """
    size = (1024, 1024)
    codec = dict(
        type="SimCCLabel", input_size=size, sigma=(5.66, 5.66),
        simcc_split_ratio=2.0, normalize=False, use_dark=False,
    )
    model = dict(
        type="TopdownPoseEstimator",
        data_preprocessor=dict(
            type="PoseDataPreprocessor",
            mean=[123.675, 116.28, 103.53],
            std=[58.395, 57.12, 57.375],
            bgr_to_rgb=True,
        ),
        backbone=dict(
            _scope_="mmdet", type="CSPNeXt", arch="P5", expand_ratio=0.5,
            deepen_factor=1.33, widen_factor=1.25, out_indices=(4,),
            channel_attention=True, norm_cfg=dict(type="SyncBN"),
            act_cfg=dict(type="SiLU"),
        ),
        head=dict(
            type="RTMCCHead", in_channels=1280, out_channels=num_points,
            input_size=size, in_featuremap_size=(32, 32),
            simcc_split_ratio=codec["simcc_split_ratio"], final_layer_kernel_size=7,
            gau_cfg=dict(
                hidden_dims=256, s=128, expansion_factor=2, dropout_rate=0.0,
                drop_path=0.0, act_fn="SiLU", use_rel_bias=False, pos_enc=False,
            ),
            decoder=codec,
        ),
        test_cfg=dict(flip_test=True),
    )
    pipeline = [
        dict(type="LoadImage"),
        dict(type="GetBBoxCenterScale"),
        dict(type="TopdownAffine", input_size=size),
        dict(type="PackPoseInputs"),
    ]
    return dict(default_scope="mmpose", model=model,
                test_dataloader=dict(dataset=dict(pipeline=pipeline)))
