from numbers import Integral

import numpy as np

import lunarlearn.core.backend.backend as backend
from lunarlearn.nn import Module
from lunarlearn.nn.layers import BaseLayer, Conv2D, Flatten, Dense
from lunarlearn.core import Tensor, ops
from lunarlearn.train.models.detection.utils import (
    _clip_boxes_to_image, _decode_boxes, _empty_detection, _filter_small_boxes,
    _generate_anchors, _match_proposals_targets, _rcnn_inference, _rcnn_loss,
    _training_targets, nms_xyxy,
)


def _positive_int(name, value):
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value}")


class RPNHead(BaseLayer):
    """Ren et al. (2015) proposal head with a shared 3x3 convolution.

    channels (int) sets hidden width and num_anchors (int) sets anchors
    per location. Both must be positive or construction raises ValueError.
    Each anchor uses one foreground logit instead of two class logits.
    """
    def __init__(self,
                 channels: int,
                 num_anchors: int):
        super().__init__(trainable=True)
        _positive_int("channels", channels)
        _positive_int("num_anchors", num_anchors)
        self.conv = Conv2D(filters=channels,
                           kernel_size=3,
                           strides=1,
                           padding=1)
        self.objectness = Conv2D(filters=num_anchors,
                                 kernel_size=1,
                                 strides=1)
        self.bbox_deltas = Conv2D(filters=num_anchors*4,
                                  kernel_size=1,
                                  strides=1)
        
    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Map (N, C, H, W) to logits (N, A, H, W) and deltas (N, 4A, H, W)."""
        t = self.conv(x)
        t = ops.relu(t)
        obj_logits = self.objectness(t)
        bbox_deltas = self.bbox_deltas(t)
        return obj_logits, bbox_deltas
    

class RegionProposalNetwork(BaseLayer):
    """Single-level proposal network (Ren et al., 2015).

    For in_channels input channels, place anchors of area size**2 and
    height/width ratio at each cell center spaced feat_stride pixels apart.
    Defaults use five sizes (32 through 512) and three ratios (0.5, 1, 2).
    Reject nonpositive sides and sides below min_box_size (default 0).
    Keep pre_nms_topk (6000) candidates
    and post_nms_topk (1000) survivors at nms_thresh (0.7 IoU).
    Invalid geometry, limits or thresholds raise ValueError.

    Training samples up to 256 contained anchors per image, at most
    128 positive (IoU >= 0.7 or best nonzero overlap per object).
    Remaining anchors below 0.3 IoU are background. Gradients stop at
    proposal and detection selection and do not reach box coordinates.
    """
    def __init__(self,
                 in_channels: int,
                 anchor_sizes=(32, 64, 128, 256, 512),
                 aspect_ratios=(0.5, 1.0, 2.0),
                 feat_stride=16,
                 pre_nms_topk=6000,
                 post_nms_topk=1000,
                 nms_thresh=0.7,
                 min_box_size=0):
        super().__init__(trainable=True)

        for name, values in (("anchor_sizes", anchor_sizes), ("aspect_ratios", aspect_ratios)):
            if not len(values) or any(not np.isfinite(v) or v <= 0 for v in values):
                raise ValueError(f"{name} must contain positive finite values, got {values}")
        if not np.isfinite(feat_stride) or feat_stride <= 0:
            raise ValueError(f"feat_stride must be positive and finite, got {feat_stride}")
        _positive_int("pre_nms_topk", pre_nms_topk)
        _positive_int("post_nms_topk", post_nms_topk)
        if not 0 <= nms_thresh <= 1:
            raise ValueError(f"nms_thresh must be in [0, 1], got {nms_thresh}")
        if not np.isfinite(min_box_size) or min_box_size < 0:
            raise ValueError(f"min_box_size must be finite and nonnegative, got {min_box_size}")

        self.anchor_sizes = anchor_sizes
        self.aspect_ratios = aspect_ratios
        self.feat_stride = feat_stride
        self.pre_nms_topk = pre_nms_topk
        self.post_nms_topk = post_nms_topk
        self.nms_thresh = nms_thresh
        self.min_box_size = min_box_size

        self.num_anchors = len(anchor_sizes) * len(aspect_ratios)
        self.head = RPNHead(in_channels, self.num_anchors)

    def forward(self,
                feature: Tensor,
                image_shape: tuple[int, int],
                targets=None):
        """Return one (R_i, 4) xyxy array per image for (B, C, H, W) features.

        image_shape is a shared (height, width) or a list of per-image sizes.
        With training targets as in FasterRCNN, return (proposals, losses)
        with scalar loss_objectness and loss_rpn_box_reg. Invalid targets
        or NaNs raise ValueError.
        """
        xp = backend.get_array_module(feature.data)
        B, _, H, W = feature.shape
        shapes = image_shape if isinstance(image_shape[0], (tuple, list)) else [image_shape] * B
        training = self.training and targets is not None
        if training:
            targets = _training_targets(targets, shapes)
        A = self.num_anchors
        obj_logits, bbox_deltas = self.head(feature)

        # Match the anchor grid: (B, A, H, W) -> (B, H, W, A) -> (B, H*W*A).
        # Ranking logits is equivalent to ranking sigmoid probabilities.
        scores = obj_logits if training else obj_logits.data
        scores = scores.transpose(0, 2, 3, 1).reshape(B, H*W*A)
        # (B, 4A, H, W) -> (B, A, 4, H, W) -> (B, H, W, A, 4) -> (B, H*W*A, 4).
        deltas = bbox_deltas if training else bbox_deltas.data
        deltas = deltas.reshape(B, A, 4, H, W)
        deltas = deltas.transpose(0, 3, 4, 1, 2).reshape(B, H*W*A, 4)
        anchors = _generate_anchors(self.anchor_sizes, self.aspect_ratios, self.feat_stride, H, W)

        # Selection is discrete. Transfer once per batch before sorting and NMS.
        anchors = backend.to_device(anchors, "cpu")
        if training:
            samples = [_match_proposals_targets(anchors, target, shape)
                       for target, shape in zip(targets, shapes, strict=True)]
            indices, labels, offsets = zip(*samples, strict=True)
            rows = xp.asarray(np.concatenate([i * len(anchors) + idx for i, idx in enumerate(indices)]))
            cls, reg = _rcnn_loss(scores.reshape(-1)[rows], deltas.reshape(-1, 4)[rows],
                                  np.concatenate(labels), np.concatenate(offsets))
            scores, deltas = scores.data, deltas.data
        scores = backend.to_device(scores, "cpu")
        deltas = backend.to_device(deltas, "cpu").astype(backend.DTYPE, copy=False)
        if np.isnan(scores).any():
            raise ValueError("Objectness scores must not contain NaN")
        proposals_batch = []
        for logits, offsets, shape in zip(scores, deltas, shapes, strict=True):
            boxes = _clip_boxes_to_image(_decode_boxes(anchors, offsets), *shape)
            indices = _filter_small_boxes(boxes, self.min_box_size)
            if indices.size > self.pre_nms_topk:
                # Preserve index order for tied scores in nms_xyxy.
                indices = indices[np.argsort(logits[indices], kind="stable")[-self.pre_nms_topk:]]
            boxes = boxes[indices]
            keep = nms_xyxy(boxes, logits[indices], self.nms_thresh)
            proposals_batch.append(xp.asarray(boxes[keep[:self.post_nms_topk]]))
        if training:
            return proposals_batch, {"loss_objectness": cls, "loss_rpn_box_reg": reg}
        return proposals_batch


def _proposal_arrays(proposals, device):
    """Detach (R_i, 4) coordinates and move them to the feature device."""
    return [backend.to_device(p.data if isinstance(p, Tensor) else p, device) for p in proposals]


class RoIAlign(BaseLayer):
    """Single-level RoIAlign (He et al., 2017) with centers at half-cell offsets.

    output_size (pair of ints, default 7 by 7) gives the bin grid.
    spatial_scale (float, default 1) converts xyxy coordinates to feature
    units. Average sampling_ratio**2 evenly spaced bilinear samples per bin
    (default 1 at the center), extending edge pixels outside the map.
    Nonpositive dimensions, sampling ratio or scale raise ValueError.

    Gradients flow to features only, never to box coordinates or
    through proposal or detection selection.
    """
    def __init__(self, output_size=(7, 7), spatial_scale=1.0, sampling_ratio=1):
        super().__init__(trainable=False)
        self.out_h, self.out_w = output_size
        _positive_int("output height", self.out_h)
        _positive_int("output width", self.out_w)
        _positive_int("sampling_ratio", sampling_ratio)
        if not np.isfinite(spatial_scale) or spatial_scale <= 0:
            raise ValueError(f"spatial_scale must be positive and finite, got {spatial_scale}")
        self.spatial_scale = spatial_scale
        self.sampling_ratio = sampling_ratio

    def initialize(self, input_shape):
        """Record the channel count and pooled dimensions for each region."""
        self.output_shape = (input_shape[-3], self.out_h, self.out_w)

    def _sample(self, pixels, batch, boxes):
        xp = backend.get_array_module(boxes)
        _, height, width, channels = pixels.shape
        r = self.sampling_ratio
        # Cell i is centered at (i + 0.5) * stride pixels. Inverting gives
        # i = pixel * spatial_scale - 0.5, as in aligned RoIAlign.
        left, top, right, bottom = (boxes * self.spatial_scale - 0.5).T

        def axis_grid(start, end, bins, length):
            count = bins * r
            fraction = (xp.arange(count, dtype=boxes.dtype) + 0.5) / count
            pos = start[:, None] + (end - start)[:, None] * fraction
            pos = xp.clip(pos, 0, length - 1)
            low = pos.astype(xp.int32)
            # Keep positions in master precision, even for half-precision features.
            weight = pos - low.astype(pos.dtype)
            return low, xp.minimum(low + 1, length - 1), weight.astype(pixels.dtype, copy=False)

        y0, y1, dy = axis_grid(top, bottom, self.out_h, height)
        x0, x1, dx = axis_grid(left, right, self.out_w, width)
        # Broadcast rows and columns over each region. Tensor indexing sums
        # gradients at repeated pixels, including samples clamped to an edge.
        batch = batch[:, None, None]
        dx = dx[:, None, :, None]
        dy = dy[:, :, None, None]
        upper = (pixels[batch, y0[:, :, None], x0[:, None, :]] * (1 - dx)
                 + pixels[batch, y0[:, :, None], x1[:, None, :]] * dx)
        lower = (pixels[batch, y1[:, :, None], x0[:, None, :]] * (1 - dx)
                 + pixels[batch, y1[:, :, None], x1[:, None, :]] * dx)
        values = upper * (1 - dy) + lower * dy
        if r > 1:
            values = values.reshape(len(boxes), self.out_h, r, self.out_w, r, channels).mean(axis=(2, 4))
        return values.transpose(0, 3, 1, 2)

    def forward(self, features: Tensor, rois_batch):
        """Pool (B, C, H, W) features for a list of (R_i, 4) xyxy arrays.

        NumPy, CuPy and Tensor coordinates are detached and moved to the
        feature device. Return one (R_i, C, out_h, out_w) Tensor per image, differentiable
        with respect to features. Invalid batch lengths or NaNs raise ValueError.
        """
        xp = backend.get_array_module(features.data)
        if len(rois_batch) != features.shape[0]:
            raise ValueError(f"Expected {features.shape[0]} arrays of boxes, got {len(rois_batch)}")
        rois_batch = _proposal_arrays(rois_batch, features.device)
        counts = [len(boxes) for boxes in rois_batch]
        boxes = xp.concatenate(rois_batch).astype(backend.DTYPE, copy=False)
        if xp.isnan(boxes).any():
            raise ValueError("RoI coordinates must not contain NaN")
        batch = xp.concatenate([xp.full(n, i, dtype=xp.int32) for i, n in enumerate(counts)])
        pixels = features.transpose(0, 2, 3, 1)
        # Bound each sampled feature array to about 8 MiB during inference.
        size = self.out_h * self.out_w * self.sampling_ratio**2 * features.shape[1]
        block = max(1, (8 << 20) // (size * features.data.itemsize))
        chunks = [self._sample(pixels, batch[i:i+block], boxes[i:i+block])
                  for i in range(0, max(1, len(boxes)), block)]
        pooled = chunks[0] if len(chunks) == 1 else ops.concatenate(chunks, axis=0)
        if len(counts) == 1:
            return [pooled]
        outputs = []
        start = 0
        for n in counts:
            outputs.append(pooled[start:start+n])
            start += n
        return outputs


class FastRCNNHead(BaseLayer):
    """
    Two-FC head (Ren et al., 2015) with class-specific regression.

    in_channels and pool_h, pool_w (default 7 each) describe each RoI.
    num_classes includes background. Both hidden layers use hidden_dim
    units (default 1024). Nonpositive dimensions raise ValueError.

    Input:
        roi_feats: (N, C, H, W) (after RoIAlign)
    Output:
        class_logits: (N, num_classes)
        bbox_deltas:  (N, num_classes * 4)
    """
    def __init__(self,
                 in_channels: int,
                 num_classes: int,
                 pool_h: int = 7,
                 pool_w: int = 7,
                 hidden_dim: int = 1024):
        super().__init__(trainable=True)
        _positive_int("in_channels", in_channels)
        _positive_int("pool_h", pool_h)
        _positive_int("pool_w", pool_w)
        _positive_int("num_classes", num_classes)
        _positive_int("hidden_dim", hidden_dim)
        self.in_channels = in_channels
        self.pool_h = pool_h
        self.pool_w = pool_w
        self.num_classes = num_classes

        self.flatten = Flatten()
        self.fc1 = Dense(nodes=hidden_dim, activation="relu")
        self.fc2 = Dense(nodes=hidden_dim, activation="relu")

        self.cls_score = Dense(nodes=num_classes)          # logits
        self.bbox_pred = Dense(nodes=num_classes * 4)      # class-specific boxes

    def forward(self, roi_feats: Tensor):
        """Return (N, K) logits and (N, 4K) offsets for (N, C, H, W) pooled features."""
        x = self.flatten(roi_feats)
        x = self.fc1(x)
        x = self.fc2(x)

        class_logits = self.cls_score(x)   # (N, num_classes)
        bbox_deltas = self.bbox_pred(x)    # (N, num_classes * 4)
        return class_logits, bbox_deltas
    

class FasterRCNN(Module):
    """
    Single-level Faster R-CNN (Ren et al., 2015):
      - backbone: returns feature map (B, C, H, W)
      - RPN: proposals per image
      - RoIAlign: fixed-size features per proposal
      - FastRCNN head: classification + box regression

    backbone_out_channels gives C and num_classes includes background.
    anchor_sizes, aspect_ratios and feat_stride use the RPN defaults.
    RoIAlign replaces RoI pooling with pool_size (default 7 by 7).
    Invalid channel counts, class counts or geometry raise ValueError.

    Boxes use xyxy pixel coordinates from 0 to W horizontally and 0 to H
    vertically. Fixed limits are a minimum score of 0.05, per-class NMS
    at 0.5 IoU and at most 100 detections per image.
    Training keeps up to 1000 proposals per image after NMS by default
    (2000 in Ren et al., 2015). It adds ground truth, then draws up to 128
    regions per image, including at most 32 positives (IoU >= 0.5).
    Sampling uses NumPy without replacement, seeded by backend.set_seed.
    Gradients do not pass through proposal or detection selection
    or reach box coordinates.
    """
    def __init__(self,
                 backbone: Module,
                 backbone_out_channels: int,
                 num_classes: int,
                 anchor_sizes=(32, 64, 128, 256, 512),
                 aspect_ratios=(0.5, 1.0, 2.0),
                 feat_stride=16,
                 pool_size=(7, 7)):
        super().__init__()

        self.backbone = backbone
        self.num_classes = num_classes

        self.rpn = RegionProposalNetwork(
            in_channels=backbone_out_channels,
            anchor_sizes=anchor_sizes,
            aspect_ratios=aspect_ratios,
            feat_stride=feat_stride
        )

        self.roi_align = RoIAlign(output_size=pool_size,
                                  spatial_scale=1.0 / feat_stride)

        self.head = FastRCNNHead(
            in_channels=backbone_out_channels,
            num_classes=num_classes,
            pool_h=pool_size[0],
            pool_w=pool_size[1],
            hidden_dim=1024
        )

    def forward(self,
                images: Tensor,
                image_shapes: list[tuple[int, int]] | None = None,
                targets=None):
        """Train or detect on (B, C, H, W) images.

        image_shapes lists unpadded (height, width), defaulting to (H, W).
        Training requires targets, one dict per image with finite in-image
        xyxy boxes (M, 4) and integer labels (M,) in [1, num_classes).
        NumPy, CuPy and Tensor inputs are accepted, including M = 0.
        Missing or invalid annotations, sizes or NaN scores raise ValueError.
        Training with the RPN in evaluation mode also raises ValueError.

        Return four equally weighted scalars: loss_objectness (binary CE),
        loss_classifier (CE), loss_rpn_box_reg and loss_box_reg (Smooth L1
        with beta=1/9 on positives only). Divide each sum by the sample count
        of its stage. Both stages encode (dx/w, dy/h, log(w_gt/w), log(h_gt/h))
        using center differences and unweighted offsets.

        In eval mode ignore targets and return one dict per image with
        boxes (R, 4), scores (R,) and foreground labels (R,).

        Example:
            model.train()
            sum(model(images, targets=targets).values()).backward()
        """
        batch, _, h, w = images.shape
        if image_shapes is None:
            image_shapes = [(h, w)] * batch
        if len(image_shapes) != batch or any(
            not (0 < height <= h and 0 < width <= w) for height, width in image_shapes
        ):
            raise ValueError(f"Expected {batch} image sizes inside {(h, w)}, got {image_shapes}")
        if self.training:
            if not self.rpn.training:
                raise ValueError(
                    "FasterRCNN is training but rpn is in eval mode. Call model.rpn.train() "
                    "to compute proposal losses and use frozen to freeze weights."
                )
            targets = _training_targets(targets, image_shapes, self.num_classes)
        features = self.backbone(images)
        if self.training:
            proposals, losses = self.rpn(features, image_shapes, targets=targets)
            regions, labels, offsets = [], [], []
            for props, target in zip(proposals, targets, strict=True):
                boxes = np.concatenate((backend.to_device(props, "cpu"), target["boxes"]))
                idx, classes, encoded = _match_proposals_targets(boxes, target)
                regions.append(boxes[idx])
                labels.append(classes)
                offsets.append(encoded)
            proposals = regions
        else:
            proposals = _proposal_arrays(self.rpn(features, image_shapes), features.device)
            if not any(len(p) for p in proposals):
                xp = backend.get_array_module(features.data)
                return [_empty_detection(xp, features.dtype) for _ in proposals]

        pooled = self.roi_align(features, proposals)
        roi_batch = pooled[0] if len(pooled) == 1 else ops.concatenate(pooled, axis=0)
        class_logits, bbox_deltas = self.head(roi_batch)
        if self.training:
            cls, reg = _rcnn_loss(class_logits, bbox_deltas, np.concatenate(labels), np.concatenate(offsets))
            return {**losses, "loss_classifier": cls, "loss_box_reg": reg}
        return _rcnn_inference(class_logits, bbox_deltas, proposals, image_shapes)
