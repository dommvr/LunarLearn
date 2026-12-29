import numpy as np

import lunarlearn.core.backend.backend as backend
from lunarlearn.core import Tensor, ops



def yolo_decode(pred: Tensor,
                anchors,
                num_classes: int,
                stride: int,
                img_size) -> tuple[Tensor, Tensor, Tensor]:
    """
    Decode YOLO head output for one scale.

    pred: (B, A*(5+num_classes), H, W)
    anchors: (A, 2) w,h in pixels (input image scale)
    stride: downsample factor (e.g. 8, 16, 32)
    img_size: (img_h, img_w)

    Returns clipped xyxy boxes (B, AHW, 4), object probabilities (B, AHW)
    and independent class probabilities (B, AHW, num_classes).
    Centers are stride * (cell + sigmoid(offset)), sizes are anchor * exp(log_size)
    with log_size capped at log(1000/16).
    """
    boxes, obj, cls = _decode_logits(pred, anchors, num_classes, stride)
    img_h, img_w = img_size
    boxes = ops.clip(boxes, 0.0, [img_w, img_h, img_w, img_h])
    return boxes, ops.sigmoid(obj), ops.sigmoid(cls)


def _decode_logits(pred, anchors, num_classes, stride):
    """Decode unclipped boxes, retaining raw logits for stable cross-entropy."""
    xp = backend.get_array_module(pred.data)
    B, C, H, W = pred.shape
    A = len(anchors)

    anchors = xp.array(anchors, dtype=backend.DTYPE)
    pred = pred.reshape(B, A, 5 + num_classes, H, W)

    tx = pred[:, :, 0, :, :]
    ty = pred[:, :, 1, :, :]
    tw = pred[:, :, 2, :, :]
    th = pred[:, :, 3, :, :]
    to = pred[:, :, 4, :, :]          # objectness logit
    tcls = pred[:, :, 5:, :, :]       # (B, A, C, H, W)

    grid_y, grid_x = xp.meshgrid(xp.arange(H), xp.arange(W), indexing="ij")
    grid_x = grid_x.reshape(1, 1, H, W).astype(backend.DTYPE)
    grid_y = grid_y.reshape(1, 1, H, W).astype(backend.DTYPE)

    bx = (ops.sigmoid(tx) + grid_x) * stride
    by = (ops.sigmoid(ty) + grid_y) * stride

    anchor_w = anchors[:, 0].reshape(1, A, 1, 1)
    anchor_h = anchors[:, 1].reshape(1, A, 1, 1)

    # As in torchvision's BoxCoder, cap growth before exp. Above the
    # limit the size gradient is zero and finite, even for background cells.
    limit = float(np.log(1000 / 16))
    bw = ops.exp(ops.clip(tw, None, limit)) * anchor_w
    bh = ops.exp(ops.clip(th, None, limit)) * anchor_h

    x1 = bx - bw / 2.0
    y1 = by - bh / 2.0
    x2 = bx + bw / 2.0
    y2 = by + bh / 2.0

    boxes = ops.stack([x1, y1, x2, y2], axis=-1)  # (B, A, H, W, 4)
    boxes = boxes.reshape(B, A * H * W, 4)

    obj_logits = to.reshape(B, A * H * W)
    cls_logits = tcls.transpose(0, 1, 3, 4, 2)          # (B, A, H, W, C)
    cls_logits = cls_logits.reshape(B, A * H * W, num_classes)

    return boxes, obj_logits, cls_logits


def wh_iou(box_wh, anchors_wh, eps=1e-7):
    """
    IoU between a single box (w,h) and multiple anchors (A,2), ignoring center.
    box_wh: (2,)  [w, h]
    anchors_wh: (A,2)
    Return (A,) intersection / (union + eps). NaN raises ValueError.
    """
    xp = backend.get_array_module(box_wh, anchors_wh)
    if xp.isnan(box_wh).any() or xp.isnan(anchors_wh).any():
        raise ValueError("Box and anchor dimensions must not contain NaN")
    return _size_iou(xp, box_wh[0], box_wh[1], anchors_wh, eps)


def _size_iou(xp, w, h, anchors_wh, eps):
    """Broadcast scalar or column widths and heights over all anchors."""

    inter_w = xp.minimum(w, anchors_wh[:, 0])
    inter_h = xp.minimum(h, anchors_wh[:, 1])
    inter_area = xp.maximum(inter_w, 0.0) * xp.maximum(inter_h, 0.0)

    area_box = w * h
    area_anchors = anchors_wh[:, 0] * anchors_wh[:, 1]
    union = area_box + area_anchors - inter_area

    iou = inter_area / (union + eps)
    return iou


def build_targets_per_scale(gt_batch,
                            anchors_per_scale,
                            strides,
                            num_classes,
                            img_size):
    """Assign each valid box to its best size IoU over all scales.

    Args:
        gt_batch: List of B arrays or tensors (N_i, 5), or one Tensor
            (B, N, 5). Rows contain class, cx, cy, w, h in pixels.
            None and empty arrays represent images without objects.
        anchors_per_scale: Arrays (A_s, 2) of pixel widths and heights.
        strides: Grid spacing in pixels for each scale.
        num_classes: Number of classes C.
        img_size: Image height and width in pixels.

    Returns:
        One tensor (B, A_s, H_s, W_s, 5+C) per scale on the input device,
        containing objectness, clipped xyxy coordinates and one-hot classes.
        The first anchor wins equal IoUs. The last box wins cell collisions.
        Nonpositive sizes and centers outside the grid are ignored.

    Raises:
        ValueError: If ground truth or anchor sizes contain NaN.
    """
    img_h, img_w = img_size
    if isinstance(gt_batch, Tensor):
        gt_batch = gt_batch.data
    else:
        gt_batch = [gt.data if isinstance(gt, Tensor) else gt for gt in gt_batch]
    inputs = [gt for gt in gt_batch if gt is not None]
    batch = [gt for gt in inputs if gt.size]
    xp = backend.get_array_module(*(inputs or anchors_per_scale))
    # Transfer the ragged batch together. Reading even one GPU scalar per box
    # would force the host to wait for the device at every iteration.
    rows = xp.concatenate(batch) if batch else xp.empty((0, 5))
    gt = backend.to_device(rows, "cpu")
    anchor_xp = backend.get_array_module(*anchors_per_scale)
    anchors = backend.to_device(anchor_xp.vstack(anchors_per_scale), "cpu")
    if np.isnan(gt).any() or np.isnan(anchors).any():
        raise ValueError("Ground truth and anchors must not contain NaN")

    counts = [0 if boxes is None else len(boxes) for boxes in gt_batch]
    images = np.repeat(np.arange(len(gt_batch)), counts)
    slots = [(s, a) for s, group in enumerate(anchors_per_scale) for a in range(len(group))]
    targets = [
        np.zeros((len(gt_batch), len(group), img_h // stride, img_w // stride, 5 + num_classes),
                 dtype=backend.DTYPE)
        for group, stride in zip(anchors_per_scale, strides, strict=True)
    ]

    # Use double precision for corners, just like Python float arithmetic.
    classes, cx, cy, w, h = gt.astype(np.float64, copy=False).T
    valid = (w > 0) & (h > 0) & (cx >= 0) & (cy >= 0) & (cx < img_w) & (cy < img_h)
    sizes = gt[valid, 3:5].astype(backend.DTYPE, copy=False)
    ious = _size_iou(np, sizes[:, :1], sizes[:, 1:], anchors, 1e-7)
    best = ious.argmax(axis=1)
    corners = np.column_stack((cx - w/2, cy - h/2, cx + w/2, cy + h/2))
    corners = np.clip(corners, 0, [img_w, img_h, img_w, img_h])

    # Ordered writes make repeated indices deterministic, including the class.
    for n, k in zip(np.flatnonzero(valid), best, strict=True):
        s, a = slots[k]
        i, j = int(cy[n] / strides[s]), int(cx[n] / strides[s])
        target = targets[s]
        if i >= target.shape[2] or j >= target.shape[3]:
            continue
        cell = target[images[n], a, i, j]
        cell[0] = 1
        cell[1:5] = corners[n]
        cell[5:] = 0
        cls = int(classes[n])
        if 0 <= cls < num_classes:
            cell[5 + cls] = 1

    return [Tensor._from_result(xp.asarray(t)) for t in targets]


def _generate_anchors(anchor_sizes, aspect_ratios, feat_stride, feat_h, feat_w):
    """
    Generate anchors for a feature map of size (feat_h, feat_w).

    Returns:
        anchors: (N, 4) xp.ndarray with (x1, y1, x2, y2) in image pixel coords,
                    where N = feat_h * feat_w * num_anchors.
    """
    xp = backend.xp
    sizes = xp.array(anchor_sizes, dtype=backend.DTYPE)          # (S,)
    ratios = xp.array(aspect_ratios, dtype=backend.DTYPE)        # (R,)
    # w*h = size**2 and h/w = ratio. Ratio varies fastest within each size.
    sizes2 = sizes[:, None] ** 2
    ws = xp.sqrt(sizes2 / ratios)
    hs = xp.sqrt(sizes2 * ratios)
    A = ws.size

    # grid of centers in image coordinates
    stride = feat_stride
    shifts_x = xp.arange(feat_w, dtype=backend.DTYPE) * stride + stride * 0.5
    shifts_y = xp.arange(feat_h, dtype=backend.DTYPE) * stride + stride * 0.5
    shift_y, shift_x = xp.meshgrid(shifts_y, shifts_x, indexing="ij")  # (H,W)

    shift_x = shift_x.reshape(-1)  # (H*W,)
    shift_y = shift_y.reshape(-1)  # (H*W,)
    num_positions = shift_x.shape[0]

    # expand centers and anchor shapes
    # centers: (N_pos, 1) -> broadcast with (A,)
    center_x = shift_x[:, None]  # (N_pos,1)
    center_y = shift_y[:, None]  # (N_pos,1)

    # anchors dims: (1,A)
    ws = ws.reshape(1, A)
    hs = hs.reshape(1, A)

    x1 = center_x - 0.5 * ws
    y1 = center_y - 0.5 * hs
    x2 = center_x + 0.5 * ws
    y2 = center_y + 0.5 * hs

    anchors = xp.stack([x1, y1, x2, y2], axis=-1)  # (N_pos, A, 4)
    anchors = anchors.reshape(-1, 4)               # (N_pos*A, 4)

    return anchors


def _encode_boxes(proposals, gt_boxes):
    """
    Encode ground truth boxes relative to proposals.
    proposals: (N,4) xp array
    gt_boxes:  (N,4) xp array
    Returns: (N,4) deltas (dx,dy,dw,dh)
    """
    xp = backend.get_array_module(proposals, gt_boxes)
    px1, py1, px2, py2 = proposals[:, 0], proposals[:, 1], proposals[:, 2], proposals[:, 3]
    gx1, gy1, gx2, gy2 = gt_boxes[:, 0], gt_boxes[:, 1], gt_boxes[:, 2], gt_boxes[:, 3]

    pw = xp.maximum(px2 - px1, 1e-6)
    ph = xp.maximum(py2 - py1, 1e-6)
    pcx = px1 + 0.5 * pw
    pcy = py1 + 0.5 * ph

    gw = xp.maximum(gx2 - gx1, 1e-6)
    gh = xp.maximum(gy2 - gy1, 1e-6)
    gcx = gx1 + 0.5 * gw
    gcy = gy1 + 0.5 * gh

    dx = (gcx - pcx) / pw
    dy = (gcy - pcy) / ph
    dw = xp.log(gw / pw)
    dh = xp.log(gh / ph)

    deltas = xp.stack([dx, dy, dw, dh], axis=1)
    return deltas


def _decode_boxes(anchors, deltas):
    """
    Decode center offsets and log side ratios (Ren et al., 2015, Eq. 2).
    As in YOLO decoding, limit growth to 1000/16 before exponentiation.

    Args:
        anchors: (N, 4) xp.ndarray, (x1, y1, x2, y2)
        deltas:  (N, 4) Tensor or xp.ndarray with (dx, dy, dw, dh)

    Returns:
        boxes: (N, 4) xp.ndarray (x1, y1, x2, y2)
    """
    if isinstance(deltas, Tensor):
        deltas = deltas.data
    xp = backend.get_array_module(anchors, deltas)

    ax1 = anchors[:, 0]
    ay1 = anchors[:, 1]
    ax2 = anchors[:, 2]
    ay2 = anchors[:, 3]

    aw = ax2 - ax1
    ah = ay2 - ay1
    acx = ax1 + 0.5 * aw
    acy = ay1 + 0.5 * ah

    dx = deltas[:, 0]
    dy = deltas[:, 1]
    dw = deltas[:, 2]
    dh = deltas[:, 3]

    # predicted centers
    px = dx * aw + acx
    py = dy * ah + acy
    limit = float(np.log(1000 / 16))
    pw = xp.exp(xp.minimum(dw, limit)) * aw
    ph = xp.exp(xp.minimum(dh, limit)) * ah

    px1 = px - 0.5 * pw
    py1 = py - 0.5 * ph
    px2 = px + 0.5 * pw
    py2 = py + 0.5 * ph

    boxes = xp.stack([px1, py1, px2, py2], axis=1)
    return boxes


def box_iou_xyxy(boxes1, boxes2, eps=1e-7):
    """
    boxes1: (N,4), boxes2: (M,4)
    Return (N,M) intersection / (union + eps). NaN raises ValueError.
    """
    xp = backend.get_array_module(boxes1, boxes2)
    if xp.isnan(boxes1).any() or xp.isnan(boxes2).any():
        raise ValueError("Box coordinates must not contain NaN")
    if boxes1.shape[0] == 0 or boxes2.shape[0] == 0:
        return xp.zeros((boxes1.shape[0], boxes2.shape[0]), dtype=backend.DTYPE)

    b1 = boxes1[:, None, :]  # (N,1,4)
    b2 = boxes2[None, :, :]  # (1,M,4)

    x1 = xp.maximum(b1[..., 0], b2[..., 0])
    y1 = xp.maximum(b1[..., 1], b2[..., 1])
    x2 = xp.minimum(b1[..., 2], b2[..., 2])
    y2 = xp.minimum(b1[..., 3], b2[..., 3])

    inter_w = xp.maximum(x2 - x1, 0.0)
    inter_h = xp.maximum(y2 - y1, 0.0)
    inter_area = inter_w * inter_h

    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])

    area1 = area1[:, None]  # (N,1)
    area2 = area2[None, :]  # (1,M)

    union = area1 + area2 - inter_area
    iou = inter_area / (union + eps)
    return iou


def nms_xyxy(boxes, scores, iou_thresh):
    """Greedily suppress boxes whose IoU exceeds the threshold.

    Args:
        boxes: Array (N, 4) of xyxy coordinates.
        scores: Array (N,) of confidence scores.
        iou_thresh: Maximum overlap to retain, inclusive.

    Returns:
        Int64 indices on the input device in descending score order.
        Larger indices come first for tied scores.

    Raises:
        ValueError: If a box or score contains NaN.
    """
    xp = backend.get_array_module(boxes, scores)
    # Each choice depends on the preceding one. Keep the loop on the host
    # and reuse areas instead of synchronizing the GPU for every choice.
    boxes = backend.to_device(boxes, "cpu")
    scores = backend.to_device(scores, "cpu")
    if np.isnan(boxes).any():
        raise ValueError("Box coordinates must not contain NaN")
    if np.isnan(scores).any():
        raise ValueError("NMS scores must not contain NaN")
    x1, y1, x2, y2 = boxes.T
    areas = (x2 - x1) * (y2 - y1)
    order = np.argsort(scores, kind="stable")[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        rest = order[1:]
        if not rest.size:
            break
        width = np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest])
        height = np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest])
        intersection = np.maximum(width, 0.0) * np.maximum(height, 0.0)
        ious = intersection / (areas[i] + areas[rest] - intersection + 1e-7)
        order = rest[ious <= iou_thresh]

    return xp.asarray(keep, dtype=xp.int64)


def _clip_boxes_to_image(boxes, img_h, img_w):
    xp = backend.get_array_module(boxes)
    if xp.isnan(boxes).any():
        raise ValueError("Box coordinates must not contain NaN")
    x1 = xp.clip(boxes[:, 0], 0, img_w)
    y1 = xp.clip(boxes[:, 1], 0, img_h)
    x2 = xp.clip(boxes[:, 2], 0, img_w)
    y2 = xp.clip(boxes[:, 3], 0, img_h)
    return xp.stack([x1, y1, x2, y2], axis=1)


def _filter_small_boxes(boxes, min_size):
    xp = backend.get_array_module(boxes)
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    ws = x2 - x1
    hs = y2 - y1
    # Empty boxes have zero IoU, so NMS cannot remove them.
    if min_size == 0:
        return xp.where((ws > 0) & (hs > 0))[0]
    return xp.where((ws >= min_size) & (hs >= min_size))[0]


# F8: proposal matching and RCNN losses below are unverified training code.
def _training_targets(targets, shapes, num_classes=None):
    """Validate one annotation per image and detach it on the host."""
    if not isinstance(targets, (list, tuple)) or len(targets) != len(shapes):
        raise ValueError(f"Expected targets for {len(shapes)} images")

    def host(value):
        return backend.to_device(value.data if isinstance(value, Tensor) else value, "cpu")

    result = []
    for i, (target, (h, w)) in enumerate(zip(targets, shapes, strict=True)):
        if not isinstance(target, dict) or not {"boxes", "labels"} <= target.keys():
            raise ValueError(f"targets[{i}] must contain boxes and labels")
        boxes, labels = host(target["boxes"]), host(target["labels"])
        if boxes.ndim != 2 or boxes.shape[1] != 4 or boxes.dtype.kind not in "fiu":
            raise ValueError(f"Expected numeric (M, 4) boxes, got {boxes.shape}, {boxes.dtype}")
        boxes = boxes.astype(backend.DTYPE, copy=False)
        if (not np.isfinite(boxes).all() or (boxes[:, :2] < 0).any()
                or (boxes[:, 2:] > (w, h)).any() or (boxes[:, 2:] <= boxes[:, :2]).any()):
            raise ValueError(f"targets[{i}] needs finite positive-area xyxy boxes inside {(h, w)}")
        if labels.shape != (len(boxes),) or labels.dtype.kind not in "iu":
            raise ValueError(f"Expected {len(boxes)} integer labels, got {labels.shape}, {labels.dtype}")
        if (labels < 1).any() or (num_classes is not None and (labels >= num_classes).any()):
            raise ValueError(f"Expected foreground labels starting at 1 within the class range, got {labels}")
        result.append(dict(boxes=boxes, labels=labels.astype(np.int64, copy=False)))
    return result


def _match_proposals_targets(boxes, target, image_shape=None):
    """Sample host indices, class IDs and encoded offsets for one image.

    A shape selects RPN matching on fully contained anchors. Otherwise
    boxes are clipped proposals with ground truth already appended.
    """
    rpn = image_shape is not None
    indices = np.arange(len(boxes))
    if rpn:
        h, w = image_shape
        inside = (boxes[:, :2] >= 0).all(axis=1) & (boxes[:, 2:] <= (w, h)).all(axis=1)
        indices = indices[inside]
    gt = target["boxes"]
    labels = np.zeros(len(indices), dtype=np.int64)
    if len(gt) and len(indices):
        # Positive sides guarantee nonzero unions. An epsilon would move
        # exact threshold ties (e.g. 0.5) into the lower interval.
        iou = box_iou_xyxy(boxes[indices], gt, eps=0)
        match = iou.argmax(axis=1)
        overlap = iou[np.arange(len(indices)), match]
        if rpn:
            labels[overlap >= .3] = -1
            best = (iou == iou.max(axis=0)) & (iou > 0)
            labels[(overlap >= .7) | best.any(axis=1)] = 1
        else:
            positive = overlap >= .5
            labels[positive] = target["labels"][match[positive]]

    def sample(mask, limit):
        rows = np.flatnonzero(mask)
        return np.random.choice(rows, limit, replace=False) if len(rows) > limit else rows

    pos = sample(labels > 0, 128 if rpn else 32)
    neg = sample(labels == 0, (256 if rpn else 128) - len(pos))
    rows = np.concatenate((pos, neg))
    offsets = np.zeros((len(rows), 4), dtype=backend.DTYPE)
    if len(pos):
        offsets[:len(pos)] = _encode_boxes(boxes[indices[pos]], gt[match[pos]])
    return indices[rows], labels[rows], offsets


def _rcnn_loss(logits, deltas, labels, offsets):
    """Mean classification and positive-only Smooth L1 for either stage.

    RPN has one logit per row, the second stage has K logits and K boxes.
    Both denominators count all sampled rows across the batch.
    """
    from lunarlearn.amp import amp

    if amp.STATE.enabled:
        logits, deltas = amp._walk_and_cast((logits, deltas), backend.DTYPE, {})
    with amp._suspend_casting():
        n = len(labels)
        if not n:
            return logits.sum() * 0, deltas.sum() * 0
        xp = backend.get_array_module(logits.data)
        if logits.ndim == 1:
            cls = ops.binary_cross_entropy_with_logits(logits, xp.asarray(labels, dtype=logits.dtype))
        else:
            cls = ops.cross_entropy(logits, xp.asarray(labels), epsilon=0)

        pos = np.flatnonzero(labels > 0)
        if not len(pos):
            return cls, deltas.sum() * 0
        rows = xp.asarray(pos)
        if logits.ndim == 1:
            pred = deltas[rows]
        else:
            pred = deltas.reshape(n, logits.shape[1], 4)[rows, xp.asarray(labels[pos])]
        # Smooth L1 = Huber(beta) / beta. Undo Huber's mean over 4P
        # coordinates before dividing by the total number of samples.
        beta = 1/9
        reg = ops.huber(pred, xp.asarray(offsets[pos]), delta=beta)
        return cls, reg * (4 * len(pos) / (beta * n))


def _empty_detection(xp, dtype):
    return {"boxes": xp.empty((0, 4), dtype=dtype),
            "scores": xp.empty(0, dtype=dtype),
            "labels": xp.empty(0, dtype=xp.int64)}


def _rcnn_inference(class_logits, bbox_deltas, proposals_batch, image_shapes,
                    score_thresh=0.05, nms_thresh=0.5, max_detections=100):
    """Decode (N, C) logits and (N, 4*C) offsets in proposal order.

    Apply stable softmax, skip background class zero and suppress overlaps
    within each class on the host. Return xyxy boxes, scores and int64 labels
    per image on the logits' device. NaN coordinates or scores raise ValueError.
    """
    xp = backend.get_array_module(class_logits.data, bbox_deltas.data)
    logits = backend.to_device(class_logits.data, "cpu")
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs = exp / exp.sum(axis=1, keepdims=True)
    n, classes = probs.shape
    deltas = backend.to_device(bbox_deltas.data, "cpu").reshape(n, classes, 4)
    if np.isnan(probs).any() or np.isnan(deltas).any():
        raise ValueError("Detection scores and box deltas must not contain NaN")

    detections = []
    start = 0
    for props, shape in zip(proposals_batch, image_shapes, strict=True):
        props = backend.to_device(props.data if isinstance(props, Tensor) else props, "cpu")
        if np.isnan(props).any():
            raise ValueError("Proposal coordinates must not contain NaN")
        # RoIAlign preserves image order, including empty slices.
        rows = slice(start, start + len(props))
        start += len(props)
        boxes_all, scores_all, labels_all = [], [], []
        for cls_id in range(1, classes):
            scores = probs[rows, cls_id]
            selected = scores >= score_thresh
            if not selected.any():
                continue
            scores = scores[selected]
            boxes = _decode_boxes(props[selected], deltas[rows, cls_id][selected])
            boxes = _clip_boxes_to_image(boxes, *shape)
            valid = _filter_small_boxes(boxes, 0)
            if not valid.size:
                continue
            if valid.size != len(boxes):
                boxes, scores = boxes[valid], scores[valid]
            keep = nms_xyxy(boxes, scores, nms_thresh)
            boxes_all.append(boxes[keep])
            scores_all.append(scores[keep])
            labels_all.append(np.full(keep.size, cls_id, dtype=np.int64))

        if not boxes_all:
            detections.append(_empty_detection(xp, logits.dtype))
            continue
        scores = np.concatenate(scores_all)
        order = np.argsort(scores, kind="stable")[::-1][:max_detections]
        detections.append({
            "boxes": xp.asarray(np.concatenate(boxes_all)[order]),
            "scores": xp.asarray(scores[order]),
            "labels": xp.asarray(np.concatenate(labels_all)[order]),
        })
    return detections
