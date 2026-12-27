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
    S = sizes.shape[0]
    R = ratios.shape[0]
    A = S * R   # anchors per spatial location

    # base anchor widths/heights for each (size, ratio)
    # ratio = h / w
    sizes2 = sizes ** 2.0
    # widths and heights for each combination (S,R)
    ws = []
    hs = []
    for s2 in sizes2:
        for r in ratios:
            w = xp.sqrt(s2 / r)
            h = xp.sqrt(s2 * r)
            ws.append(w)
            hs.append(h)
    ws = xp.array(ws, dtype=backend.DTYPE)  # (A,)
    hs = xp.array(hs, dtype=backend.DTYPE)  # (A,)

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


def _encode_boxes(self, proposals, gt_boxes):
    """
    Encode ground truth boxes relative to proposals.
    proposals: (N,4) xp array
    gt_boxes:  (N,4) xp array
    Returns: (N,4) deltas (dx,dy,dw,dh)
    """
    xp = backend.xp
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
    Decode box deltas relative to anchors.

    Args:
        anchors: (N, 4) xp.ndarray, (x1, y1, x2, y2)
        deltas:  (N, 4) Tensor or xp.ndarray with (dx, dy, dw, dh)

    Returns:
        boxes: (N, 4) xp.ndarray (x1, y1, x2, y2)
    """
    xp = backend.xp
    if isinstance(deltas, Tensor):
        deltas = deltas.to_compute()
    # anchors is already xp.ndarray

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
    pw = xp.exp(dw) * aw
    ph = xp.exp(dh) * ah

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


def _clip_boxes_to_image(self, boxes, img_h, img_w):
    xp = backend.xp
    x1 = xp.clip(boxes[:, 0], 0, img_w - 1)
    y1 = xp.clip(boxes[:, 1], 0, img_h - 1)
    x2 = xp.clip(boxes[:, 2], 0, img_w - 1)
    y2 = xp.clip(boxes[:, 3], 0, img_h - 1)
    return xp.stack([x1, y1, x2, y2], axis=1)


def _filter_small_boxes(self, boxes, min_size):
    xp = backend.xp
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    ws = x2 - x1
    hs = y2 - y1
    keep = xp.where((ws >= min_size) & (hs >= min_size))[0]
    return keep


def _match_proposals_targets(self, proposals_batch, targets, iou_pos=0.5, iou_neg=0.3):
    """
    Very simple matcher:
        - IoU >= iou_pos -> positive (class = gt label)
        - IoU <  iou_neg -> negative (class = 0, background)
        - in (iou_neg, iou_pos) ignored for training

    Args:
        proposals_batch: list of length B, each (N_i,4) xp array
        targets: list of length B, each dict:
                {"boxes": (M_i,4), "labels": (M_i,)}

    Returns:
        all_proposals: (N_total,4) xp array
        all_labels:    (N_total,) xp int64
        all_reg_targets: (N_total,4) xp array, filled only for positives,
                            zeros for others (we'll mask with labels>0)
    """
    xp = backend.xp
    all_props = []
    all_labels = []
    all_reg_tgts = []

    for b, props in enumerate(proposals_batch):
        if isinstance(props, Tensor):
            props = props.to_compute()
        boxes_gt = targets[b]["boxes"]
        labels_gt = targets[b]["labels"]
        if isinstance(boxes_gt, Tensor):
            boxes_gt = boxes_gt.to_compute()
        if isinstance(labels_gt, Tensor):
            labels_gt = labels_gt.to_compute()

        N = props.shape[0]
        if boxes_gt.shape[0] == 0 or N == 0:
            # all proposals = background
            all_props.append(props)
            all_labels.append(xp.zeros((N,), dtype=xp.int64))
            all_reg_tgts.append(xp.zeros((N, 4), dtype=backend.DTYPE))
            continue

        ious = self._box_iou_xyxy(props, boxes_gt)  # (N, M_i)
        max_iou = ious.max(axis=1)
        gt_idx = ious.argmax(axis=1)

        labels = xp.zeros((N,), dtype=xp.int64)  # 0 = background
        reg_targets = xp.zeros((N, 4), dtype=backend.DTYPE)

        pos_mask = max_iou >= iou_pos
        neg_mask = max_iou < iou_neg
        # ignore_mask = (~pos_mask) & (~neg_mask)

        # positives: assign class and bbox targets
        pos_indices = xp.where(pos_mask)[0]
        if pos_indices.size > 0:
            gt_ids = gt_idx[pos_indices]
            labels[pos_indices] = labels_gt[gt_ids]  # assumes labels_gt in [1..K]

            gt_boxes_matched = boxes_gt[gt_ids]          # (P,4)
            props_pos = props[pos_indices]                # (P,4)
            deltas = self._encode_boxes(props_pos, gt_boxes_matched)  # (P,4)
            reg_targets[pos_indices] = deltas

        # negatives: labels already 0, reg_targets zeros

        all_props.append(props)
        all_labels.append(labels)
        all_reg_tgts.append(reg_targets)

    all_props = xp.concatenate(all_props, axis=0)       # (N_total, 4)
    all_labels = xp.concatenate(all_labels, axis=0)     # (N_total,)
    all_reg_tgts = xp.concatenate(all_reg_tgts, axis=0) # (N_total, 4)

    return all_props, all_labels, all_reg_tgts


def _rcnn_loss(self, class_logits, bbox_deltas, proposals_batch, targets):
    """
    class_logits: (N_total, num_classes)
    bbox_deltas:  (N_total, num_classes*4)
    proposals_batch: list of (N_i,4) xp arrays
    targets: list[{"boxes":..., "labels":...}]
    """
    xp = backend.xp
    # match proposals to GTs
    props_all, labels_all, reg_targets_all = _match_proposals_targets(
        proposals_batch, targets
    )  # props_all (N,4) xp, labels_all (N,), reg_targets_all (N,4)

    # classification loss
    cls_labels = Tensor(labels_all, requires_grad=False)
    cls_loss = self.ce(class_logits, cls_labels)

    # bbox loss only for positives (labels > 0)
    pos_mask = labels_all > 0
    pos_idx = xp.where(pos_mask)[0]
    if pos_idx.size == 0:
        # no positives, just classification loss
        return cls_loss, Tensor(xp.array(0.0, dtype=backend.DTYPE), requires_grad=False)

    # gather positive deltas: bbox_deltas (N, num_classes*4)
    N, C4 = bbox_deltas.shape
    C = self.num_classes
    bbox_deltas = bbox_deltas.to_compute().reshape(N, C, 4)  # (N, C, 4)

    pos_labels = labels_all[pos_idx]  # (P,), each in [1..C-1]
    pos_reg_targets = reg_targets_all[pos_idx]  # (P,4)

    # pick the deltas corresponding to the GT class for each positive
    # indexes: (P,4)
    pred_pos = []
    for i, (idx, cls_id) in enumerate(zip(pos_idx, pos_labels)):
        cls_id = int(cls_id)
        pred_pos.append(bbox_deltas[idx, cls_id])  # (4,)
    pred_pos = xp.stack(pred_pos, axis=0)  # (P,4)

    pred_pos = Tensor(pred_pos, requires_grad=True, dtype=backend.DTYPE)
    target_pos = Tensor(pos_reg_targets, requires_grad=False, dtype=backend.DTYPE)

    reg_loss = self.reg_loss(pred_pos, target_pos)

    return cls_loss, reg_loss


def _rcnn_inference(self,
                    class_logits,
                    bbox_deltas,
                    proposals_batch,
                    image_shapes,
                    score_thresh=0.05,
                    nms_thresh=0.5,
                    max_detections=100):
    """
    Turn head outputs into final detections per image.

    Returns:
        detections: list of dicts:
            {"boxes": (N_i,4), "scores": (N_i,), "labels": (N_i,)}
    """
    xp = backend.xp
    # softmax over classes
    # you can also use your Activation("softmax") if you want
    logits_np = class_logits.to_compute()
    logits_max = logits_np.max(axis=1, keepdims=True)
    exp = xp.exp(logits_np - logits_max)
    probs = exp / xp.sum(exp, axis=1, keepdims=True)  # (N, C)

    N, C = probs.shape
    assert C == self.num_classes

    # reshape bbox_deltas to (N, C, 4)
    deltas_np = bbox_deltas.to_compute().reshape(N, C, 4)

    # concatenate all proposals into one big array already in proposals_batch order
    # we need to reconstruct per-image grouping
    props_concat = []
    batch_indices = []
    for b, props in enumerate(proposals_batch):
        if isinstance(props, Tensor):
            props = props.to_compute()
        Nb = props.shape[0]
        if Nb == 0:
            continue
        props_concat.append(props)
        batch_indices.extend([b] * Nb)
    if len(props_concat) == 0:
        return [{"boxes": xp.zeros((0, 4), dtype=backend.DTYPE),
                    "scores": xp.zeros((0,), dtype=backend.DTYPE),
                    "labels": xp.zeros((0,), dtype=xp.int64)} for _ in range(len(proposals_batch))]

    props_concat = xp.concatenate(props_concat, axis=0)  # (N,4)
    batch_indices = xp.array(batch_indices, dtype=xp.int64)  # (N,)

    detections = []
    B = len(proposals_batch)
    for b in range(B):
        # select RoIs belonging to image b
        mask_b = (batch_indices == b)
        idx_b = xp.where(mask_b)[0]
        if idx_b.size == 0:
            detections.append({
                "boxes": xp.zeros((0, 4), dtype=backend.DTYPE),
                "scores": xp.zeros((0,), dtype=backend.DTYPE),
                "labels": xp.zeros((0,), dtype=xp.int64)
            })
            continue

        props_b = props_concat[idx_b]        # (Nb,4)
        probs_b = probs[idx_b]              # (Nb,C)
        deltas_b = deltas_np[idx_b]         # (Nb,C,4)

        boxes_all = []
        scores_all = []
        labels_all = []

        H_img, W_img = image_shapes[b]

        # per-class decode + NMS (skip background = 0)
        for cls_id in range(1, self.num_classes):
            scores_c = probs_b[:, cls_id]  # (Nb,)
            keep_score = scores_c >= score_thresh
            idx_keep = xp.where(keep_score)[0]
            if idx_keep.size == 0:
                continue

            scores_c = scores_c[idx_keep]
            props_c = props_b[idx_keep]
            deltas_c = deltas_b[idx_keep, cls_id, :]  # (Nc,4)

            boxes_c = self._decode_boxes(props_c, deltas_c)  # (Nc,4)

            # clip to image
            x1 = xp.clip(boxes_c[:, 0], 0, W_img - 1)
            y1 = xp.clip(boxes_c[:, 1], 0, H_img - 1)
            x2 = xp.clip(boxes_c[:, 2], 0, W_img - 1)
            y2 = xp.clip(boxes_c[:, 3], 0, H_img - 1)
            boxes_c = xp.stack([x1, y1, x2, y2], axis=1)

            # NMS
            keep = self._nms_xyxy(boxes_c, scores_c, nms_thresh)
            boxes_c = boxes_c[keep]
            scores_c = scores_c[keep]
            labels_c = xp.full((boxes_c.shape[0],), cls_id, dtype=xp.int64)

            boxes_all.append(boxes_c)
            scores_all.append(scores_c)
            labels_all.append(labels_c)

        if len(boxes_all) == 0:
            detections.append({
                "boxes": xp.zeros((0, 4), dtype=backend.DTYPE),
                "scores": xp.zeros((0,), dtype=backend.DTYPE),
                "labels": xp.zeros((0,), dtype=xp.int64)
            })
            continue

        boxes_all = xp.concatenate(boxes_all, axis=0)
        scores_all = xp.concatenate(scores_all, axis=0)
        labels_all = xp.concatenate(labels_all, axis=0)

        # limit to max_detections
        if boxes_all.shape[0] > max_detections:
            order = xp.argsort(scores_all)[::-1][:max_detections]
            boxes_all = boxes_all[order]
            scores_all = scores_all[order]
            labels_all = labels_all[order]

        detections.append({
            "boxes": boxes_all,
            "scores": scores_all,
            "labels": labels_all
        })

    return detections