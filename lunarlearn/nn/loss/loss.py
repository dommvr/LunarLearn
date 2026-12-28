from lunarlearn.core import Tensor, ops



class BaseLoss:
    """Callable interface for loss functions."""

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def forward(self, *args, **kwargs):
        """Compute the loss from the positional and keyword inputs of a subclass.

        Raises:
            NotImplementedError: If the subclass does not define its loss.
        """
        raise NotImplementedError


class BinaryCrossEntropyDice(BaseLoss):
    """Add mean binary cross-entropy on logits to global Dice loss.

    For logits z and mask y, compute BCEWithLogits(z, y) + Dice(sigmoid(z), y)
    with Dice smoothing of 1.0.
    """

    def forward(self, predictions: Tensor, targets: Tensor) -> Tensor:
        """Compute the combined segmentation loss.

        Args:
            predictions (Tensor): Raw logits of shape (N, ...).
            targets (Tensor): Mask in [0, 1] with the same shape.

        Returns:
            Tensor: Scalar sum of the two losses.
        """
        return ops.binary_cross_entropy_dice(predictions, targets)
   

class BinaryCrossEntropyWithLogits(BaseLoss):
    """Mean binary cross-entropy for raw logits.

    For logit z and target y, average
    ``-y * log(sigmoid(z)) - (1 - y) * log(sigmoid(-z))`` over all elements.
    Apply this loss directly to the model's logits. It computes the log-sigmoid
    terms stably, including for large positive or negative logits.
    """

    def forward(self, predictions: Tensor, targets: Tensor) -> Tensor:
        """Compute the scalar loss.

        Args:
            predictions (Tensor): Raw logits, for example of shape (N,) or (N, 1).
            targets (Tensor): Labels in [0, 1], broadcastable with the logits.
                A target of shape (N,) becomes (N, 1) before broadcasting if
                the logits have multiple axes.

        Returns:
            Tensor: Scalar mean binary cross-entropy.
        """
        return ops.binary_cross_entropy_with_logits(predictions, targets)
  

class BinaryCrossEntropy(BaseLoss):
    """Mean binary cross-entropy for probabilities.

    For probability p and target y, average
    ``-y * log(clip(p)) - (1 - y) * log(clip(1 - p))`` over all elements.
    Each ``clip`` limits its argument to [eps, 1 - eps]. Use this loss for
    probabilities and ``BinaryCrossEntropyWithLogits`` for raw logits.

    Args:
        eps (float, optional): Probability floor. Defaults to 1e-8.
    """

    def __init__(self, eps: float = 1e-8):
        self.eps = eps

    def forward(self, predictions: Tensor, targets: Tensor) -> Tensor:
        """Compute the scalar loss.

        Args:
            predictions (Tensor): Probabilities in [0, 1], for example of shape
                (N,) or (N, 1).
            targets (Tensor): Labels in [0, 1], broadcastable with the predictions.
                A target of shape (N,) becomes (N, 1) before broadcasting if
                the predictions have multiple axes.

        Returns:
            Tensor: Scalar mean binary cross-entropy.
        """
        return ops.binary_cross_entropy(predictions, targets, epsilon=self.eps)


class CosineSimilarity(BaseLoss):
    """Average one minus the cosine similarity along axis 1.

    Divide each vector by max(L2 norm, eps) before taking the dot product.

    Args:
        eps (float, optional): Positive norm floor. Requires eps > 0. Defaults to 1e-8.

    Raises:
        ValueError: If an argument is outside its stated range, including NaN.
    """

    def __init__(self, eps: float = 1e-8):
        if not eps > 0:
            raise ValueError(f"Expected eps > 0, got {eps}")
        self.eps = eps

    def forward(self, predictions: Tensor, targets: Tensor) -> Tensor:
        """Compute the mean cosine distance.

        Args:
            predictions (Tensor): Vectors of shape (N, D).
            targets (Tensor): Matching vectors of shape (N, D).

        Returns:
            Tensor: Scalar mean distance.
        """
        return ops.cosine_similarity(predictions, targets, epsilon=self.eps)


class CrossEntropy(BaseLoss):
    """Mean cross-entropy for raw logits and class indices or class probabilities.

    Pass the model's logits directly to this loss, which applies log-softmax
    internally. For class logits z, their maximum m, and target index y, the
    loss at one position is ``log(sum_j(exp(z_j - m) + eps)) - (z_y - m)``.
    The result averages this value over all target positions.

    ``label_smoothing`` = a replaces the loss at a position by (1 - a) times
    this value plus a times its mean over all C classes taken as the target.
    Positions with the label ``ignore_index`` are left out: they do not enter
    the mean, also not its denominator, and their logits get no gradient. Use
    it for the padding of sequences, so that the model does not learn to
    predict it. If every position is ignored, the loss is NaN and the gradient
    is 0, as in PyTorch.

    Floating-point targets in the shape of the logits are class probabilities y,
    e.g. the labels from ``mixup_batch`` and ``cutmix_batch``. The loss at one
    position is then ``-sum_c(y_c * log p_c)``, where log p is the log-softmax
    above, and ``label_smoothing`` first replaces y by (1 - a) y + a / C. The
    result averages over the positions, not over the classes. As in PyTorch, the
    rows of y are neither checked nor normalized to the sum 1. A one-hot target
    gives the same loss as the class indices.

    Args:
        axis (int, optional): Class axis in the logits. Defaults to -1.
        eps (float, optional): Offset added to each shifted exponential in
            log-softmax. Defaults to 1e-8. Use 0 for standard cross-entropy.
        ignore_index (int, optional): Label of the positions to leave out. Any
            integer, e.g. -100 or the index of the padding token. Defaults to
            None, which uses all positions. Only for class indices.
        label_smoothing (float, optional): Share in [0, 1] of the target
            probability that is divided evenly among all classes. Defaults to 0.

    Raises:
        TypeError: If a non-None ``ignore_index`` is not a single integer
            or is a boolean. The constructor stores valid integers as Python ints.
        ValueError: If ``label_smoothing`` is outside [0, 1].

    Example:
        >>> from lunarlearn.core import Tensor
        >>> from lunarlearn.nn.loss import CrossEntropy
        >>> logits = Tensor([[2.0, 0.0]])
        >>> targets = Tensor([0], dtype="int64")
        >>> round(CrossEntropy()(logits, targets).item(), 6)
        0.126928
        >>> logits = Tensor([[2.0, 0.0], [5.0, 5.0]])
        >>> targets = Tensor([0, -100], dtype="int64")  # the second position is padding
        >>> round(CrossEntropy(ignore_index=-100)(logits, targets).item(), 6)
        0.126928
        >>> targets = Tensor([[0.7, 0.3], [0.0, 1.0]])  # class probabilities, e.g. from mixup
        >>> round(CrossEntropy()(logits, targets).item(), 6)
        0.710038
    """

    def __init__(
        self,
        axis: int = -1,
        eps: float = 1e-8,
        ignore_index: int | None = None,
        label_smoothing: float = 0.0,
    ):
        if not 0 <= label_smoothing <= 1:
            raise ValueError(f"Expected 0 <= label_smoothing <= 1, got {label_smoothing}")
        self.axis = axis
        self.eps = eps
        self.ignore_index = ops._integer(ignore_index, "ignore_index")
        self.label_smoothing = label_smoothing

    def forward(self, predictions: Tensor, targets: Tensor) -> Tensor:
        """Compute the scalar loss.

        Args:
            predictions (Tensor): Logits with at least two axes, for example
                shape (N, C) or shape (N, C, H, W) with axis=1.
            targets (Tensor or array): Integer indices in [0, C), where C is
                the class count, or equal to ``ignore_index``. The shape is
                that of the logits with the class axis removed, for example
                (N,) or (N, H, W). Or floating-point class probabilities in the
                shape of the logits, with the same class axis.

        Returns:
            Tensor: Scalar mean cross-entropy.

        Raises:
            TypeError: If ``ignore_index`` is not an integer.
            ValueError: If the logits have fewer than two axes, the target
                shape is incorrect, or a class index other than
                ``ignore_index`` is outside [0, C). Also for integer one-hot
                targets, which must first be converted to a floating-point
                dtype, and for class probabilities together with
                ``ignore_index``.
        """
        return ops.cross_entropy(
            predictions,
            targets,
            axis=self.axis,
            epsilon=self.eps,
            ignore_index=self.ignore_index,
            label_smoothing=self.label_smoothing,
        )


class Dice(BaseLoss):
    """Compute soft Dice loss over all elements of the batch together.

    For probabilities p, mask y and smoothing s, the loss is
    1 - (2 * sum(p * y) + s) / (sum(p) + sum(y) + s).

    With smooth=0, an empty mask and all-zero prediction give NaN (0/0).

    Args:
        smooth (float, optional): Offset for empty masks. Requires smooth >= 0. Defaults to 1.0.

    Raises:
        ValueError: If an argument is outside its stated range, including NaN.
    """

    def __init__(self, smooth: float = 1.0):
        if not smooth >= 0:
            raise ValueError(f"Expected smooth >= 0, got {smooth}")
        self.smooth = smooth

    def forward(self, predictions: Tensor, targets: Tensor) -> Tensor:
        """Compare flattened probabilities and targets.

        Args:
            predictions (Tensor): Probabilities of shape (N, ...).
            targets (Tensor): Mask with the same number of elements.

        Returns:
            Tensor: Scalar Dice loss.
        """
        return ops.dice(predictions, targets, smooth=self.smooth)


class Focal(BaseLoss):
    """Compute mean binary focal loss from logits.

    For elementwise binary cross-entropy b on logits, average
    alpha * (1 - exp(-b)) ** gamma * b over all elements.

    Args:
        alpha (float, optional): Weight applied to all terms. Requires alpha > 0. Defaults to 1.0.
        gamma (float, optional): Focusing exponent. Requires gamma >= 0. Defaults to 2.0.

    Raises:
        ValueError: If an argument is outside its stated range, including NaN.
    """

    def __init__(self, alpha: float = 1.0, gamma: float = 2.0):
        super().__init__()
        if not alpha > 0:
            raise ValueError(f"Expected alpha > 0, got {alpha}")
        if not gamma >= 0:
            raise ValueError(f"Expected gamma >= 0, got {gamma}")
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, predictions: Tensor, targets: Tensor) -> Tensor:
        """Downweight easy binary predictions.

        Args:
            predictions (Tensor): Raw logits of shape (N, ...).
            targets (Tensor): Elementwise labels in [0, 1], broadcastable
                with the logits.

        Returns:
            Tensor: Scalar mean focal loss.
        """
        return ops.focal(predictions, targets, alpha=self.alpha, gamma=self.gamma)


class Huber(BaseLoss):
    """Average Huber loss over all elements.

    For error e, use e**2 / 2 when abs(e) < delta and
    delta * (abs(e) - delta / 2) otherwise.

    Args:
        delta (float, optional): Positive transition threshold. Requires delta > 0. Defaults to 1.0.

    Raises:
        ValueError: If an argument is outside its stated range, including NaN.
    """

    def __init__(self, delta: float = 1.0):
        if not delta > 0:
            raise ValueError(f"Expected delta > 0, got {delta}")
        self.delta = delta

    def forward(self, predictions: Tensor, targets: Tensor) -> Tensor:
        """Compute the loss for prediction errors.

        Args:
            predictions (Tensor): Predicted values of shape (N, ...).
            targets (Tensor): Numerical values broadcastable with predictions.

        Returns:
            Tensor: Scalar mean Huber loss.
        """
        return ops.huber(predictions, targets, delta=self.delta)


class IoU(BaseLoss):
    """Compute one minus intersection over union for aligned boxes.

    Each pair contributes 1 - intersection_area / (union_area + eps).

    Args:
        eps (float, optional): Offset added to the union area. Requires eps > 0. Defaults to 1e-8.

    Raises:
        ValueError: If an argument is outside its stated range, including NaN.
    """

    def __init__(self, eps: float = 1e-8):
        if not eps > 0:
            raise ValueError(f"Expected eps > 0, got {eps}")
        self.eps = eps

    def forward(self, preds: Tensor, targets: Tensor) -> Tensor:
        """Compare boxes without reducing across pairs.

        Args:
            preds (Tensor): Boxes of shape (..., 4) in (xmin, ymin, xmax, ymax) order.
            targets (Tensor): Broadcastable boxes in the same format.

        Returns:
            Tensor: One loss per pair, with the broadcast shape of the leading axes.
        """
        return ops.iou_loss(preds, targets, eps=self.eps)


class KLDivergence(BaseLoss):
    """Compute a stabilized KL divergence from targets to predictions.

    For target t and prediction p, sum t * (log(t + eps) - log(clip(p)))
    along axis 1 and average over the remaining axes. The clipping interval
    is [eps, 1 - eps].

    Args:
        eps (float, optional): Target offset and prediction floor. Requires 0 < eps < 0.5. Defaults to 1e-8.

    Raises:
        ValueError: If an argument is outside its stated range, including NaN.
    """

    def __init__(self, eps: float = 1e-8):
        if not 0 < eps < 0.5:
            raise ValueError(f"Expected 0 < eps < 0.5, got {eps}")
        self.eps = eps

    def forward(self, predictions: Tensor, targets: Tensor) -> Tensor:
        """Compare probability distributions.

        Args:
            predictions (Tensor): Probabilities of shape (N, C).
            targets (Tensor): Target probabilities broadcastable with predictions.

        Returns:
            Tensor: Scalar mean divergence.
        """
        return ops.kl_divergence(predictions, targets, epsilon=self.eps)


class MeanAbsoluteError(BaseLoss):
    """Compute mean(abs(predictions - targets)) over all broadcast elements.
    """

    def forward(self, predictions: Tensor, targets: Tensor) -> Tensor:
        """Compare numerical values directly without encoding class indices.

        Args:
            predictions (Tensor): Predicted values of shape (N, ...).
            targets (Tensor): Numerical values broadcastable with predictions.

        Returns:
            Tensor: Scalar mean absolute error.
        """
        return ops.mean_absolute_error(predictions, targets)


class MeanSquaredError(BaseLoss):
    """Mean squared error over all elements after broadcasting.

    The loss is ``mean((predictions - targets) ** 2)``. Both arguments supply
    numerical values and support gradients when they require them.
    """

    def forward(self, predictions: Tensor, targets: Tensor) -> Tensor:
        """Compute the scalar loss.

        Args:
            predictions (Tensor): Predicted values, for example of shape (N, D).
            targets (Tensor): Target values of any shape broadcastable with the
                predictions, for example (N, D) or (N, 1).

        Returns:
            Tensor: Scalar mean squared error.

        Raises:
            ValueError: If the input shapes cannot be broadcast together.
        """
        return ops.mean_squared_error(predictions, targets)


class Triplet(BaseLoss):
    """Compute a margin loss on normalized embeddings.

    Map each vector x to (x + eps) / (norm(x + eps, 2) + 1e-8) along axis 1.
    For the transformed anchor a, positive p and negative n, average
    max(0, ||a - p||**2 - ||a - n||**2 + margin).

    Args:
        margin (float, optional): Required squared distance gap. Requires margin > 0. Defaults to 0.2.
        eps (float, optional): Coordinate offset before normalization. Requires eps >= 0. Defaults to 1e-8.

    Raises:
        ValueError: If an argument is outside its stated range, including NaN.
    """

    def __init__(self, margin: float = 0.2, eps: float = 1e-8):
        if not margin > 0:
            raise ValueError(f"Expected margin > 0, got {margin}")
        if not eps >= 0:
            raise ValueError(f"Expected eps >= 0, got {eps}")
        self.margin = margin
        self.eps = eps

    def forward(self, anchor: Tensor, positive: Tensor, negative: Tensor) -> Tensor:
        """Compare positive and negative distances to each anchor.

        Args:
            anchor (Tensor): Reference embeddings of shape (N, D).
            positive (Tensor): Matching embeddings of shape (N, D).
            negative (Tensor): Nonmatching embeddings of shape (N, D).

        Returns:
            Tensor: Scalar mean triplet loss.
        """
        return ops.triplet(anchor, positive, negative, margin=self.margin, epsilon=self.eps)


class YOLOLoss(BaseLoss):
    """Sum per-scale means for YOLOv3 (Redmon and Farhadi, 2018).

    This variant uses mean 1 - IoU for localization and independent binary
    cross-entropies on logits. All anchors contribute to objectness. Only
    positives contribute to localization and classification. IoU uses
    unclipped predictions so oversized boxes can shrink. Keep annotations
    inside the image. Targets are clipped, so a prediction matching an
    out-of-bounds annotation cannot reach IoU 1 against its clipped target.
    Under autocast the loss runs in master precision.

    The return value is a tuple, so use a custom loop instead of Trainer.
    For (image, boxes) NumPy samples and a model returning a list of maps::

        import numpy as np
        from lunarlearn.data.dataloader import DataLoader
        from lunarlearn.train.models.detection.utils import build_targets_per_scale

        settings = anchors_per_scale, strides, num_classes, img_size
        loss = YOLOLoss(*settings)

        def collate_fn(batch):
            images, boxes = zip(*batch, strict=True)
            return np.stack(images), build_targets_per_scale(boxes, *settings)

        for images, targets in DataLoader(dataset, batch_size=2, collate_fn=collate_fn):
            model.zero_grad()
            total, *_ = loss(model(images), targets)
            total.backward()
            optimizer.step(model.parameters(with_layer=True))

    Args:
        anchors_per_scale (sequence): Pixel widths and heights (A, 2) per scale.
        strides (sequence of int): Grid spacing per scale in pixels.
        num_classes (int): Number of classes C.
        img_size (tuple): Image height and width in pixels.
        lambda_box, lambda_obj, lambda_cls (float): Weights of localization,
            objectness and classification respectively (default 1 each).
    """

    def __init__(self,
                 anchors_per_scale,
                 strides,
                 num_classes,
                 img_size,
                 lambda_box=1.0,
                 lambda_obj=1.0,
                 lambda_cls=1.0):
        self.anchors_per_scale = anchors_per_scale
        self.strides = strides
        self.num_classes = num_classes
        self.img_size = img_size

        self.lambda_box = lambda_box
        self.lambda_obj = lambda_obj
        self.lambda_cls = lambda_cls

    def forward(self, preds: list[Tensor], targets_per_scale: list[Tensor]):
        """Return the weighted total and unweighted box, object and class scalars.

        Args:
            preds: Raw maps (B, A*(5+C), H, W) in anchor order.
            targets_per_scale: Encoded tensors (B, A, H, W, 5+C) containing
                objectness, pixel xyxy and one-hot classes. Convert variable
                length annotations with build_targets_per_scale first.

        Raises:
            ValueError: If the number of scales is zero or inconsistent.
        """
        from lunarlearn.amp import amp
        from lunarlearn.core.backend import backend

        # Keep the cast in the graph. The loss scale can exceed the half range
        # before the per-cell means reduce its contribution to each gradient.
        if amp.STATE.enabled:
            preds = amp._walk_and_cast(preds, backend.DTYPE, {})
        with amp._suspend_casting():
            return self._loss(preds, targets_per_scale)

    def _loss(self, preds, targets_per_scale):
        from lunarlearn.train.models.detection.utils import _decode_logits

        if not preds or not (len(preds) == len(targets_per_scale) == len(self.anchors_per_scale) == len(self.strides)):
            raise ValueError("Provide one prediction, target, anchor group and stride per scale")
        total_box_loss = total_obj_loss = total_cls_loss = 0.0
        for pred, targets, anchors, stride in zip(
            preds, targets_per_scale, self.anchors_per_scale, self.strides, strict=True
        ):
            boxes, obj, cls = _decode_logits(pred, anchors, self.num_classes, stride)
            flat = targets.reshape(targets.shape[0], -1, 5 + self.num_classes)
            obj_true = flat[..., 0]
            total_obj_loss += ops.binary_cross_entropy_with_logits(obj, obj_true)

            positive = obj_true.data > 0.5
            if positive.any():
                total_box_loss += ops.iou_loss(boxes[positive], flat[..., 1:5][positive]).mean()
                total_cls_loss += ops.binary_cross_entropy_with_logits(cls[positive], flat[..., 5:][positive])
            else:
                # The mean of an empty set is undefined. This scale contributes zero.
                zero = Tensor(0.0, device=pred.device, dtype=pred.dtype)
                total_box_loss += zero
                total_cls_loss += zero

        total_loss = (self.lambda_box * total_box_loss +
                      self.lambda_obj * total_obj_loss +
                      self.lambda_cls * total_cls_loss)
        return total_loss, total_box_loss, total_obj_loss, total_cls_loss
