"""Shapes, colors and motion read back from generated images."""

import numpy as np

COLOR_NAMES = {
    (1, 0, 0): "red",
    (0, 1, 0): "green",
    (0, 0, 1): "blue",
    (1, 1, 0): "yellow",
    (0, 1, 1): "cyan",
    (1, 0, 1): "magenta",
    (1, 1, 1): "white",
}


def painted(image):
    """Return the (H, W) mask of the pixels that differ from a black background."""
    return (image > 0).any(axis=0)


def shape_of(mask):
    """
    Recognize one whole shape at any angle from its area and its farthest pixel.

    With R the distance from the center to the farthest point, the area divided by pi R^2 is
    1 for a circle, 2 / pi = 0.64 for a square and 3 sqrt(3) / (4 pi) = 0.41 for an
    equilateral triangle. The limits lie half way between them.
    """
    y, x = np.nonzero(mask)
    radius2 = ((y - y.mean()) ** 2 + (x - x.mean()) ** 2).max()
    ratio = len(y) / (np.pi * radius2)
    return "circle" if ratio > 0.82 else "square" if ratio > 0.52 else "triangle"


def center_of(mask):
    """Return the center (x, y) of the pixels in a mask."""
    y, x = np.nonzero(mask)
    return np.array([x.mean(), y.mean()])


def extent_of(mask):
    """Return the box (x1, y1, x2, y2) of the centers of the outermost pixels."""
    y, x = np.nonzero(mask)
    return np.array([x.min(), y.min(), x.max(), y.max()], dtype=np.float64)


def color_masks(image):
    """Return {color: mask} for every color of a (3, H, W) image except black."""
    colors = np.unique(image[:, painted(image)].T, axis=0)
    return {tuple(c): (image == c[:, None, None]).all(axis=0) for c in colors}


def color_name(color):
    return COLOR_NAMES[tuple(int(c > 0.5) for c in color)]


def upright_mask(label, box, size):
    """
    Draw the shape with this label (0 circle, 1 square, 2 triangle) and angle 0 from its box.

    The triangle has its horizontal side at y1 and the third corner at the bottom, (x1 + x2) / 2.
    """
    y, x = np.mgrid[:size, :size]
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    if label == 0:
        return (x - cx) ** 2 + (y - cy) ** 2 <= ((x2 - x1) / 2) ** 2
    inside = (x1 <= x) & (x <= x2) & (y1 <= y) & (y <= y2)
    if label == 1:
        return inside
    return inside & (np.abs(x - cx) <= (y2 - y) / (y2 - y1) * (x2 - x1) / 2)


def box_iou(a, b):
    width = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = width * height
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def bounce_path(start, velocity, low, high, steps):
    """Move by velocity each step. Behind a wall, stop at the wall and turn back."""
    path = [start]
    for _ in range(steps - 1):
        position = path[-1] + velocity
        if not low <= position <= high:
            position = min(max(position, low), high)
            velocity = -velocity
        path.append(position)
    return np.array(path)
