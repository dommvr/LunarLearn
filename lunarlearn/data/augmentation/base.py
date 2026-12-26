from lunarlearn.data.augmentation.utils import _choice, _rand


class Compose:
    """
    Apply several transforms one after another.

    Each transform gets the result of the previous one. Put Normalize after the color
    transforms, because they clip values to [0, 1].

    Parameters
    ----------
    transforms : iterable of callable
        Functions of one sample, in the order of application.

    Examples
    --------
    >>> transform = Compose([RandomHorizontalFlip(), ColorJitter(0.2), Normalize(0.5, 0.25)])
    >>> x = transform(img)
    """
    def __init__(self, transforms):
        self.transforms = list(transforms)

    def __call__(self, sample):
        for t in self.transforms:
            sample = t(sample)
        return sample


class RandomApply:
    """
    Apply a transform with the probability p, otherwise return the sample as it is.

    A sample that is not chosen is not converted either: a uint8 image stays uint8 with values
    0..255, while the image transforms return [0, 1]. Images that are stacked into one batch
    should therefore use the argument p of the transform itself, or start as floats in [0, 1].

    Parameters
    ----------
    transform : callable
        Function of one sample.
    p : float, default 0.5
        Probability of applying the transform.
    """
    def __init__(self, transform, p=0.5):
        self.transform = transform
        self.p = float(p)

    def __call__(self, sample):
        if _rand() < self.p:
            return self.transform(sample)
        return sample


class RandomChoice:
    """
    Apply one of several transforms, each with the same probability.

    Only the chosen transform sees the sample. If it does not convert images (e.g. a function
    of your own), a uint8 image stays uint8 with values 0..255 and is not scaled to [0, 1].

    Parameters
    ----------
    transforms : iterable of callable
        Functions of one sample.

    Raises
    ------
    ValueError
        When called without any transforms.
    """
    def __init__(self, transforms):
        self.transforms = list(transforms)

    def __call__(self, sample):
        return _choice(self.transforms)(sample)


class ApplyToXY:
    """
    Apply a transform to x only or (x,y) together for tuple samples.
    """
    def __init__(self, x_transform=None, xy_transform=None):
        self.x_t = x_transform
        self.xy_t = xy_transform

    def __call__(self, sample):
        if not isinstance(sample, (tuple, list)) or len(sample) < 2:
            raise TypeError("ApplyToXY expects (x,y) sample")
        x, y = sample[0], sample[1]
        if self.xy_t is not None:
            x, y = self.xy_t(x, y)
        elif self.x_t is not None:
            x = self.x_t(x)
        return (x, y) if len(sample) == 2 else (x, y, *sample[2:])


class ApplyToKey:
    """
    Apply an image transform to a specific dict key (e.g. "image").
    Leaves other fields unchanged.
    """
    def __init__(self, key, transform):
        self.key = key
        self.transform = transform

    def __call__(self, sample):
        if not isinstance(sample, dict):
            raise TypeError("ApplyToKey expects dict samples")
        out = dict(sample)
        out[self.key] = self.transform(out[self.key])
        return out
