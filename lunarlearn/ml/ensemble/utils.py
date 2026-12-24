import lunarlearn.core.backend.backend as backend
from lunarlearn.core import Tensor



def _encode_labels(y: Tensor):
    """
    Encode arbitrary labels into 0..n_classes-1 and return (classes, encoded).
    """
    xp = backend.xp
    y_arr = y.data
    classes = xp.unique(y_arr)
    y_encoded = xp.searchsorted(classes, y_arr)
    return classes, y_encoded.astype("int64")