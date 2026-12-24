"""PolynomialFeatures, LabelEncoder and OneHotEncoder against scikit-learn."""

import numpy as np
import pytest
from sklearn import preprocessing as sk

from tests.helpers import _as_numpy

_DEVICES = ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)]


def _use(lunar, device):
    if device == "gpu":
        lunar.use_gpu(warmup=False)
        lunar.set_dtype("float32")


# ======================================================
# PolynomialFeatures
# ======================================================
# Different signs, a zero and no symmetric columns, so a wrong column order changes the result.
_X = np.array([[1.5, -2.0, 0.5], [0.0, 3.0, -1.25], [-0.75, 1.0, 2.0], [2.0, 0.25, -3.0]])


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("n_features", [1, 2, 3])
@pytest.mark.parametrize("interaction_only", [False, True])
@pytest.mark.parametrize("include_bias", [False, True])
@pytest.mark.parametrize("degree", [1, 2, 3])
def test_polynomial_features_match_sklearn(lunar, degree, include_bias, interaction_only, n_features, device):
    from lunarlearn.ml.preprocessing import PolynomialFeatures

    _use(lunar, device)
    options = {"degree": degree, "include_bias": include_bias, "interaction_only": interaction_only}
    X = _X[:, :n_features]
    ours, reference = PolynomialFeatures(**options), sk.PolynomialFeatures(**options)
    actual = _as_numpy(ours.fit_transform(lunar.Tensor(X)))
    expected = reference.fit_transform(X)

    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=1e-6 if device == "gpu" else 1e-12)
    np.testing.assert_array_equal(np.array(ours.powers_), reference.powers_)
    assert ours.n_input_features_ == n_features
    assert ours.n_output_features_ == reference.n_output_features_


@pytest.mark.parametrize("interaction_only", [False, True])
@pytest.mark.parametrize(("degree", "n_features"), [(4, 3), (5, 2)])
def test_polynomial_features_higher_degree(lunar, degree, n_features, interaction_only):
    # Every degree is built from the previous one. With interaction_only the groups above
    # n_features are empty.
    from lunarlearn.ml.preprocessing import PolynomialFeatures

    X = _X[:, :n_features]
    options = {"degree": degree, "interaction_only": interaction_only}
    actual = PolynomialFeatures(**options).fit_transform(lunar.Tensor(X))
    expected = sk.PolynomialFeatures(**options).fit_transform(X)
    np.testing.assert_allclose(actual.numpy(), expected, rtol=1e-12)


def test_polynomial_features_degree_one_copies_data(lunar):
    from lunarlearn.ml.preprocessing import PolynomialFeatures

    X = lunar.Tensor(_X)
    result = PolynomialFeatures(degree=1, include_bias=False).fit_transform(X)
    np.testing.assert_array_equal(result.numpy(), _X)
    assert not np.shares_memory(result.data, X.data)


@pytest.mark.parametrize("degree", [0, -1, 2.7])
def test_polynomial_features_wrong_degree(lunar, degree):
    from lunarlearn.ml.preprocessing import PolynomialFeatures

    with pytest.raises((ValueError, TypeError), match="degree"):
        PolynomialFeatures(degree=degree).fit(lunar.Tensor(_X))


# ======================================================
# Encoders
# ======================================================
# Negative categories with gaps, neither sorted nor equally frequent.
_LABELS = np.array([5, -3, 2, 5, 9, -3, 5, 0])
# Below, between and above the known categories.
_UNKNOWN = [-7, 3, 99]


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.float64])
def test_one_hot_encoder_matches_sklearn(lunar, dtype, device):
    from lunarlearn.ml.preprocessing import OneHotEncoder

    _use(lunar, device)
    column = _LABELS[:, None].astype(dtype)
    ours, reference = OneHotEncoder(), sk.OneHotEncoder(sparse_output=False)
    actual = ours.fit_transform(lunar.Tensor(column, dtype=dtype))
    assert actual.dtype == (np.float32 if device == "gpu" else np.float64)
    np.testing.assert_array_equal(_as_numpy(actual), reference.fit_transform(column))
    np.testing.assert_array_equal(_as_numpy(ours.categories_), reference.categories_[0])
    assert ours.n_categories_ == 5

    new = np.array([[9], [0], [0], [-3]], dtype=dtype)
    actual = ours.transform(lunar.Tensor(new, dtype=dtype))
    np.testing.assert_array_equal(_as_numpy(actual), reference.transform(new))


@pytest.mark.parametrize("dtype", ["float32", "int64"])
def test_one_hot_encoder_dtype(lunar, dtype):
    from lunarlearn.ml.preprocessing import OneHotEncoder

    result = OneHotEncoder(dtype=dtype).fit_transform(lunar.Tensor(_LABELS))
    assert result.dtype == np.dtype(dtype)
    np.testing.assert_array_equal(result.numpy(), _LABELS[:, None] == np.unique(_LABELS))


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.float64])
def test_label_encoder_values(lunar, dtype, device):
    from lunarlearn.ml.preprocessing import LabelEncoder

    _use(lunar, device)
    labels = lunar.Tensor(_LABELS, dtype=dtype)
    ours, reference = LabelEncoder().fit(labels), sk.LabelEncoder().fit(_LABELS)
    np.testing.assert_array_equal(_as_numpy(ours.classes_), reference.classes_)
    codes = ours.transform(labels)
    assert codes.shape == _LABELS.shape
    np.testing.assert_array_equal(_as_numpy(codes), reference.transform(_LABELS))
    np.testing.assert_array_equal(_as_numpy(ours.inverse_transform(codes)), _LABELS)
    new = lunar.Tensor(np.array([4, 0, 0, 2]), dtype=np.int64)
    np.testing.assert_array_equal(_as_numpy(ours.inverse_transform(new)), [9, -3, -3, 2])


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_label_encoder_dtypes(lunar, dtype, device):
    # Codes index arrays, and restored labels keep the dtype of the labels.
    from lunarlearn.ml.preprocessing import LabelEncoder

    _use(lunar, device)
    labels = lunar.Tensor(_LABELS, dtype=dtype)
    encoder = LabelEncoder().fit(labels)
    codes = encoder.transform(labels)
    assert codes.dtype == np.int64
    assert encoder.inverse_transform(codes).dtype == dtype


def _unknown_cases():
    """Return (encoder, label, device)."""
    for name in ("OneHotEncoder", "LabelEncoder"):
        for device in ("cpu", "gpu"):
            for label in _UNKNOWN:
                marks = [pytest.mark.gpu] if device == "gpu" else []
                yield pytest.param(name, label, device, marks=marks)


@pytest.mark.parametrize(("name", "label", "device"), _unknown_cases())
def test_unknown_category(lunar, name, label, device):
    from lunarlearn.ml import preprocessing

    _use(lunar, device)
    encoder = getattr(preprocessing, name)().fit(lunar.Tensor(_LABELS, dtype=np.int64))
    for values in ([label], [5, label, -3]):
        with pytest.raises(ValueError, match="(?i)unknown|unseen"):
            encoder.transform(lunar.Tensor(np.array(values), dtype=np.int64))


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("codes", [[-1], [0, 5], [0.0, 1.7]], ids=["low", "high", "fraction"])
def test_label_encoder_wrong_codes(lunar, codes, device):
    from lunarlearn.ml.preprocessing import LabelEncoder

    _use(lunar, device)
    encoder = LabelEncoder().fit(lunar.Tensor(_LABELS))
    with pytest.raises(ValueError):
        sk.LabelEncoder().fit(_LABELS).inverse_transform(np.array(codes))
    with pytest.raises(ValueError):
        encoder.inverse_transform(lunar.Tensor(codes))


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("container", ["tensor", "numpy", "list"])
def test_label_encoder_rejects_fractional_labels(lunar, container, device):
    # Classes are whole numbers (D-139, D-153). scikit-learn would encode 0.5 like any other value.
    from lunarlearn.ml.preprocessing import LabelEncoder

    _use(lunar, device)
    make = {"tensor": lunar.Tensor, "numpy": np.array, "list": list}[container]
    encoder = LabelEncoder().fit(lunar.Tensor(_LABELS))
    for method in (LabelEncoder().fit, encoder.transform):
        with pytest.raises(ValueError, match="(?i)whole|integer|fraction"):
            method(make([5.0, 0.5, 2.0]))


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.float64])
def test_label_encoder_fit_transform(lunar, dtype, device):
    from lunarlearn.ml.preprocessing import LabelEncoder

    _use(lunar, device)
    labels = lunar.Tensor(_LABELS, dtype=dtype)
    encoder = LabelEncoder()
    codes = encoder.fit_transform(labels)
    expected = LabelEncoder().fit(labels).transform(labels)
    assert codes.dtype == expected.dtype
    np.testing.assert_array_equal(_as_numpy(codes), _as_numpy(expected))
    np.testing.assert_array_equal(_as_numpy(codes), sk.LabelEncoder().fit_transform(_LABELS))
    np.testing.assert_array_equal(_as_numpy(encoder.classes_), np.unique(_LABELS))


@pytest.mark.parametrize("label", [2.001, 1.75, -0.25])
def test_label_encoder_rejects_small_fractions(lunar, label):
    from lunarlearn.ml.preprocessing import LabelEncoder

    encoder = LabelEncoder().fit(lunar.Tensor(_LABELS))
    for method in (LabelEncoder().fit, encoder.transform, encoder.inverse_transform):
        with pytest.raises(ValueError, match="(?i)whole|integer|fraction"):
            method([2.0, label])


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    "labels",
    [
        [2.0**63, 2.0**64],
        [5.0, -1e19],
        # The largest float64 number below 2**63 is still a label.
        [5.0, 2.0**63 - 1024],
    ],
    ids=["above", "below", "largest"],
)
@pytest.mark.filterwarnings("ignore:invalid value encountered in cast")
def test_label_encoder_int64_range(lunar, labels, device):
    # Float labels become int64, and all numbers outside its range would become one class.
    from lunarlearn.ml.preprocessing import LabelEncoder

    _use(lunar, device)
    values = np.array(labels)
    if max(abs(values)) < 2.0**63:
        encoder = LabelEncoder().fit(values)
        np.testing.assert_array_equal(_as_numpy(encoder.classes_), values.astype(np.int64))
        return
    encoder = LabelEncoder().fit(np.array([5.0, 7.0]))
    for method in (LabelEncoder().fit, encoder.transform):
        with pytest.raises(ValueError, match="int64|too large|range"):
            method(values)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.filterwarnings("ignore:invalid value encountered in cast")
def test_label_encoder_rejects_exactly_2_to_63(lunar, device):
    # The largest int64 number is 2**63 - 1, so the limit itself is already outside the range.
    from lunarlearn.ml.preprocessing import LabelEncoder

    _use(lunar, device)
    with pytest.raises(ValueError, match="int64"):
        LabelEncoder().fit(np.array([5.0, 2.0**63]))


@pytest.mark.parametrize(
    ("name", "attribute"), [("OneHotEncoder", "categories_"), ("LabelEncoder", "classes_")]
)
def test_encoder_owns_its_categories(lunar, name, attribute):
    # Sorted distinct labels equal the categories, but the encoder must not keep their array.
    from lunarlearn.ml import preprocessing

    labels = lunar.Tensor(np.array([-3, 0, 5]), dtype=np.int64)
    encoder = getattr(preprocessing, name)().fit(labels)
    assert not np.shares_memory(getattr(encoder, attribute), labels.data)


@pytest.mark.parametrize("container", ["numpy", "list"])
def test_fit_transform_keeps_large_labels(lunar, container):
    # fit_transform converts the data once for both steps, and this must not round them.
    from lunarlearn.ml.preprocessing import LabelEncoder

    lunar.set_dtype("float32")
    labels = np.array([2**24 + 1, 2**24, 2**24 + 2, 2**24 + 1])
    encoder = LabelEncoder()
    codes = encoder.fit_transform(labels if container == "numpy" else labels.tolist())
    np.testing.assert_array_equal(codes.numpy(), [1, 0, 2, 1])
    np.testing.assert_array_equal(encoder.inverse_transform(codes).numpy(), labels)


@pytest.mark.parametrize("name", ["OneHotEncoder", "LabelEncoder"])
@pytest.mark.parametrize("container", ["tensor", "numpy"])
def test_large_labels_stay_distinct(lunar, name, container):
    # float32 has no 2**24 + 1. Labels converted to the backend dtype would merge two classes.
    from lunarlearn.ml import preprocessing

    lunar.set_dtype("float32")
    labels = np.array([2**24 + 1, 2**24, 2**24 + 2, 2**24 + 1])
    values = lunar.Tensor(labels, dtype=np.int64) if container == "tensor" else labels
    result = getattr(preprocessing, name)().fit(values).transform(values).numpy()
    codes = result.argmax(axis=1) if name == "OneHotEncoder" else result
    np.testing.assert_array_equal(codes, [1, 0, 2, 1])
