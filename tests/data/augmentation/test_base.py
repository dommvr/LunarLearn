"""Containers of transforms, and the image datasets with random transforms."""

from collections import Counter

import numpy as np
import pytest

from lunarlearn.core.backend import backend
from lunarlearn.data.augmentation import (
    ApplyToKey,
    ApplyToXY,
    ColorJitter,
    Compose,
    Invert,
    RandomAffine,
    RandomApply,
    RandomChoice,
)
from lunarlearn.data.dataloader import CSVImageDataset, ImageDataset
from tests.data.augmentation.checks import assert_image, image


def _add(value):
    return lambda sample: sample + [value]


def test_compose_applies_the_transforms_in_order(device):
    assert Compose([_add(1), _add(2), _add(3)])([]) == [1, 2, 3]
    assert Compose(_add(i) for i in range(3))([]) == [0, 1, 2]
    sample = object()
    assert Compose([])(sample) is sample


def test_compose_scales_uint8_once(device):
    img = image(dtype=np.uint8)
    actual = Compose([Invert(p=1), Invert(p=1)])(backend.xp.asarray(img))
    assert_image(actual, img / 255, device=device)


@pytest.mark.parametrize("p", [0.0, 0.3, 1.0])
def test_random_apply_probability(lunar, p):
    transform = RandomApply(_add(1), p=p)
    n = 2000
    share = sum(transform([]) == [1] for _ in range(n)) / n
    # Five standard deviations of the mean of n draws with probability p.
    assert abs(share - p) <= 5 * np.sqrt(p * (1 - p) / n)


def test_random_choice_takes_one_transform_with_equal_chances(lunar):
    transform = RandomChoice(_add(i) for i in range(3))
    n = 2000
    counts = Counter(tuple(transform([])) for _ in range(n))
    assert set(counts) == {(0,), (1,), (2,)}
    for count in counts.values():
        assert abs(count / n - 1 / 3) <= 5 * np.sqrt(2 / 9 / n)


@pytest.mark.parametrize("make", [
    lambda: RandomApply(_add(1), p=0.5),
    lambda: RandomChoice([_add(0), _add(1), _add(2)]),
], ids=["RandomApply", "RandomChoice"])
def test_random_containers_follow_set_seed(lunar, make):
    transform = make()

    def run():
        backend.set_seed(11)
        return [transform([]) for _ in range(30)]

    first = run()
    assert run() == first
    assert len({tuple(x) for x in first}) > 1


@pytest.mark.gpu
@pytest.mark.parametrize("make", [
    lambda: RandomApply(_add(1), p=0.5),
    lambda: RandomChoice([_add(0), _add(1), _add(2)]),
], ids=["RandomApply", "RandomChoice"])
def test_random_containers_make_the_same_choices_on_gpu(lunar, gpu, make):
    transform, results = make(), []
    for activate in (backend.use_cpu, backend.use_gpu):
        activate()
        backend.set_seed(11)
        results.append([transform([]) for _ in range(30)])
    assert results[0] == results[1]


def test_apply_to_xy(lunar):
    both = ApplyToXY(xy_transform=lambda x, y: (y, x))
    assert ApplyToXY(lambda x: x + 1)((1, 2)) == (2, 2)
    assert both((1, 2)) == (2, 1)
    # Further fields stay as they are.
    assert ApplyToXY(lambda x: x + 1)((1, 2, "path", None)) == (2, 2, "path", None)
    assert both((1, 2, "path")) == (2, 1, "path")
    assert ApplyToXY()((1, 2)) == (1, 2)
    for sample in ((1,), {"x": 1, "y": 2}, 3):
        with pytest.raises(TypeError, match="ApplyToXY"):
            both(sample)


def test_apply_to_key(lunar):
    sample = {"id": 7, "image": 1, "label": 2}
    out = ApplyToKey("image", lambda x: x + 1)(sample)
    assert out == {"id": 7, "image": 2, "label": 2}
    assert list(out) == ["id", "image", "label"]
    assert sample == {"id": 7, "image": 1, "label": 2}
    with pytest.raises(KeyError, match="mask"):
        ApplyToKey("mask", abs)(sample)
    with pytest.raises(TypeError, match="ApplyToKey"):
        ApplyToKey("image", abs)((1, 2))


@pytest.mark.parametrize("kind", ["folder", "csv"])
def test_image_datasets_with_random_transforms(device, tmp_path, kind):
    """The sample is the transform of the stored pixels, in NumPy also when the GPU is active."""
    pillow = pytest.importorskip("PIL.Image")
    pixels = np.random.default_rng(0).integers(0, 256, (2, 6, 8, 3)).astype(np.uint8)
    for name, picture in zip("ab", pixels, strict=True):
        (tmp_path / name).mkdir()
        pillow.fromarray(picture).save(tmp_path / name / "1.png")
    transform = Compose([RandomAffine(padding="border"), ColorJitter(0.2, 0.2, 0.2, 0.1)])
    if kind == "folder":
        dataset = ImageDataset(str(tmp_path), size=(6, 8), transform=transform)
    else:
        csv_file = tmp_path / "list.csv"
        csv_file.write_text("path,label\na/1.png,0\nb/1.png,1\n")
        dataset = CSVImageDataset(str(csv_file), str(tmp_path), size=(6, 8), transform=transform)
    for i, picture in enumerate(pixels):
        original = np.float32(picture.transpose(2, 0, 1) / 255)
        # The transforms have their own tests, so here they give the expected values on CPU.
        backend.use_cpu()
        backend.set_seed(i)
        expected = transform(original)
        if device == "gpu":
            backend.use_gpu(warmup=False)
        backend.set_seed(i)
        x, y = dataset[i]
        assert int(y) == i
        assert isinstance(x, np.ndarray)
        assert_image(x, expected, device="cpu")
        assert not np.allclose(x, original, atol=0.01)


@pytest.mark.gpu
def test_image_dataset_takes_a_gpu_result_back_to_the_host(lunar, gpu, tmp_path):
    """A transform of the user may return CuPy, but samples are always in NumPy."""
    pillow = pytest.importorskip("PIL.Image")
    pixels = np.random.default_rng(0).integers(0, 256, (6, 8, 3)).astype(np.uint8)
    (tmp_path / "a").mkdir()
    pillow.fromarray(pixels).save(tmp_path / "a" / "1.png")
    csv_file = tmp_path / "list.csv"
    csv_file.write_text("path,label\na/1.png,0\n")
    options = {"size": (6, 8), "transform": lambda img: gpu.asarray(img)[:, ::-1]}
    expected = pixels.transpose(2, 0, 1)[:, ::-1] / 255
    for dataset in (
        ImageDataset(str(tmp_path), **options),
        CSVImageDataset(str(csv_file), str(tmp_path), **options),
    ):
        x = dataset[0][0]
        assert isinstance(x, np.ndarray)
        np.testing.assert_allclose(x, expected, rtol=0, atol=1e-6)
