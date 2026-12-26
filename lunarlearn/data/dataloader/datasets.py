import os
import numpy as np
import csv
import json
from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass

import lunarlearn.core.backend.backend as backend
from lunarlearn.core import Tensor
from lunarlearn.data.dataloader.utils import (_to_tensor_tree,
                                              _is_np_scalar,
                                              _check_columns,
                                              _check_equal_lengths,
                                              _one_hot,
                                              _pad_1d,
                                              _sample_index,
                                              _take_rows,
                                              _window_starts,
                                              _read_text_file,
                                              _tokenize_text)



@dataclass
class DatasetBundle:
    X: object
    y: object
    feature_names: list | None = None
    target_names: list | None = None
    description: str | None = None


class Dataset:
    """
    Base Dataset (map-style).
    Must implement __len__ and __getitem__.
    """
    def __init__(self, to_tensor=False):
        self.to_tensor = to_tensor

    def __len__(self):
        raise NotImplementedError

    def __getitem__(self, idx):
        raise NotImplementedError

    def _get_batch(self, indices):
        """
        Return the samples at indices, a list of integers, already stacked by field.

        The batch must equal the default collate of the single samples and own its memory.
        None means that the samples have to be read one by one.
        """
        return None


class IterableDataset:
    """
    Base class for streaming datasets (iterable-style).
    Must implement __iter__, returning samples one by one.
    """
    def __init__(self, to_tensor=False):
        self.to_tensor = to_tensor

    def __iter__(self):
        raise NotImplementedError


class ArrayDataset(Dataset):
    """
    Pair in-memory arrays X and Y along their leading sample axis.

    With to_tensor=True (default False), each sample keeps its input and label dtypes.

    Raises:
        ValueError: if X and Y have different lengths.
    """
    def __init__(self, X, Y, to_tensor=False):
        super().__init__(to_tensor=to_tensor)
        self.X = np.asarray(X)
        self.Y = np.asarray(Y)
        _check_equal_lengths({"X": len(self.X), "Y": len(self.Y)})
        self.m = self.X.shape[0]

    def __len__(self):
        return self.m

    def __getitem__(self, idx):
        x, y = self.X[idx], self.Y[idx]
        if self.to_tensor:
            x = Tensor(x, dtype=getattr(x, "dtype", None), requires_grad=False)
            y = Tensor(y, dtype=getattr(y, "dtype", None), requires_grad=False)
        return x, y

    def _get_batch(self, indices):
        # A subclass that changes __getitem__ must get a call for every sample.
        if type(self).__getitem__ is not ArrayDataset.__getitem__:
            return None
        batch = _take_rows((self.X, self.Y), indices)
        if batch is None:
            return None
        return _to_tensor_tree(tuple(batch)) if self.to_tensor else tuple(batch)


class GeneratorDataset(IterableDataset):
    """
    Wraps a Python generator as an iterable dataset.

    generator_fn should return an iterator/generator yielding samples.
    Samples can be (x,y), tuples, dicts, etc.
    """
    def __init__(self, generator_fn, length=None, to_tensor=False):
        super().__init__(to_tensor=to_tensor)
        self.generator_fn = generator_fn
        self.length = length

    def __len__(self):
        # Only return an int if it's known
        if self.length is None:
            raise TypeError("GeneratorDataset length is unknown (set length=... to enable __len__).")
        return int(self.length)

    def __iter__(self):
        for sample in self.generator_fn():
            if self.to_tensor:
                sample = _to_tensor_tree(sample)
            yield sample


class DictDataset(Dataset):
    """
    Map-style dataset returning dict samples.

    Supports:
      - list[dict] (most common)
      - dict of arrays/lists (columnar): {"image": X, "boxes": B, ...}

    A sample is a new dict, so the rows of the user stay unchanged. NumPy numbers become
    arrays without axes, or Tensors with to_tensor=True. Strings stay strings, also those from
    a NumPy column, and DataLoader returns them in a list.

    Raises:
        ValueError: if the columns have different lengths.
        TypeError: if data is neither a list nor a dict.
    """
    def __init__(self, data, to_tensor=False):
        super().__init__(to_tensor=to_tensor)
        if isinstance(data, dict):
            # columnar storage
            self._columnar = True
            self.data = data
            lengths = {name: len(column) for name, column in data.items()}
            _check_equal_lengths(lengths)
            self.m = next(iter(lengths.values()), 0)
        elif isinstance(data, (list, tuple)):
            self._columnar = False
            self.data = list(data)
            self.m = len(self.data)
        else:
            raise TypeError("DictDataset expects list[dict] or dict-of-arrays")

    def __len__(self):
        return self.m

    def __getitem__(self, idx):
        if self._columnar:
            sample = {k: v[idx] for k, v in self.data.items()}
        else:
            sample = self.data[idx]

        # Only wrap NumPy scalars. Strings and missing fields are metadata, and np.str_ is a
        # NumPy scalar as well.
        sample = {
            k: np.asarray(v) if _is_np_scalar(v) and not isinstance(v, str) else v
            for k, v in sample.items()
        }
        return _to_tensor_tree(sample) if self.to_tensor else sample

    def _get_batch(self, indices):
        # A subclass that changes __getitem__ must get a call for every sample.
        if type(self).__getitem__ is not DictDataset.__getitem__ or not self._columnar:
            return None
        rows = _take_rows(self.data.values(), indices)
        if rows is None:
            return None
        batch = dict(zip(self.data, rows, strict=True))
        return _to_tensor_tree(batch) if self.to_tensor else batch


class SequenceDataset(Dataset):
    """
    Map-style dataset for token sequences (ids) and optional labels.

    Each item returns a dict:
      {
        "input_ids": (L,) or (max_len,) int64,
        "attention_mask": (max_len,) int64 (if padded),
        "length": int64,
        "label": int64 or one-hot (optional)
      }

    If max_len is None -> returns variable-length input_ids, no mask.
    If max_len is set -> pads/truncates to max_len and returns mask.

    Raises ValueError for sequences and labels of different lengths, for a sequence longer
    than max_len with truncate=False, and for a one-hot label outside [0, num_classes).
    """
    def __init__(
        self,
        sequences,
        labels=None,
        max_len=None,
        pad_id=0,
        truncate=True,
        one_hot=False,
        num_classes=None,
        to_tensor=False,
    ):
        super().__init__(to_tensor=to_tensor)
        self.sequences = sequences
        self.labels = labels
        self.max_len = max_len
        self.pad_id = int(pad_id)
        self.truncate = truncate
        self.one_hot = one_hot
        self.num_classes = num_classes

        if labels is not None:
            _check_equal_lengths({"sequences": len(sequences), "labels": len(labels)})

        if one_hot and (num_classes is None):
            # infer if possible
            if labels is None:
                raise ValueError("one_hot=True requires labels and num_classes (or inferable labels)")
            self.num_classes = int(max(labels)) + 1

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        ids = self.sequences[idx]
        ids = np.asarray(ids, dtype=np.int64)

        if self.max_len is None:
            sample = {
                "input_ids": ids,
                "length": np.asarray(ids.shape[0], dtype=np.int64),
            }
        else:
            padded, mask, L = _pad_1d(ids, int(self.max_len), pad_id=self.pad_id, truncate=self.truncate)
            sample = {
                "input_ids": padded,
                "attention_mask": mask,
                "length": L,
            }

        if self.labels is not None:
            lab = self.labels[idx]
            if self.one_hot:
                y = _one_hot(lab, self.num_classes, backend.DTYPE)
            else:
                y = np.asarray(int(lab), dtype=np.int64)
            sample["label"] = y

        return _to_tensor_tree(sample) if self.to_tensor else sample
    

class PackedSequenceDataset(Dataset):
    """
    Packs many token sequences into one long stream and returns fixed-size blocks.

    Input:
      sequences: list of sequences (list[int] or xp arrays)
      sep_id: optional separator inserted between sequences (e.g., EOS)
      block_size: output block length, positive
      stride: positive step between blocks (default=block_size)
      next_token: if True, returns x/y shifted blocks
      drop_last: if True, drop the tokens after the last full block. If False, add one block
        that ends with the stream. It starts earlier than the stride says, so it has the full
        block_size and repeats some tokens. Only a stream shorter than one block gives a
        shorter block. TextFileDataset adds a shorter window instead.

    Output:
      - if next_token:
          {"input_ids": (block_size,), "labels": (block_size,)}
      - else:
          {"input_ids": (block_size,)}

    Raises ValueError if block_size or stride is not positive.
    """
    def __init__(
        self,
        sequences,
        block_size,
        stride=None,
        sep_id=None,
        next_token=True,
        drop_last=True,
        to_tensor=False,
    ):
        super().__init__(to_tensor=to_tensor)

        self.block_size = int(block_size)
        self.stride = int(stride) if stride is not None else int(block_size)
        self.sep_id = None if sep_id is None else int(sep_id)
        self.next_token = bool(next_token)
        self.drop_last = bool(drop_last)

        # Build one long token stream
        parts = []
        for seq in sequences:
            ids = np.asarray(seq, dtype=np.int64).ravel()
            parts.append(ids)
            if self.sep_id is not None:
                parts.append(np.asarray([self.sep_id], dtype=np.int64))

        if len(parts) == 0:
            self.stream = np.asarray([], dtype=np.int64)
        else:
            self.stream = np.concatenate(parts, axis=0).astype(np.int64)

        L = int(self.stream.shape[0])

        self.starts, need = _window_starts(L, self.block_size, self.stride, self.next_token)

        # A block needs one token, or two with next_token: an input and its label.
        if (not self.drop_last) and L > int(self.next_token):
            # ensure we cover the tail with one last block start
            tail_start = max(0, L - need)
            if not self.starts or tail_start > self.starts[-1]:
                self.starts.append(tail_start)

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, idx):
        s = int(self.starts[int(idx)])
        if self.next_token:
            chunk = self.stream[s : s + self.block_size + 1]
            x = chunk[:-1]
            y = chunk[1:]
            sample = {"input_ids": x, "labels": y}
        else:
            x = self.stream[s : s + self.block_size]
            sample = {"input_ids": x}

        return _to_tensor_tree(sample) if self.to_tensor else sample


class ImageDataset(Dataset):
    """
    Images from a folder with one subfolder per class.

    Classes are numbered in the alphabetical order of the subfolders. Each sample is (x, y)
    with an image x of shape (3, H, W) in [0, 1] and an integer label, or a one-hot vector
    of shape (number of classes,).

    Images are converted to RGB, resized with the Lanczos filter and divided by 255.
    Requires Pillow.

    Parameters
    ----------
    path : str
        Folder with the class subfolders. Files other than .jpg, .jpeg and .png are skipped.
    size : tuple of int, default (64, 64)
        Height and width (H, W) of the returned images.
    to_tensor : bool, default False
        Return Tensors on the active device instead of NumPy arrays.
    one_hot : bool, default False
        Return one-hot labels.
    transform : callable, optional
        Function applied to the float32 image (3, H, W) on the host, e.g. an image transform
        from lunarlearn.data.augmentation.
    target_transform : callable, optional
        Function applied to the label, an integer or a one-hot vector.
    return_path : bool, default False
        Add the path of the file as a third field of the sample.
    label_dtype : dtype, default np.int64
        Dtype of integer labels.
    x_dtype : dtype, optional
        Dtype of images and one-hot labels, by default the backend dtype.

    Raises
    ------
    ValueError
        If no subfolder contains an image. A single empty subfolder is allowed.
    FileNotFoundError
        If path does not exist.
    """
    def __init__(
        self,
        path,
        size=(64, 64),
        to_tensor=False,
        one_hot=False,          # better default
        transform=None,
        target_transform=None,
        return_path=False,
        label_dtype=np.int64,   # int labels by default
        x_dtype=None,           # defaults to DTYPE
    ):
        super().__init__(to_tensor=to_tensor)
        self.folder_path = path
        self.size = size
        self.to_tensor = to_tensor
        self.one_hot = one_hot
        self.transform = transform
        self.target_transform = target_transform
        self.return_path = return_path
        self.label_dtype = label_dtype
        self.x_dtype = np.dtype(backend.DTYPE) if x_dtype is None else x_dtype

        self.class_names = sorted(
            d for d in os.listdir(self.folder_path)
            if os.path.isdir(os.path.join(self.folder_path, d))
        )
        self.class_to_idx = {c: i for i, c in enumerate(self.class_names)}

        self.samples = []
        for cls_name in self.class_names:
            cls_folder = os.path.join(self.folder_path, cls_name)
            files = sorted(
                f for f in os.listdir(cls_folder)
                if f.lower().endswith((".jpg", ".jpeg", ".png"))
            )
            for f in files:
                self.samples.append((os.path.join(cls_folder, f), self.class_to_idx[cls_name]))

        if not self.samples:
            raise ValueError(
                f"No .jpg, .jpeg or .png files in the class subfolders of {str(path)!r}. "
                "Expected the layout path/class_name/image.png."
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]

        try:
            from PIL import Image
        except ImportError as exc:
            raise ImportError(
                "ImageDataset.__getitem__() requires Pillow. Install it with: pip install pillow or pip install \"lunarlearn[data]\""
            ) from exc

        img = Image.open(img_path).convert("RGB")
        height, width = self.size
        img = img.resize((width, height), Image.Resampling.LANCZOS)  # Pillow takes (W, H)

        x = np.asarray(img, dtype=np.float32) / 255.0
        x = np.transpose(x, (2, 0, 1))  # (C,H,W)

        # optional transform on numpy/CPU
        if self.transform is not None:
            x = self.transform(x)

        # labels
        if self.one_hot:
            y = _one_hot(label, len(self.class_names), np.float32)
            if self.target_transform is not None:
                y = self.target_transform(y)
            y = np.asarray(y, dtype=self.x_dtype)  # one-hot is float
        else:
            y = label
            if self.target_transform is not None:
                y = self.target_transform(y)
            y = np.asarray(y, dtype=self.label_dtype)

        # Samples stay on the host, also if a transform moved the image to the GPU.
        x = np.asarray(backend.to_device(x, "cpu"), dtype=self.x_dtype)

        if self.to_tensor:
            x = Tensor(x, dtype=getattr(x, "dtype", None), requires_grad=False)
            y = Tensor(y, dtype=getattr(y, "dtype", None), requires_grad=False)

        if self.return_path:
            return x, y, img_path
        return x, y
    

class CSVImageDataset(Dataset):
    """
    Images listed in a CSV file with the columns "path" and "label".

    Each sample is (x, y) with an image x of shape (3, H, W) in [0, 1] and an integer label,
    or a one-hot vector of shape (num_classes,).

    Images are converted to RGB, resized with the Lanczos filter and divided by 255.
    Requires Pillow.

    Parameters
    ----------
    csv_file : str
        File with a header and one image per row. Labels are integers.
    img_root : str, default ""
        Folder of the relative paths in the file. Absolute paths are used as they are.
    size : tuple of int, default (64, 64)
        Height and width (H, W) of the returned images.
    to_tensor : bool, default False
        Return Tensors on the active device instead of NumPy arrays.
    one_hot : bool, default False
        Return one-hot labels.
    delimiter : str, default ","
        Separator of the columns.
    num_classes : int, optional
        Length of one-hot labels, by default the largest label + 1.
    transform : callable, optional
        Function applied to the float32 image (3, H, W) on the host, e.g. an image transform
        from lunarlearn.data.augmentation.
    target_transform : callable, optional
        Function applied to the label, an integer or a one-hot vector.
    return_path : bool, default False
        Add the path of the file as a third field of the sample.
    label_dtype : dtype, default np.int64
        Dtype of integer labels.
    x_dtype : dtype, optional
        Dtype of images and one-hot labels, by default the backend dtype.

    Raises
    ------
    ValueError
        If a column is missing, or a one-hot label is outside [0, num_classes).
    FileNotFoundError
        If the CSV file does not exist, or an image is missing when its sample is read.
    """
    def __init__(
        self,
        csv_file,
        img_root="",
        size=(64, 64),
        to_tensor=False,
        one_hot=False,
        delimiter=",",
        num_classes=None,
        transform=None,
        target_transform=None,
        return_path=False,
        label_dtype=np.int64,
        x_dtype=None,
    ):
        super().__init__(to_tensor=to_tensor)
        self.csv_file = csv_file
        self.img_root = img_root
        self.size = size
        self.to_tensor = to_tensor
        self.one_hot = one_hot
        self.transform = transform
        self.target_transform = target_transform
        self.return_path = return_path
        self.label_dtype = label_dtype
        self.x_dtype = np.dtype(backend.DTYPE) if x_dtype is None else x_dtype

        self.samples = []
        with open(csv_file, "r", newline="") as f:
            reader = csv.DictReader(f, delimiter=delimiter)
            _check_columns(csv_file, reader.fieldnames, ["path", "label"])
            for row in reader:
                p = row["path"]
                path = p if os.path.isabs(p) else os.path.join(img_root, p)
                label = int(row["label"])
                self.samples.append((path, label))

        if num_classes is not None:
            self.num_classes = int(num_classes)
        else:
            labels = [lbl for _, lbl in self.samples]
            self.num_classes = (max(labels) + 1) if labels else 0

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]

        try:
            from PIL import Image
        except ImportError as exc:
            raise ImportError(
                "CSVImageDataset.__getitem__() requires Pillow. Install it with: pip install pillow or pip install \"lunarlearn[data]\""
            ) from exc

        img = Image.open(img_path).convert("RGB")
        height, width = self.size
        img = img.resize((width, height), Image.Resampling.LANCZOS)  # Pillow takes (W, H)

        x = np.asarray(img, dtype=np.float32) / 255.0
        x = np.transpose(x, (2, 0, 1))

        if self.transform is not None:
            x = self.transform(x)

        if self.one_hot:
            y = _one_hot(label, self.num_classes, np.float32)
            if self.target_transform is not None:
                y = self.target_transform(y)
            y = np.asarray(y, dtype=self.x_dtype)
        else:
            y = label
            if self.target_transform is not None:
                y = self.target_transform(y)
            y = np.asarray(y, dtype=self.label_dtype)

        # Samples stay on the host, also if a transform moved the image to the GPU.
        x = np.asarray(backend.to_device(x, "cpu"), dtype=self.x_dtype)

        if self.to_tensor:
            x = Tensor(x, dtype=getattr(x, "dtype", None), requires_grad=False)
            y = Tensor(y, dtype=getattr(y, "dtype", None), requires_grad=False)

        if self.return_path:
            return x, y, img_path
        return x, y


class TextFolderDataset(Dataset):
    """
    Folder structure:
      root/
        class_a/*.txt
        class_b/*.txt

    Returns either:
      - {"text": str, "label": ...} if tokenizer is None
      - token dict if tokenizer provided (like SequenceDataset)

    Classes and the files of a class are in alphabetical order. An empty class folder is
    allowed, but ValueError is raised if no class folder contains a matching file.
    """
    def __init__(
        self,
        root,
        tokenizer=None,
        max_len=None,
        pad_id=0,
        truncate=True,
        one_hot=True,
        encoding="utf-8",
        extensions=(".txt",),
        to_tensor=False,
        dtype=None,
    ):
        super().__init__(to_tensor=to_tensor)
        if dtype is None:
            dtype = np.dtype(backend.DTYPE)

        self.root = root
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.pad_id = int(pad_id)
        self.truncate = truncate
        self.one_hot = one_hot
        self.encoding = encoding
        self.extensions = tuple(e.lower() for e in extensions)
        self.dtype = dtype

        self.class_names = sorted([
            d for d in os.listdir(root)
            if os.path.isdir(os.path.join(root, d))
        ])
        self.class_to_idx = {c: i for i, c in enumerate(self.class_names)}
        self.num_classes = len(self.class_names)

        self.samples = []
        for cls in self.class_names:
            folder = os.path.join(root, cls)
            for fn in sorted(os.listdir(folder)):
                if fn.lower().endswith(self.extensions):
                    self.samples.append((os.path.join(folder, fn), self.class_to_idx[cls]))

        if not self.samples:
            raise ValueError(
                f"No files with extensions {self.extensions} in the class subfolders of {str(root)!r}. "
                "Expected the layout root/class_name/text.txt."
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        text = _read_text_file(path, encoding=self.encoding)

        if self.tokenizer is None:
            sample = {"text": text}
        else:
            ids = _tokenize_text(text, self.tokenizer)
            if self.max_len is None:
                sample = {"input_ids": ids, "length": np.asarray(ids.shape[0], dtype=np.int64)}
            else:
                padded, mask, L = _pad_1d(ids, int(self.max_len), pad_id=self.pad_id, truncate=self.truncate)
                sample = {"input_ids": padded, "attention_mask": mask, "length": L}

        if self.one_hot:
            y = _one_hot(label, self.num_classes, self.dtype)
        else:
            y = np.asarray(int(label), dtype=np.int64)
        sample["label"] = y

        return _to_tensor_tree(sample) if self.to_tensor else sample
    

class CSVTextDataset(Dataset):
    """
    CSV-based text dataset.
    Supports either:
      - inline text column: text_col="text"
      - file path column:   text_col="path" + text_root

    With text_root, every value of text_col is the path of a text file relative to that
    folder ("." is the current one). Without it, every value is the text itself, also when a
    file with the same name exists.

    Required label_col (default "label") for supervised.
    If label_col is None -> returns unsupervised samples.

    Returns dict samples:
      - raw text: {"text": str, ...}
      - tokenized: {"input_ids", "attention_mask", "length", ...}

    Raises:
      - ValueError: if the file has no column text_col or label_col, a one-hot label is
        outside [0, num_classes), or a text is longer than max_len with truncate=False.
      - FileNotFoundError: if a text file is missing when its sample is read.
    """
    def __init__(
        self,
        csv_file,
        text_col="text",
        label_col="label",
        delimiter=",",
        text_root="",
        tokenizer=None,
        max_len=None,
        pad_id=0,
        truncate=True,
        one_hot=False,
        num_classes=None,
        encoding="utf-8",
        to_tensor=False,
        dtype=None,
    ):
        super().__init__(to_tensor=to_tensor)
        if dtype is None:
            dtype = np.dtype(backend.DTYPE)

        self.csv_file = csv_file
        self.text_col = text_col
        self.label_col = label_col
        self.delimiter = delimiter
        self.text_root = text_root
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.pad_id = int(pad_id)
        self.truncate = truncate
        self.one_hot = one_hot
        self.num_classes = num_classes
        self.encoding = encoding
        self.dtype = dtype

        self.rows = []
        with open(csv_file, "r", encoding=encoding, newline="") as f:
            reader = csv.DictReader(f, delimiter=delimiter)
            columns = [text_col] if label_col is None else [text_col, label_col]
            _check_columns(csv_file, reader.fieldnames, columns)
            for row in reader:
                self.rows.append(row)

        if self.label_col is not None and self.one_hot and self.num_classes is None:
            labels = [int(r[self.label_col]) for r in self.rows]
            self.num_classes = int(max(labels)) + 1

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        text = row[self.text_col]

        # Only text_root says that the column holds paths. A text can equal a file name.
        if self.text_root:
            text = _read_text_file(os.path.join(self.text_root, text), encoding=self.encoding)

        if self.tokenizer is None:
            sample = {"text": text}
        else:
            ids = _tokenize_text(text, self.tokenizer)
            if self.max_len is None:
                sample = {"input_ids": ids, "length": np.asarray(ids.shape[0], dtype=np.int64)}
            else:
                padded, mask, L = _pad_1d(ids, int(self.max_len), pad_id=self.pad_id, truncate=self.truncate)
                sample = {"input_ids": padded, "attention_mask": mask, "length": L}

        if self.label_col is not None:
            lab = int(row[self.label_col])
            if self.one_hot:
                y = _one_hot(lab, self.num_classes, self.dtype)
            else:
                y = np.asarray(lab, dtype=np.int64)
            sample["label"] = y

        return _to_tensor_tree(sample) if self.to_tensor else sample


class JSONLTextDataset(Dataset):
    """
    JSONL dataset (one JSON object per line).

    Supports arbitrary schemas:
      - classification: {"text":..., "label":...}
      - QA: {"context":..., "question":..., "answer":...}
      - captioning: {"text":..., "image_path":...} (you can extend)

    If tokenizer is set and text_key is provided, tokenizes that field.
    If text_key is None, returns the full dict (and optionally tensorifies numeric arrays).

    With one_hot=True, the label becomes a one-hot vector of shape (num_classes,) in dtype,
    with and without a tokenizer. A row without label_key has no label in its sample.

    Raises ValueError if the tokenizer is set and a row has no text_key, for a one-hot label
    outside [0, num_classes), and for a text longer than max_len with truncate=False.
    """
    def __init__(
        self,
        jsonl_file,
        text_key="text",
        label_key="label",
        tokenizer=None,
        max_len=None,
        pad_id=0,
        truncate=True,
        one_hot=False,
        num_classes=None,
        encoding="utf-8",
        to_tensor=False,
        dtype=None,
    ):
        super().__init__(to_tensor=to_tensor)
        if dtype is None:
            dtype = np.dtype(backend.DTYPE)

        self.jsonl_file = jsonl_file
        self.text_key = text_key
        self.label_key = label_key
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.pad_id = int(pad_id)
        self.truncate = truncate
        self.one_hot = one_hot
        self.num_classes = num_classes
        self.encoding = encoding
        self.dtype = dtype

        self.items = []
        with open(jsonl_file, "r", encoding=encoding) as f:
            for number, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                if tokenizer is not None and text_key is not None and text_key not in item:
                    raise ValueError(
                        f"Line {number} of {str(jsonl_file)!r} has no text_key {text_key!r} to tokenize, "
                        f"only the keys {list(item)}. Use text_key=None to get the full rows."
                    )
                self.items.append(item)

        if self.label_key is not None and self.one_hot and self.num_classes is None:
            labels = [int(it[self.label_key]) for it in self.items if self.label_key in it]
            if labels:
                self.num_classes = int(max(labels)) + 1

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        it = dict(self.items[idx])  # copy

        # If tokenizing a specific key
        if self.tokenizer is not None and self.text_key is not None:
            text = it[self.text_key]
            ids = _tokenize_text(text, self.tokenizer)
            if self.max_len is None:
                out = {"input_ids": ids, "length": np.asarray(ids.shape[0], dtype=np.int64)}
            else:
                padded, mask, L = _pad_1d(ids, int(self.max_len), pad_id=self.pad_id, truncate=self.truncate)
                out = {"input_ids": padded, "attention_mask": mask, "length": L}

            # optionally carry raw text too
            out["text"] = text

            # label handling
            if self.label_key is not None and self.label_key in it:
                lab = int(it[self.label_key])
                if self.one_hot:
                    y = _one_hot(lab, self.num_classes, self.dtype)
                else:
                    y = np.asarray(lab, dtype=np.int64)
                out["label"] = y

            # keep extra fields (context/question/answer, ids, etc.)
            for k, v in it.items():
                if k not in (self.text_key, self.label_key):
                    out[k] = v
            return _to_tensor_tree(out) if self.to_tensor else out

        # otherwise: return full dict
        if self.one_hot and self.label_key is not None and self.label_key in it:
            it[self.label_key] = _one_hot(it[self.label_key], self.num_classes, self.dtype)
        return _to_tensor_tree(it) if self.to_tensor else it


class TextFileDataset(Dataset):
    """
    Single text file dataset.

    Modes:
      - line_mode=True: each line is a sample
      - line_mode=False: the whole file is one stream and you emit windows

    Tokenization:
      - If tokenizer is None: returns {"text": ...}
      - If tokenizer provided: returns token samples.

    LM options:
      - block_size: positive chunk size (required for token stream mode)
      - stride: positive step between windows (default=block_size)
      - next_token: if True, returns {"input_ids": x, "labels": y} where y is shifted
      - drop_last: if True, drop the tokens after the last full window. If False, the next
        window holds the remaining tokens, so it is shorter than block_size. Batches of such
        windows need padding or batch_size=1. PackedSequenceDataset moves its last block back
        instead, so that it has the full size.

    Raises ValueError if block_size or stride is not positive, the tokenizer or block_size is
    missing for line_mode=False, or a line is longer than max_len with truncate=False.
    """
    def __init__(
        self,
        path,
        tokenizer=None,
        encoding="utf-8",
        line_mode=True,
        strip_lines=True,
        block_size=None,
        stride=None,          # if None: stride=block_size
        drop_last=True,
        next_token=False,
        pad_id=0,             # only used in line_mode with max_len
        max_len=None,         # optional per-line padding/truncation
        truncate=True,
        to_tensor=False,
    ):
        super().__init__(to_tensor=to_tensor)
        self.path = path
        self.tokenizer = tokenizer
        self.encoding = encoding
        self.line_mode = line_mode
        self.strip_lines = strip_lines

        self.block_size = block_size
        self.stride = stride
        self.drop_last = drop_last
        self.next_token = next_token

        self.pad_id = int(pad_id)
        self.max_len = max_len
        self.truncate = truncate

        if not os.path.exists(path):
            raise FileNotFoundError(path)

        if not line_mode:
            if tokenizer is None:
                raise ValueError("tokenizer is required for line_mode=False (stream/window mode)")
            if block_size is None:
                raise ValueError("block_size is required for line_mode=False")

        if self.line_mode:
            with open(path, "r", encoding=encoding) as f:
                lines = f.readlines()
            if strip_lines:
                lines = [ln.strip() for ln in lines]
                lines = [ln for ln in lines if ln != ""]
            self.lines = lines
        else:
            text = _read_text_file(path, encoding=encoding)
            self.tokens = _tokenize_text(text, tokenizer)  # (L,)
            self.tokens = self.tokens.astype(np.int64)
            self.block_size = int(block_size)
            self.stride = int(stride) if stride is not None else int(block_size)

            # compute windows
            L = int(self.tokens.shape[0])
            self.starts, need = _window_starts(L, self.block_size, self.stride, self.next_token)
            if not self.drop_last:
                end = self.starts[-1] + need if self.starts else 0
                tail_start = len(self.starts) * self.stride
                # The shorter window needs one token, or two with next_token: an input and its label.
                if end < L and tail_start + int(self.next_token) < L:
                    self.starts.append(tail_start)

    def __len__(self):
        if self.line_mode:
            return len(self.lines)
        return len(self.starts)

    def __getitem__(self, idx):
        if self.line_mode:
            text = self.lines[int(idx)]
            if self.tokenizer is None:
                sample = {"text": text}
                return _to_tensor_tree(sample) if self.to_tensor else sample

            ids = _tokenize_text(text, self.tokenizer).astype(np.int64)

            # optional per-line pad/truncate
            if self.max_len is not None:
                padded, mask, L = _pad_1d(ids, int(self.max_len), pad_id=self.pad_id, truncate=self.truncate)
                sample = {"input_ids": padded, "attention_mask": mask, "length": L}
            else:
                sample = {"input_ids": ids, "length": np.asarray(ids.shape[0], dtype=np.int64)}

            return _to_tensor_tree(sample) if self.to_tensor else sample

        # stream/window mode
        s = int(self.starts[int(idx)])
        if self.next_token:
            chunk = self.tokens[s : s + self.block_size + 1]
            x = chunk[:-1]
            y = chunk[1:]
            sample = {"input_ids": x, "labels": y}
        else:
            chunk = self.tokens[s : s + self.block_size]
            sample = {"input_ids": chunk}

        return _to_tensor_tree(sample) if self.to_tensor else sample


class TextLabelDataset(Dataset):
    """
    Map-style dataset for text classification.
    Returns dict samples: {"text": <str>, "label": <int>}

    With to_tensor=True the label is an int64 Tensor of shape (). Raises ValueError if texts
    and labels have different lengths.
    """
    def __init__(self, texts, labels, to_tensor=False):
        super().__init__(to_tensor=to_tensor)
        self.texts = list(texts)
        self.labels = np.asarray(labels, dtype=np.int64)
        _check_equal_lengths({"texts": len(self.texts), "labels": len(self.labels)})

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text, label = self.texts[idx], self.labels[idx]
        if self.to_tensor:
            return _to_tensor_tree({"text": text, "label": label})
        return {"text": text, "label": int(label)}


class AugmentedDataset(Dataset):
    """
    Wraps a dataset and applies transform(sample) -> sample.
    Works for samples that are tuples, dicts, etc.

    To transform only the input of (x, y) samples, wrap the transform in
    lunarlearn.data.augmentation.ApplyToXY, for a field of a dict in ApplyToKey.
    to_tensor=None follows the wrapped dataset. With to_tensor=True the arrays that transform
    returns become Tensors.
    """
    def __init__(self, dataset, transform=None, to_tensor=None):
        # If to_tensor is None: follow base dataset behavior.
        super().__init__(to_tensor if to_tensor is not None else getattr(dataset, "to_tensor", False))
        self.dataset = dataset
        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        sample = self.dataset[idx]  # can be anything
        if self.transform is not None:
            sample = self.transform(sample)

        # The transform can return arrays also for tensor samples. Tensors stay as they are.
        if self.to_tensor:
            sample = _to_tensor_tree(sample)
        return sample
    

class AugmentedIterableDataset(IterableDataset):
    """
    Iterable version of AugmentedDataset: applies transform(sample)->sample.
    """
    def __init__(self, dataset, transform=None, to_tensor=None):
        super().__init__(to_tensor if to_tensor is not None else getattr(dataset, "to_tensor", False))
        self.dataset = dataset
        self.transform = transform

    def __len__(self):
        # only valid if underlying has a real __len__
        return len(self.dataset)

    def __iter__(self):
        for sample in self.dataset:
            if self.transform is not None:
                sample = self.transform(sample)
            if self.to_tensor:
                sample = _to_tensor_tree(sample)
            yield sample


class LazyDataset(Dataset):
    """
    Lazily loads data only when indexed (no preloading).

    Args:
        loader_fn (callable): Function that loads a single item given an index in [0, length).
            It can return any sample: a tuple, a dict, one array, etc.
        length (int): Total number of samples.
        to_tensor (bool): Convert the arrays of a sample to Tensors.

    Raises:
        IndexError: For an index outside [-length, length). A negative one counts from the end.
    """
    def __init__(self, loader_fn, length, to_tensor=False):
        super().__init__(to_tensor=to_tensor)
        self.loader_fn = loader_fn
        self.length = length
        self.to_tensor = to_tensor

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        sample = self.loader_fn(_sample_index(idx, len(self)))
        return _to_tensor_tree(sample) if self.to_tensor else sample


class ConcatDataset(Dataset):
    """
    Concatenate multiple datasets into one. Samples can have any structure.

    Args:
        datasets (list): Nonempty list of Dataset objects.
        to_tensor (bool): Convert the arrays of a sample to Tensors.

    Raises:
        ValueError: If datasets is empty.
        IndexError: For an index outside [-len, len). A negative one counts from the end.
    """
    def __init__(self, datasets, to_tensor=False):
        super().__init__(to_tensor=to_tensor)
        if len(datasets) == 0:
            raise ValueError("ConcatDataset needs at least one dataset, got an empty list of datasets")
        self.datasets = datasets
        self.cumulative_sizes = np.cumsum([len(d) for d in datasets])

    def __len__(self):
        return int(self.cumulative_sizes[-1])

    def __getitem__(self, idx):
        idx = _sample_index(idx, len(self))
        dataset_idx = np.searchsorted(self.cumulative_sizes, idx, side="right")
        if dataset_idx == 0:
            sample_idx = idx
        else:
            sample_idx = idx - int(self.cumulative_sizes[dataset_idx - 1])
        sample = self.datasets[dataset_idx][sample_idx]
        return _to_tensor_tree(sample) if self.to_tensor else sample


class PairedDataset(Dataset):
    """
    Dataset for paired inputs (e.g., (src, tgt), (image, mask)).

    Args:
        X (array-like or list): Source samples.
        Y (array-like or list): Target samples (must be same length as X).
        to_tensor (bool): Whether to convert outputs to Tensors.

    Raises:
        ValueError: If X and Y have different lengths.
    """
    def __init__(self, X, Y, to_tensor=False):
        super().__init__(to_tensor=to_tensor)
        _check_equal_lengths({"X": len(X), "Y": len(Y)})
        self.X = X
        self.Y = Y

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x, y = self.X[idx], self.Y[idx]

        if self.to_tensor:
            x = Tensor(x, dtype=getattr(x, "dtype", None), requires_grad=False)
            y = Tensor(y, dtype=getattr(y, "dtype", None), requires_grad=False)

        return x, y

    def _get_batch(self, indices):
        # A subclass that changes __getitem__ must get a call for every sample.
        if type(self).__getitem__ is not PairedDataset.__getitem__:
            return None
        batch = _take_rows((self.X, self.Y), indices)
        if batch is None:
            return None
        return _to_tensor_tree(tuple(batch)) if self.to_tensor else tuple(batch)
    

class MixedDataset(Dataset):
    """
    Dataset that randomly samples from multiple datasets.

    Useful for multitask training or mixing domains. The index does not select the sample:
    every read draws a dataset d with probability sampling_probs[d] and then one of its
    samples uniformly. The global NumPy generator draws, so backend.set_seed gives the same
    sequence on CPU and GPU. The length is the total number of samples. Samples can have any
    structure.

    Args:
        datasets (list): Nonempty list of datasets to mix.
        sampling_probs (list, optional): Nonnegative weights of the datasets, divided by their
                                         sum. If None, uniform sampling is used.
        to_tensor (bool): Convert the arrays of a sample to Tensors.

    Raises:
        ValueError: If datasets is empty, the number of weights differs from the number of
            datasets, a weight is negative or not finite, all are zero, or a dataset without
            samples has a positive weight.
        IndexError: For an index outside [-len, len).
    """
    def __init__(self, datasets, sampling_probs=None, to_tensor=False):
        super().__init__(to_tensor=to_tensor)
        if len(datasets) == 0:
            raise ValueError("MixedDataset needs at least one dataset, got an empty list of datasets")
        self.datasets = datasets
        self.n = sum(len(ds) for ds in datasets)

        if sampling_probs is None:
            sampling_probs = [1] * len(datasets)
        _check_equal_lengths({"sampling_probs": len(sampling_probs), "datasets": len(datasets)})
        weights = np.array(sampling_probs, dtype=np.float64)
        total = weights.sum()
        # The comparisons are False for NaN, so this also rejects it.
        if not ((weights >= 0).all() and 0 < total < np.inf):
            raise ValueError(
                f"sampling_probs must be nonnegative and finite with a positive sum, got {sampling_probs}"
            )
        for i, (dataset, weight) in enumerate(zip(datasets, weights, strict=True)):
            if weight > 0 and len(dataset) == 0:
                raise ValueError(
                    f"MixedDataset cannot sample from dataset {i}, because it is empty. "
                    "Remove it or give it a weight of 0 in sampling_probs."
                )
        self.sampling_probs = (weights / total).tolist()

    def __len__(self):
        return self.n  # approximate size

    def __getitem__(self, idx):
        _sample_index(idx, len(self))  # only ends the iteration over the dataset

        # Randomly pick a dataset according to probabilities
        dataset = self.datasets[np.random.choice(len(self.datasets), p=self.sampling_probs)]

        # Pick random sample from that dataset
        sample = dataset[int(np.random.randint(len(dataset)))]
        return _to_tensor_tree(sample) if self.to_tensor else sample


class SubsetDataset(Dataset):
    """
    Wraps a dataset and exposes only selected indices.
    Works with any sample type (tuple/dict/etc.).
    """
    def __init__(self, dataset, indices, to_tensor=None):
        # If to_tensor is None: follow base dataset behavior.
        super().__init__(to_tensor if to_tensor is not None else getattr(dataset, "to_tensor", False))
        self.dataset = dataset
        self.indices = list(indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        sample = self.dataset[self.indices[idx]]
        # If underlying dataset already returned tensors, leave them.
        if self.to_tensor and not getattr(self.dataset, "to_tensor", False):
            sample = _to_tensor_tree(sample)
        return sample

    def _get_batch(self, indices):
        if type(self).__getitem__ is not SubsetDataset.__getitem__ or not isinstance(self.dataset, Dataset):
            return None
        indices = [self.indices[i] for i in indices]
        # A list of booleans would select rows by a mask, and other types cannot be an index.
        if not all(type(i) is int or isinstance(i, np.integer) for i in indices):
            return None
        batch = self.dataset._get_batch(indices)
        return _to_tensor_tree(batch) if self.to_tensor and batch is not None else batch
    

class CacheDataset(Dataset):
    """
    Wraps a map-style dataset and caches __getitem__ results.

    Useful for:
      - ImageDataset decoding/resizing
      - tokenization-heavy text datasets
      - expensive synthetic rendering (if deterministic per index)

    Params:
      max_size: None -> unbounded cache, else LRU with max entries
      copy: if True, every read returns an independent copy, including all arrays and Tensors.
        With copy=False (default) every read returns the cached object itself, which is
        faster, but changing its arrays in place also changes all later reads, and the data
        of the wrapped dataset if it returns views.
    """
    def __init__(self, dataset, max_size=10000, copy=False, to_tensor=None):
        super().__init__(to_tensor if to_tensor is not None else getattr(dataset, "to_tensor", False))
        self.dataset = dataset
        self.max_size = max_size
        self.copy = copy
        self.cache = OrderedDict()

        if isinstance(dataset, IterableDataset):
            raise TypeError("CacheDataset requires a map-style Dataset (iterable datasets can't be indexed).")

    def __len__(self):
        return len(self.dataset)

    def _maybe_copy(self, x):
        return deepcopy(x) if self.copy else x

    def __getitem__(self, idx):
        idx = int(idx)
        if idx in self.cache:
            v = self.cache.pop(idx)
            self.cache[idx] = v  # mark as most recently used
            return self._maybe_copy(v)

        v = self.dataset[idx]
        # If the base dataset returns arrays but this wrapper wants tensors:
        if self.to_tensor and not getattr(self.dataset, "to_tensor", False):
            v = _to_tensor_tree(v)

        # store
        self.cache[idx] = v
        if self.max_size is not None and len(self.cache) > int(self.max_size):
            self.cache.popitem(last=False)  # evict LRU
        return self._maybe_copy(v)