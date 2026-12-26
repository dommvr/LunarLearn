import os
import ssl
import urllib.error
from pathlib import PureWindowsPath
from contextlib import contextmanager
import csv
import math
import hashlib
import urllib.request
import tarfile
import tempfile
import shutil
import numpy as np
import gzip
import zipfile
import pickle

import lunarlearn.core.backend.backend as backend



def get_data_home(data_home=None) -> str:
    """Create and return the dataset directory (explicit path, MYML_DATA or user cache)."""
    if data_home is None:
        data_home = os.environ.get("MYML_DATA", os.path.join(os.path.expanduser("~"), ".cache", "myml", "datasets"))
    os.makedirs(data_home, exist_ok=True)
    return data_home


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _download(url: str, dst_path: str, *, overwrite=False, timeout=30, expected_md5=None):
    """Reuse a valid cache entry or replace it atomically after verification."""
    directory = os.path.dirname(dst_path) or "."
    os.makedirs(directory, exist_ok=True)
    digests = expected_md5 if isinstance(expected_md5, tuple) else (expected_md5,)
    if not overwrite and os.path.isfile(dst_path) and os.path.getsize(dst_path) > 0:
        if expected_md5 is None or _md5(dst_path) in digests:
            return

    # Keep the temporary file on the same filesystem and close it before replace on Windows.
    with tempfile.TemporaryDirectory(dir=directory) as staging:
        tmp = os.path.join(staging, "download")
        try:
            response = urllib.request.urlopen(url, timeout=timeout)
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, ssl.SSLCertVerificationError):
                raise RuntimeError(f"Cannot verify TLS certificate for {url}. "
                                   f"Check the server certificate and trusted CA store: {exc.reason}") from exc
            raise
        with response, open(tmp, "wb") as stream:
            # A mirror may distribute the same uncompressed file as gzip.
            if url.endswith(".gz") and not str(dst_path).endswith(".gz"):
                with gzip.GzipFile(fileobj=response) as decoded:
                    shutil.copyfileobj(decoded, stream)
            else:
                shutil.copyfileobj(response, stream)
        if not os.path.getsize(tmp):
            raise RuntimeError(f"Empty download from {url}")
        if expected_md5 is not None:
            got = _md5(tmp)
            if got not in digests:
                raise RuntimeError(f"MD5 mismatch for {dst_path}: got {got}, expected {expected_md5}")
        os.replace(tmp, dst_path)


def _download_from_mirrors(mirrors, filename, fpath, *, timeout=30, expected_md5=None):
    """Try the next mirror if the transfer or checksum verification fails."""
    failures = []
    last_err = None
    for base in mirrors:
        url = base.rstrip("/") + "/" + filename if filename else base
        try:
            return _download(url, fpath, timeout=timeout, expected_md5=expected_md5)
        except (OSError, RuntimeError, EOFError) as e:
            failures.append(f"{url}: {e}")
            last_err = e
    raise RuntimeError(f"Failed to download {fpath} from mirrors: " + " | ".join(failures)) from last_err


def _get_rng(random_state):
    """Dataset loaders index NumPy arrays and Python lists even when training on GPU."""
    if random_state is None:
        random_state = backend.SEED
    return np.random.RandomState(int(random_state))


def _maybe_shuffle(X, y, shuffle: bool, random_state=None):
    if not shuffle:
        return X, y
    rng = _get_rng(random_state)
    idx = rng.permutation(X.shape[0])
    return X[idx], y[idx]


def _read_csv_rows(path: str, *, delimiter=","):
    with open(path, "r", newline="", encoding="utf-8", errors="replace") as f:
        reader = csv.reader(f, delimiter=delimiter)
        for row in reader:
            if not row:
                continue
            yield row


def _read_arff_rows(path):
    """Read dense OpenML rows, accepting quoted headers and names containing commas."""
    with open(path, encoding="utf-8", newline="") as stream:
        fields = []
        for line in stream:
            line = line.strip()
            if line.lower().startswith("@attribute "):
                fields.append(line.split()[1].strip("'\""))
            elif line.lower() == "@data":
                break
        else:
            raise ValueError(f"Missing @data in {path}")
        for line in stream:
            if not line.strip() or line.lstrip().startswith("%"):
                continue
            # OpenML exports names in double quotes, other ARFF writers use apostrophes.
            quote = '"' if ',"' in line else "'"
            row = next(csv.reader([line], quotechar=quote, skipinitialspace=True))
            yield dict(zip(fields, row, strict=True))


def _to_float(s: str):
    s = s.strip()
    if s == "" or s == "?" or s.lower() == "nan":
        return math.nan
    return float(s)


def _to_int(s: str):
    s = s.strip()
    if s == "" or s == "?" or s.lower() == "nan":
        return None
    return int(s)


@contextmanager
def _staged_directory(out_dir, member):
    """Publish a complete tree, optionally selecting one archive subdirectory."""
    parent = os.path.dirname(out_dir) or "."
    os.makedirs(parent, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=parent) as staging:
        tree = os.path.join(staging, "tree")
        os.mkdir(tree)
        yield tree
        source = os.path.join(tree, member) if member else tree
        if not os.path.isdir(source) or not os.listdir(source):
            raise ValueError(f"Archive lacks expected data for {out_dir}")
        try:
            os.replace(source, out_dir)
        except OSError:
            # Another process may have published the same directory first.
            if not os.path.isdir(out_dir) or not os.listdir(out_dir):
                raise


def _extract_tgz(tgz_path, out_dir, member=None):
    """Extract plain or compressed TAR without exposing a partial cache."""
    if not os.path.isdir(out_dir) or not os.listdir(out_dir):
        with _staged_directory(out_dir, member) as tree, tarfile.open(tgz_path, "r:*") as tf:
            tf.extractall(tree, filter="data")
    return out_dir


def _extract_zip(zpath, out_dir, member=None):
    """Reject absolute and parent paths on either platform before extracting."""
    if not os.path.isdir(out_dir) or not os.listdir(out_dir):
        with _staged_directory(out_dir, member) as tree, zipfile.ZipFile(zpath) as archive:
            for name in archive.namelist():
                path = PureWindowsPath(name)
                if path.anchor or ".." in path.parts:
                    raise ValueError(f"Unsafe ZIP entry: {name}")
            archive.extractall(tree)
    return out_dir


def _loadtxt_flexible(path):
    for delim in (",", None, " "):
        try:
            return np.loadtxt(path, delimiter=delim).astype(np.float32)
        except Exception:
            continue
    raise RuntimeError(f"Could not parse numeric file: {path}")


def _parse_idx_gz_images(gz_path):
    with gzip.open(gz_path, "rb") as f:
        data = f.read()
    # IDX header: magic(4) = 0x00000803, n(4), rows(4), cols(4)
    magic = int.from_bytes(data[0:4], "big")
    if magic != 0x00000803:
        raise ValueError(f"Bad IDX image magic: {magic}")
    n = int.from_bytes(data[4:8], "big")
    rows = int.from_bytes(data[8:12], "big")
    cols = int.from_bytes(data[12:16], "big")
    arr = np.frombuffer(data, dtype=np.uint8, offset=16)
    arr = arr.reshape(n, rows, cols)
    return arr

def _parse_idx_gz_labels(gz_path):
    with gzip.open(gz_path, "rb") as f:
        data = f.read()
    # magic(4)=0x00000801, n(4)
    magic = int.from_bytes(data[0:4], "big")
    if magic != 0x00000801:
        raise ValueError(f"Bad IDX label magic: {magic}")
    n = int.from_bytes(data[4:8], "big")
    arr = np.frombuffer(data, dtype=np.uint8, offset=8)
    arr = arr.reshape(n,)
    return arr


def _unpickle(path):
    with open(path, "rb") as f:
        return pickle.load(f, encoding="bytes")