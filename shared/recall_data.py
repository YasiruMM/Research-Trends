"""Load MNIST images and construct matched handwritten and shuffled memory banks.

Dataset downloads: https://github.com/cvdfoundation/mnist#download
Published checksums: https://github.com/pytorch/vision/blob/main/torchvision/datasets/mnist.py
"""

from gzip import open as open_gzip
from hashlib import md5
from pathlib import Path
from struct import unpack
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np


_RESOURCES = {
    "train": ("train-images-idx3-ubyte.gz", "f68b3c2dcbeaaa9fbdd348bbdeb94873", 60_000),
    "test": ("t10k-images-idx3-ubyte.gz", "9fb629c4189551a2d022fa330f9573f3", 10_000),
}
_MIRRORS = (
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
)


def _checksum(content):
    # The published checksum identifies the dataset version, not a security credential.
    return md5(content, usedforsecurity=False).hexdigest()


def _cached_archive(cache_dir, filename, checksum):
    path = Path(cache_dir) / filename
    if path.is_file() and _checksum(path.read_bytes()) == checksum:
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    failures = []
    for mirror in _MIRRORS:
        try:
            with urlopen(mirror + filename, timeout=20) as response:
                content = response.read(12_000_001)
        except OSError as exc:
            failures.append(f"{mirror}: {exc}")
            continue
        if len(content) > 12_000_000 or _checksum(content) != checksum:
            failures.append(f"{mirror}: download did not match the published checksum")
            continue

        temporary = None
        try:
            with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as target:
                temporary = Path(target.name)
                target.write(content)
            temporary.replace(path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return path

    details = "\n".join(failures)
    raise RuntimeError(
        f"Could not fetch {filename}. The expected cache location is {path}.\n{details}"
    )


def load_mnist_images(split, cache_dir):
    """Return a uint8 array of flattened 28 by 28 images in the official split."""
    if split not in _RESOURCES:
        raise ValueError("MNIST split must be 'train' or 'test'.")
    filename, checksum, count = _RESOURCES[split]
    path = _cached_archive(cache_dir, filename, checksum)
    expected_pixels = count * 28 * 28
    with open_gzip(path, "rb") as file:
        header = file.read(16)
        if len(header) != 16 or unpack(">4I", header) != (2051, count, 28, 28):
            raise ValueError(f"Unexpected MNIST image header in {path}.")
        data = file.read(expected_pixels + 1)
        if len(data) != expected_pixels:
            raise ValueError(f"Unexpected MNIST image data length in {path}.")
    return np.frombuffer(data, dtype=np.uint8).reshape(count, 784)


def make_paired_bank(images, size, rng, threshold=128):
    """Build distinct int8 ±1 memories and a pixel-shuffled partner for each row.

    Independently permute each image's pixels so its foreground count is preserved.
    Skip constant or duplicate patterns so every memory has one clear identity.
    """
    if images.ndim != 2 or images.shape[1] != 784:
        raise ValueError("Expected flattened MNIST images with 784 pixels per row.")
    if not 1 <= size <= len(images):
        raise ValueError("Bank size must be positive and at most the number of images.")
    if not 1 <= threshold <= 255:
        raise ValueError("The threshold must be between 1 and 255.")

    original = np.empty((size, 784), dtype=np.int8)
    shuffled = np.empty_like(original)
    seen_original, seen_shuffled = set(), set()
    accepted = 0
    for index in rng.permutation(len(images)):
        foreground = images[index] >= threshold
        if not foreground.any() or foreground.all():
            continue
        key = np.packbits(foreground).tobytes()
        if key in seen_original:
            continue
        partner = rng.permutation(foreground)
        partner_key = np.packbits(partner).tobytes()
        if partner_key in seen_shuffled:
            continue

        original[accepted] = np.where(foreground, 1, -1)
        shuffled[accepted] = np.where(partner, 1, -1)
        seen_original.add(key)
        seen_shuffled.add(partner_key)
        accepted += 1
        if accepted == size:
            return original, shuffled

    raise ValueError(f"Only {accepted} distinct pairs were available for a bank of {size}.")
