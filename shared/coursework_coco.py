"""Load the fixed COCO subset used by the coursework's image-caption experiments."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
from subprocess import run, TimeoutExpired
from tempfile import NamedTemporaryFile
from urllib.error import URLError
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image, ImageOps


COHORT = Path(__file__).resolve().parent / 'data' / 'vision_language'
TRAIN, TEST = 240, 80
CAPTIONS_PER_IMAGE = 5
IMAGE_NAME = re.compile(r'COCO_val2014_\d{12}\.jpg')
TOKEN = re.compile(r"[a-z]+(?:'[a-z]+)?")
IMAGE_MIRRORS = (
    'https://s3.amazonaws.com/images.cocodataset.org/val2014/',
    'https://images.cocodataset.org/val2014/',
)
IMAGE_BYTE_LIMIT = 8_000_000


def load_records(cohort=COHORT):
    records = json.loads((cohort / 'pairs.json').read_text(encoding='utf-8'))
    if (len(records) != TRAIN + TEST
            or len({record['image_id'] for record in records}) != len(records)
            or [record['split'] for record in records] != ['train'] * TRAIN + ['test'] * TEST
            or any(len(record['captions']) != CAPTIONS_PER_IMAGE
                   or not IMAGE_NAME.fullmatch(record['file']) for record in records)):
        raise ValueError('COCO manifest must have 240 training and 80 test images, '
                         'with five captions per unique image.')
    return records


def _download_photo(url):
    request = Request(url, headers={'User-Agent': 'associative-memory-coursework/1.0'})
    try:
        with urlopen(request, timeout=18) as response:
            return response.read(IMAGE_BYTE_LIMIT + 1)
    except URLError as error:
        # The coursework Anaconda environment can lack usable HTTPS DLLs.
        windows = os.environ.get('SystemRoot')
        curl = Path(windows) / 'System32' / 'curl.exe' if windows else None
        if curl is None or not curl.is_file():
            raise
        try:
            completed = run([
                str(curl), '--fail', '--silent', '--show-error', '--location',
                '--proto', '=https', '--proto-redir', '=https', '--max-time', '18',
                '--max-filesize', str(IMAGE_BYTE_LIMIT), url,
            ], capture_output=True, timeout=20, check=False)
        except TimeoutExpired as timeout:
            raise URLError('Windows HTTPS download timed out.') from timeout
        if completed.returncode:
            message = completed.stderr.decode('utf-8', errors='replace').strip()
            raise URLError(f'{error}; Windows HTTPS reported {message}') from error
        return completed.stdout


def _fetch_prepared_image(destination):
    failures = []
    for mirror in IMAGE_MIRRORS:
        try:
            content = _download_photo(mirror + destination.name)
            if len(content) > IMAGE_BYTE_LIMIT:
                raise ValueError('Photo exceeded 8 MB.')
            with Image.open(BytesIO(content)) as original:
                image = ImageOps.exif_transpose(original).convert('RGB')
                image.thumbnail((256, 256))
                with NamedTemporaryFile(dir=destination.parent, suffix='.jpg', delete=False) as stream:
                    temporary = Path(stream.name)
                try:
                    image.save(temporary, format='JPEG', quality=90)
                    temporary.replace(destination)
                finally:
                    temporary.unlink(missing_ok=True)
            return
        except (OSError, ValueError) as error:
            failures.append(str(error))
    raise RuntimeError(f'Could not download {destination.name}. Use an internet-connected '
                       'Python with HTTPS, or set ASSOCIATIVE_MEMORY_COCO_CACHE to the '
                       f'prepared images folder. Details: {"; ".join(failures)}')


def load_coursework_pairs(cohort=COHORT):
    """Return the fixed manifest and prepared image paths in the saved split order."""
    records = load_records(cohort)
    existing = os.environ.get('ASSOCIATIVE_MEMORY_COCO_CACHE')
    images_dir = Path(existing) if existing else cohort / 'images'
    images_dir.mkdir(parents=True, exist_ok=True)
    paths = [images_dir / record['file'] for record in records]
    missing = [path for path in paths if not path.is_file()]
    if missing:
        print(f'Downloading {len(missing)} photos from the fixed COCO manifest.', flush=True)
        # Check connectivity before starting the parallel downloads.
        _fetch_prepared_image(missing[0])
        with ThreadPoolExecutor(max_workers=8) as executor:
            list(executor.map(_fetch_prepared_image, missing[1:]))
    checksum_path = cohort / 'prepared_jpeg_sha256.json'
    if checksum_path.is_file():
        checksums = json.loads(checksum_path.read_text(encoding='utf-8'))
        changed = sum(sha256(path.read_bytes()).hexdigest() != checksums[path.name] for path in paths)
        if changed:
            print(f'Note: {changed} JPEG(s) differ from the archived cache. JPEG encoder versions '
                  'can affect scores. Use the original prepared cache for exact reproduction.',
                  flush=True)
    return records, paths


def _image_features(path):
    with Image.open(path) as source:
        image = source.convert('RGB')
        image.thumbnail((128, 128))
        thumbnail = np.asarray(image.resize((12, 12), Image.Resampling.BILINEAR), dtype=np.float64) / 255
        pixels = np.asarray(image)
        histograms = [np.bincount((channel.reshape(-1) // 32), minlength=8) / channel.size
                      for channel in pixels.transpose(2, 0, 1)]
    grey = thumbnail @ np.asarray([.299, .587, .114])
    return np.concatenate((thumbnail.ravel(), *histograms, np.diff(grey, axis=0).ravel(),
                           np.diff(grey, axis=1).ravel()))


def normalize(array):
    lengths = np.maximum(np.linalg.norm(array, axis=1, keepdims=True), 1e-12)
    return array / lengths, lengths


def input_features(records, paths):
    """Fit the pixel-feature transform and caption vocabulary on training rows."""
    features = np.asarray([_image_features(path) for path in paths])
    mean = features[:TRAIN].mean(axis=0)
    deviations = np.maximum(features[:TRAIN].std(axis=0), .05)
    visual = normalize((features - mean) / deviations)[0]

    token_lists = [[TOKEN.findall(caption.lower()) for caption in record['captions']] for record in records]
    counts = Counter(token for captions in token_lists[:TRAIN] for caption in captions for token in set(caption))
    tokens = sorted((token for token in counts if counts[token] >= 2), key=lambda token: (-counts[token], token))[:1500]
    if not tokens:
        raise ValueError('No training vocabulary available.')
    lookup = {token: index for index, token in enumerate(tokens)}
    idf = np.asarray([np.log((1 + TRAIN * CAPTIONS_PER_IMAGE) / (1 + counts[token])) + 1 for token in tokens])
    captions = np.zeros((len(records), CAPTIONS_PER_IMAGE, len(tokens)), dtype=np.float64)
    for image_index, image_captions in enumerate(token_lists):
        for caption_index, caption in enumerate(image_captions):
            for token, count in Counter(caption).items():
                if token in lookup:
                    captions[image_index, caption_index, lookup[token]] = count
    captions *= idf
    language = normalize(captions.reshape(-1, len(tokens)))[0].reshape(len(records), CAPTIONS_PER_IMAGE, -1)
    return visual, language


def rank_metrics(similarity, truths):
    order = np.argsort(-similarity, axis=1, kind='stable')
    rank = np.argmax(np.take_along_axis(truths, order, axis=1), axis=1) + 1
    values = {f'recall_at_{k}': float(np.mean(rank <= k)) for k in (1, 5, 10)}
    return {**values, 'median_rank': float(np.median(rank)), 'mean_reciprocal_rank': float(np.mean(1 / rank))}
