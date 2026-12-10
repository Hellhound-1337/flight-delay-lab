"""Offline import of the fixed, reviewed recent public BTS projection."""
import hashlib
import json
from pathlib import Path

REVIEW_HASH = "be6f3c6dacd2741f2a60b0d665ba5d9274a320b05fba4dfc2b955ea942d826b3"
CSV_HASH = "31ddb8692c4c0b9dc8be670059237cd9763fe0750f442ee48387680727e5b896"
FILENAME = "predeclared-four-airport-directions.csv"


def read_pinned(path, digest, maximum):
    if not path.is_file() or path.is_symlink():
        raise ValueError('A reviewed regular local file is required; no fetch or fallback.')
    with path.open('rb') as data:
        body = data.read(maximum+1)
    if len(body)>maximum or hashlib.sha256(body).hexdigest()!=digest:
        raise ValueError('Reviewed BTS file differs from its admitted bytes.')
    return body


def load(directory):
    directory = Path(directory)
    if not directory.is_dir() or directory.is_symlink():
        raise ValueError('Choose the reviewed local F03 directory.')
    review = json.loads(read_pinned(Path(__file__).with_name('reference')/'BTS-2026-09-REVIEW.json',
                                    REVIEW_HASH,32768))
    assert review['exact_projection_sha256']==CSV_HASH and review['projection_filename']==FILENAME
    data = read_pinned(directory/FILENAME,CSV_HASH,400000)
    return data,review
