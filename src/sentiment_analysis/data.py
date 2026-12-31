"""Fetch and load the Yelp Review Full dataset."""

import hashlib
import logging
import shutil
import tempfile
import urllib.request
from pathlib import Path

import pandas as pd

from sentiment_analysis.labels import NEGATIVE, NEUTRAL, POSITIVE

logger = logging.getLogger(__name__)

# Pinning the revision and verifying checksums makes a training run reproducible
# even if the upstream dataset changes.
REVISION = "c1f9ee939b7d05667af864ee1cb066393154bf85"
BASE_URL = (
    f"https://huggingface.co/datasets/Yelp/yelp_review_full/resolve/{REVISION}/yelp_review_full"
)
FILES = {
    "train": (
        "train-00000-of-00001.parquet",
        "da3ca3dcc52b1e2e44195b53668610d645a59010a985dd45aa12e1109cd44601",
    ),
    "test": (
        "test-00000-of-00001.parquet",
        "bf06d5969bff93ecd4a6d4b330643761ce108b42e9b8a894cf82c9df02a08540",
    ),
}

# The dataset stores star ratings as 0-4. Three stars is the only rating that
# is ambiguous by construction, so it alone becomes "neutral".
STARS_TO_LABEL = {0: NEGATIVE, 1: NEGATIVE, 2: NEUTRAL, 3: POSITIVE, 4: POSITIVE}


def _sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def download(data_dir: Path) -> None:
    """Download both splits into `data_dir`, skipping files already present and intact."""
    data_dir.mkdir(parents=True, exist_ok=True)
    for split, (filename, expected) in FILES.items():
        target = data_dir / f"{split}.parquet"
        if target.exists() and _sha256(target) == expected:
            logger.info("%s already present", target)
            continue
        logger.info("Downloading %s split", split)
        # Verify on local disk first so a partial file never lands in the volume.
        with tempfile.TemporaryDirectory() as tmp:
            partial = Path(tmp) / filename
            with (
                urllib.request.urlopen(f"{BASE_URL}/{filename}", timeout=60) as src,
                partial.open("wb") as dst,
            ):
                shutil.copyfileobj(src, dst)
            if (actual := _sha256(partial)) != expected:
                raise ValueError(f"Checksum mismatch for {filename}: {actual} != {expected}")
            shutil.copyfile(partial, target)


def clean_source_text(text: pd.Series) -> pd.Series:
    r"""Undo the dataset's escaping.

    About half the reviews contain a literal backslash-n where the author typed a
    newline (and `\"` for quotes). Left alone, "great\nfood" tokenises to "great",
    "nfood": vocabulary that live requests, which carry real newlines, never hit.
    """
    return text.str.replace(r"\n", "\n", regex=False).str.replace(r"\"", '"', regex=False)


def load_split(data_dir: Path, split: str, rows: int | None, seed: int) -> pd.DataFrame:
    """Load a split as `text` and `label` columns, optionally sampling `rows` rows."""
    df = pd.read_parquet(data_dir / f"{split}.parquet", columns=["text", "label"])
    if rows is not None and rows < len(df):
        df = df.sample(rows, random_state=seed)
    return pd.DataFrame(
        {"text": clean_source_text(df["text"]), "label": df["label"].map(STARS_TO_LABEL)}
    ).reset_index(drop=True)
