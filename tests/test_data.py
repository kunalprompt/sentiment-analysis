import hashlib
from pathlib import Path

import pandas as pd
import pytest

from sentiment_analysis import data


def test_source_escapes_are_undone():
    cleaned = data.clean_source_text(pd.Series([r"great\nfood", r"a \"treat\"", "plain"]))
    assert cleaned.tolist() == ["great\nfood", 'a "treat"', "plain"]


def test_load_split_maps_stars_to_labels(tmp_path):
    pd.DataFrame({"text": list("abcde"), "label": range(5)}).to_parquet(tmp_path / "test.parquet")
    df = data.load_split(tmp_path, "test", rows=None, seed=0)
    assert df["label"].tolist() == ["negative", "negative", "neutral", "positive", "positive"]


def test_sampling_is_reproducible(data_dir):
    first, second = (data.load_split(data_dir, "train", rows=7, seed=1) for _ in range(2))
    assert len(first) == 7
    pd.testing.assert_frame_equal(first, second)


@pytest.fixture
def upstream(tmp_path, monkeypatch):
    source = tmp_path / "upstream"
    source.mkdir()
    (source / "f.parquet").write_bytes(b"payload")
    monkeypatch.setattr(data, "BASE_URL", source.as_uri())
    return tmp_path / "out"


def test_download_keeps_verified_file(upstream: Path, monkeypatch):
    digest = hashlib.sha256(b"payload").hexdigest()
    monkeypatch.setattr(data, "FILES", {"train": ("f.parquet", digest)})
    data.download(upstream)
    assert (upstream / "train.parquet").read_bytes() == b"payload"


def test_download_rejects_corrupt_file(upstream: Path, monkeypatch):
    monkeypatch.setattr(data, "FILES", {"train": ("f.parquet", "0" * 64)})
    with pytest.raises(ValueError, match="Checksum mismatch"):
        data.download(upstream)
    assert not (upstream / "train.parquet").exists()
