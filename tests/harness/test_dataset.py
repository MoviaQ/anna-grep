"""Testy pobierania zbioru: świeży plik, uszkodzony cache i zła treść z serwera."""

import hashlib

import pytest

import anna_grep.harness.dataset as dataset
from anna_grep.harness.dataset import DatasetError, DatasetPin, fetch

GOOD = b"parquet-bytes"
PIN = DatasetPin(
    name="demo/data",
    revision="a" * 40,
    file="data/test.parquet",
    sha256=hashlib.sha256(GOOD).hexdigest(),
)


class FakeResponse:
    def __init__(self, data: bytes) -> None:
        self.data = data

    def read(self) -> bytes:
        return self.data

    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, *args: object) -> None:
        return None


def test_fetch_downloads_missing_file(tmp_path, monkeypatch):
    monkeypatch.setattr(dataset.urllib.request, "urlopen", lambda url, timeout: FakeResponse(GOOD))
    path = fetch(PIN, tmp_path)
    assert path.read_bytes() == GOOD
    assert path == tmp_path / "demo__data" / PIN.revision / PIN.file


def test_fetch_replaces_corrupted_cache(tmp_path, monkeypatch):
    target = tmp_path / "demo__data" / PIN.revision / PIN.file
    target.parent.mkdir(parents=True)
    target.write_bytes(b"broken")
    monkeypatch.setattr(dataset.urllib.request, "urlopen", lambda url, timeout: FakeResponse(GOOD))
    assert fetch(PIN, tmp_path).read_bytes() == GOOD


def test_fetch_fails_when_server_returns_wrong_content(tmp_path, monkeypatch):
    monkeypatch.setattr(
        dataset.urllib.request, "urlopen", lambda url, timeout: FakeResponse(b"wrong")
    )
    with pytest.raises(DatasetError, match="sha256"):
        fetch(PIN, tmp_path)


def test_fetch_does_not_leave_partial_file(tmp_path, monkeypatch):
    monkeypatch.setattr(
        dataset.urllib.request, "urlopen", lambda url, timeout: FakeResponse(b"wrong")
    )
    with pytest.raises(DatasetError):
        fetch(PIN, tmp_path)
    assert list(tmp_path.rglob("*.part")) == []
