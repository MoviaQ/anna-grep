"""Pobieranie zbiorów SWE-bench z Hugging Face z przypiętą rewizją i sumą kontrolną.

Rewizja (hash commita repozytorium zbioru) ustala wersję, a sha256 pliku wykrywa każdą
podmianę treści. Danych nie commitujemy; trafiają do `eval/cache/` (gitignore).

Sprawdzone 2026-12-07: `princeton-nlp/SWE-bench_Verified` (rewizja c104f84) ma te same
500 zadań z identycznymi polami patch, base_commit, problem_statement i test_patch co
przypięta niżej kopia oficjalnej organizacji SWE-bench, która dodaje tylko kolumny
do uruchamiania testów.
"""

import hashlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq


class DatasetError(Exception):
    pass


@dataclass(frozen=True)
class DatasetPin:
    name: str
    revision: str
    file: str
    sha256: str

    @property
    def label(self) -> str:
        return f"{self.name}@{self.revision[:8]}"

    @property
    def url(self) -> str:
        return f"https://huggingface.co/datasets/{self.name}/resolve/{self.revision}/{self.file}"


PINS = {
    "verified": DatasetPin(
        name="SWE-bench/SWE-bench_Verified",
        revision="78f471bf655a3137b2e8a75af1501690ec009ec3",
        file="data/test-00000-of-00001.parquet",
        sha256="030cfd7f2a704c4c0226e7f104c725a3b41230b1d3517f9c915ad7ea5be3fa25",
    ),
    "lite": DatasetPin(
        name="SWE-bench/SWE-bench_Lite",
        revision="b0dde1093fe417d83b7184254edf8199c1f0dff5",
        file="data/test-00000-of-00001.parquet",
        sha256="438e281d80587aa7be470896ce410557002fde02d2ceee3e099331d308f62dd3",
    ),
    # Zbiór treningowy (D-005): 2438 zadań z 11 repozytoriów, licencja MIT (karta zbioru).
    # Rewizja z API Hub 2026-12-14; sha256 policzony z pobranego pliku (43 644 473 B).
    "swegym": DatasetPin(
        name="SWE-Gym/SWE-Gym",
        revision="bb94ed9e39bbeb96a7fcbfb533b80f25a7fd59cb",
        file="data/train-00000-of-00001.parquet",
        sha256="60569cea74bb281f7a5579467436a2bc1932c6e0c5f2f7fa0d084392abd9ad97",
    ),
}


@dataclass(frozen=True)
class Task:
    instance_id: str
    repo: str
    base_commit: str
    patch: str


def verify_sha256(path: Path, expected: str) -> None:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected:
        raise DatasetError(f"sha256 pliku {path} to {digest}, oczekiwano {expected}")


def _download(pin: DatasetPin, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    try:
        with urllib.request.urlopen(pin.url, timeout=120) as response:
            partial.write_bytes(response.read())
        # Sprawdzamy przed przeniesieniem: zła kopia nigdy nie trafia pod docelową nazwę,
        # więc następne uruchomienie pobierze plik od nowa zamiast utknąć na złej kopii.
        verify_sha256(partial, pin.sha256)
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)


def fetch(pin: DatasetPin, cache_dir: Path) -> Path:
    """Zwraca ścieżkę do pliku zbioru; pobiera go, jeśli brakuje albo jest uszkodzony."""
    target = cache_dir / pin.name.replace("/", "__") / pin.revision / pin.file
    if not target.exists():
        _download(pin, target)
    try:
        verify_sha256(target, pin.sha256)
    except DatasetError:
        # Uszkodzony wpis cache (przerwany zapis, podmiana) nie może blokować na stałe:
        # usuwamy go i pobieramy raz jeszcze. Zła treść z serwera nadal kończy się błędem.
        target.unlink()
        _download(pin, target)
        verify_sha256(target, pin.sha256)
    return target


def load_tasks(path: Path) -> list[Task]:
    rows = pq.read_table(path, columns=["instance_id", "repo", "base_commit", "patch"])
    return [Task(**row) for row in rows.to_pylist()]
