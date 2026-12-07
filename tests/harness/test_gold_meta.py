"""Test zgodności `gold.jsonl` z kodem, który go zbudował.

Ten test nie potrzebuje klonów repozytoriów ani sieci: porównuje odcisk kodu
(`gold.meta.json`) z aktualnym kodem modułów budujących gold. Jeśli ktoś zmieni logikę
diffów, regionów, podziału albo wykluczeń bez regeneracji wzorca, test czerwienieje.
"""

import hashlib
import json
from pathlib import Path

from anna_grep.harness.dataset import PINS
from anna_grep.harness.fingerprint import source_fingerprint

ROOT = Path(__file__).resolve().parents[2]
HARNESS_DIR = ROOT / "src" / "anna_grep" / "harness"
META_PATH = ROOT / "eval" / "tasks" / "gold.meta.json"


def test_meta_matches_build_code():
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    assert meta["fingerprint"] == source_fingerprint(HARNESS_DIR), (
        "gold.jsonl zbudowano innym kodem niż obecny; uruchom ponownie "
        "`uv run python -m anna_grep.harness.build_gold --dataset verified`"
    )


def test_meta_describes_the_committed_gold():
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    gold_bytes = (ROOT / "eval" / "tasks" / "gold.jsonl").read_bytes()
    records = [json.loads(line) for line in gold_bytes.decode(encoding="utf-8").splitlines()]
    assert meta["gold_sha256"] == hashlib.sha256(gold_bytes).hexdigest(), (
        "gold.jsonl zmieniono ręcznie albo zbudowano innym kodem; zregeneruj wzorzec"
    )
    assert meta["dataset"] == PINS["verified"].label
    assert meta["dataset_key"] == "verified"
    assert meta["records"] == len(records)
    assert meta["splits"] == {
        split: sum(r["split"] == split for r in records) for split in meta["splits"]
    }
    assert sum(meta["splits"].values()) == meta["records"]
