"""Odcisk kodu budującego gold: wykrywa zmianę logiki bez regeneracji `gold.jsonl`.

`gold.jsonl` powstaje z kodu w `anna_grep/harness/`. Jeśli ktoś zmieni parser diffów,
regiony, podział, dostęp do gita albo reguły wykluczeń, a nie zbuduje wzorca od nowa,
to dane i kod przestają być zgodne — a testy jednostkowe nadal przechodzą. Odpisu pilnuje
osobny plik `gold.meta.json`, który zapisuje `build_gold`.

Odcisk liczymy z surowych bajtów plików, nie z AST: `ast.unparse` daje inny tekst na
różnych wersjach Pythona (3.12 vs 3.13), więc test czerwieniłby się bez powodu na
wspieranej wersji. Kompromis: zmiana komentarza też wymaga regeneracji wzorca.
"""

import hashlib
from pathlib import Path

# Moduły, które kształtują zawartość `gold.jsonl`. Zmiana w którymkolwiek wymaga
# regeneracji, bo inaczej wzorzec nie odpowiada już kodowi.
FINGERPRINT_FILES = (
    "build_gold.py",
    "dataset.py",
    "diff.py",
    "exclusions.py",
    "fingerprint.py",
    "git_repo.py",
    "gold.py",
    "regions.py",
    "split.py",
)


def source_fingerprint(harness_dir: Path) -> str:
    """Sha256 surowych bajtów wszystkich modułów budujących gold."""
    digest = hashlib.sha256()
    for name in FINGERPRINT_FILES:
        digest.update(name.encode())
        digest.update(b"\0")
        digest.update((harness_dir / name).read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()
