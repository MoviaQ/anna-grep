"""Odcisk kodu budującego gold: wykrywa zmianę logiki bez regeneracji `gold.jsonl`.

`gold.jsonl` powstaje z kodu w `anna_grep/harness/`. Jeśli ktoś zmieni parser diffów,
regiony, podział albo reguły wykluczeń, a nie zbuduje wzorca od nowa, to dane i kod
przestają być zgodne — a testy jednostkowe nadal przechodzą. Odpisu pilnuje osobny plik
`gold.meta.json`, który zapisuje `build_gold`.

Odcisk liczymy z drzewa AST po usunięciu docstringów, więc zmiana komentarza albo
formatowania nie wymusza regeneracji. Każda zmiana zachowania (nowy warunek, inny próg)
zmienia odcisk i wymaga przeliczenia wzorca.
"""

import ast
import hashlib
from pathlib import Path

# Moduły, które kształtują zawartość `gold.jsonl`. Zmiana w którymkolwiek wymaga
# regeneracji, bo inaczej wzorzec nie odpowiada już kodowi.
FINGERPRINT_FILES = (
    "build_gold.py",
    "dataset.py",
    "diff.py",
    "gold.py",
    "regions.py",
    "split.py",
)


def _normalized_source(path: Path) -> bytes:
    """Kod bez docstringów i formatowania: to, co wpływa na wynik, nie na wygląd."""
    tree = ast.parse(path.read_bytes(), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Module | ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            body = node.body
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                node.body = body[1:] or [ast.Pass()]
    return ast.unparse(tree).encode()


def source_fingerprint(harness_dir: Path) -> str:
    """Sha256 znormalizowanego kodu wszystkich modułów budujących gold."""
    digest = hashlib.sha256()
    for name in FINGERPRINT_FILES:
        digest.update(name.encode())
        digest.update(b"\0")
        digest.update(_normalized_source(harness_dir / name))
        digest.update(b"\0")
    return digest.hexdigest()
