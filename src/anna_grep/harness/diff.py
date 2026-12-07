"""Parser gold patcha: które linie starej wersji pliku zmienia patch i gdzie dopisuje kod.

Samo czytanie formatu unified diff robi biblioteka `unidiff`. Tutaj jest tylko nasza
interpretacja (D-025):

- linia usunięta albo zmieniona (`-`) to jednostka wzorca o numerze ze starej strony;
- ciąg samych dopisań (`+` bez `-` w tym samym bloku zmian) to jedno miejsce wstawienia;
- blok, w którym są i `-`, i `+`, to zamiana: liczą się tylko linie `-`, bo dopisane
  linie leżą w tym samym miejscu, które już wskazują linie usunięte.
"""

from dataclasses import dataclass
from typing import Literal

from unidiff.patch import PatchSet

FileStatus = Literal["modified", "added", "deleted", "renamed"]


@dataclass(frozen=True)
class Insertion:
    """Miejsce samego dopisania: nowy kod trafia przed starą linię `insert_before`.

    `insert_before` może być o 1 większe niż liczba linii pliku (dopisanie na końcu).
    Kotwice (linia przed i po) wyznacza `regions.anchors_for`, bo potrzebuje długości pliku.
    """

    insert_before: int


@dataclass(frozen=True)
class FileDiff:
    old_path: str | None  # None dla nowego pliku
    new_path: str | None  # None dla usuniętego pliku
    status: FileStatus
    changed_lines: tuple[int, ...]
    insertions: tuple[Insertion, ...]


def _strip_prefix(name: str) -> str | None:
    if name == "/dev/null":
        return None
    # git dopisuje "a/" po starej stronie i "b/" po nowej.
    if name.startswith(("a/", "b/")):
        return name[2:]
    return name


def _status(patched_file) -> FileStatus:
    # Status bierzemy z nagłówków "/dev/null", a nie z kształtu hunków: `unidiff` uznaje
    # za nowy także istniejący pusty plik, który dostaje treść ("@@ -0,0 +1,2 @@").
    if patched_file.source_file == "/dev/null":
        return "added"
    if patched_file.target_file == "/dev/null":
        return "deleted"
    if patched_file.is_rename:
        return "renamed"
    return "modified"


def _scan_hunk(hunk) -> tuple[list[int], list[Insertion]]:
    changed: list[int] = []
    insertions: list[Insertion] = []
    # Numer starej linii, która przyjdzie jako następna. Przy nagłówku "-5,0" (diff bez
    # kontekstu) git zapisuje numer linii, ZA którą wstawia, więc następna stara linia to 6.
    next_old = hunk.source_start if hunk.source_length > 0 else hunk.source_start + 1
    in_block = False
    block_has_removed = False
    block_insert_before = 0

    def close_block() -> None:
        if in_block and not block_has_removed:
            insertions.append(Insertion(insert_before=block_insert_before))

    for line in hunk:
        if line.line_type == "\\":  # "\ No newline at end of file" to nie jest linia kodu
            continue
        if line.is_context:
            close_block()
            in_block = False
            next_old = line.source_line_no + 1
            continue
        if not in_block:
            in_block = True
            block_has_removed = False
            block_insert_before = next_old
        if line.is_removed:
            block_has_removed = True
            changed.append(line.source_line_no)
            next_old = line.source_line_no + 1
    close_block()
    return changed, insertions


def parse_patch(patch: str) -> list[FileDiff]:
    """Zamienia tekst patcha na listę zmian w plikach, w kolejności z patcha."""
    result: list[FileDiff] = []
    for patched_file in PatchSet(patch):
        status = _status(patched_file)
        changed: list[int] = []
        insertions: list[Insertion] = []
        # W nowym pliku nie ma starej strony, więc nie ma czego kotwiczyć.
        if status != "added":
            for hunk in patched_file:
                hunk_changed, hunk_insertions = _scan_hunk(hunk)
                changed.extend(hunk_changed)
                insertions.extend(hunk_insertions)
        result.append(
            FileDiff(
                old_path=_strip_prefix(patched_file.source_file),
                new_path=_strip_prefix(patched_file.target_file),
                status=status,
                changed_lines=tuple(changed),
                insertions=tuple(insertions),
            )
        )
    return result
