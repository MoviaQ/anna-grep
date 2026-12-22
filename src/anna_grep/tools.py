"""Narzędzia agenta tylko do odczytu, zamknięte w katalogu repozytorium (D-016).

Bezpieczeństwo jest egzekwowane tutaj, w programie, a nie w prompcie (synteza 2026-12-07, §3.6):
każda ścieżka jest rozwiązywana do realpath i musi leżeć w realpath repozytorium. Dowiązanie
symboliczne wskazujące poza repozytorium jest odrzucane tak samo jak `../`.

Wyniki są ograniczone limitami. Ucięcie jest jawne (`truncated`, `omitted`), zgodnie z D-015.
Wartości limitów nie mają wartości domyślnych, bo D-015 każe je wyznaczyć z danych.
"""

from __future__ import annotations

import difflib
import math
import os
import re
import shutil
import stat
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from anna_grep.globbing import (
    IgnoreRule,
    dir_may_match,
    glob_matches,
    is_ignored,
    parse_ignore_text,
)
from anna_grep.harness.regions import RegionError, Span, find_spans, region_for_line


class ToolError(Exception):
    """Odmowa wykonania narzędzia z czytelnym powodem, który trafia do modelu i do logu."""


_GLOB_SKIP_DIRS = (".git", ".venv", "node_modules")
_GLOB_SKIP_NAMES = frozenset(name.casefold() for name in _GLOB_SKIP_DIRS)
_IGNORE_FILES = (".gitignore", ".ignore", ".rgignore")
_MAX_IGNORE_BYTES = 1_048_576
_MAX_PATH_HINTS = 3
_MIN_HINT_SIMILARITY = 0.6  # poniżej tego nazwa pliku nie przypomina szukanej
_GREP_ROW = re.compile(r"^(.+?):(\d+):")

# AG-013: kolejność trafień `grep` za przełącznikiem `grep_rank`.
_GREP_ROW_PATH = re.compile(r"^(.+?):\d+:")
_GREP_PER_FILE = 10  # tyle trafień pliku ma pierwszeństwo, gdy wynik trzeba uciąć
_GREP_HIDDEN_FILES = 10  # tyle pominiętych plików wymieniamy z nazwy
_CODE_SUFFIXES = frozenset(
    [
        ".c",
        ".cc",
        ".cpp",
        ".cs",
        ".go",
        ".h",
        ".hpp",
        ".java",
        ".js",
        ".jsx",
        ".kt",
        ".m",
        ".php",
        ".py",
        ".pyi",
        ".pyx",
        ".pxd",
        ".rb",
        ".rs",
        ".scala",
        ".sh",
        ".swift",
        ".ts",
        ".tsx",
    ]
)
_DOC_DIRS = frozenset(("doc", "docs"))


@dataclass(frozen=True)
class Limits:
    max_read_lines: int
    max_grep_matches: int
    max_glob_results: int
    max_line_chars: int
    grep_timeout_s: float
    glob_timeout_s: float

    def __post_init__(self) -> None:
        for name in ("max_read_lines", "max_grep_matches", "max_glob_results", "max_line_chars"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} musi być liczbą całkowitą")
            if value < 1:
                raise ValueError(f"{name} musi być >= 1")
        for name in ("grep_timeout_s", "glob_timeout_s"):
            timeout = getattr(self, name)
            valid_timeout = not isinstance(timeout, bool) and isinstance(timeout, (int, float))
            if valid_timeout:
                try:
                    valid_timeout = math.isfinite(timeout) and timeout > 0
                except OverflowError:
                    valid_timeout = False
            if not valid_timeout:
                raise ValueError(f"{name} musi być skończoną liczbą > 0")


@dataclass(frozen=True)
class ToolResult:
    text: str
    truncated: bool
    omitted: int  # ile pozycji (linii, trafień, ścieżek) pominięto przez limit
    resolved_path: str | None = None  # kanoniczna ścieżka względna dla `read` (bez wyścigu w logu)


class RepoTools:
    """`read`, `grep` i `glob` dla jednego repozytorium."""

    def __init__(
        self,
        root: Path,
        limits: Limits,
        *,
        path_hints: bool = False,
        grep_rank: bool = False,
        grep_scope: bool = False,
    ) -> None:
        try:
            resolved = Path(root).resolve(strict=True)
            is_dir = resolved.is_dir()
        except (OSError, RuntimeError):
            raise ToolError(f"nie można rozwiązać korzenia repozytorium: {root}") from None
        if not is_dir:
            raise ToolError(f"korzeń repozytorium nie jest katalogiem: {root}")
        self.root = resolved
        self.limits = limits
        self.path_hints = path_hints  # AG-012: domyślnie wyłączone (baseline D-022 bez zmian)
        self.grep_rank = grep_rank
        self.grep_scope = grep_scope

    # --- ścieżki -------------------------------------------------------------------------

    def resolve(self, rel_path: str) -> Path:
        """Zamienia ścieżkę względną na realpath w repozytorium albo zgłasza ToolError."""
        try:
            return self._resolve(rel_path)
        except _MissingPath as exc:
            hint = self._path_hint(rel_path) if self.path_hints else ""
            raise ToolError(f"{exc}{hint}") from None

    def _resolve(self, rel_path: str) -> Path:
        """Jak `resolve`, bez podpowiedzi (dla ścieżek, których nie podał model)."""
        if not isinstance(rel_path, str) or rel_path == "":
            raise ToolError("ścieżka musi być niepustym napisem")
        if "\x00" in rel_path:
            raise ToolError("ścieżka zawiera bajt NUL")
        if Path(rel_path).is_absolute() or PurePosixPath(rel_path).is_absolute():
            raise ToolError(
                f"ścieżka musi być względna wobec repozytorium: {rel_path} (katalog główny to `.`)"
            )
        candidate = self.root / rel_path
        try:
            real = candidate.resolve(strict=True)
        except FileNotFoundError:
            raise _MissingPath(f"nie ma takiej ścieżki: {rel_path}") from None
        except (OSError, RuntimeError) as exc:  # pętla dowiązań, brak uprawnień
            raise ToolError(f"nie można rozwiązać ścieżki {rel_path}: {exc}") from None
        if not real.is_relative_to(self.root):
            raise ToolError(f"ścieżka wychodzi poza repozytorium: {rel_path}")
        if self._is_in_git_dir(real):
            raise ToolError(f"katalog .git nie jest dostępny: {rel_path}")
        return real

    def _path_hint(self, missing: str) -> str:
        """Do 3 istniejących, nieignorowanych plików o nazwie najbliższej brakującej (AG-012)."""
        wanted = PurePosixPath(missing)
        try:
            deadline = time.monotonic() + self.limits.glob_timeout_s
            ranked: list[tuple[float, float, str]] = []
            for rel in self._walk_glob_entries(("**",)):
                self._check_glob_deadline(deadline)
                name = PurePosixPath(rel).name
                similarity = _similarity(wanted.name, name)
                if similarity >= _MIN_HINT_SIMILARITY:
                    ranked.append((-similarity, -_similarity(str(wanted), rel), rel))
            found: list[str] = []
            for _name_score, _path_score, rel in sorted(ranked):
                self._check_glob_deadline(deadline)
                try:
                    real = self._resolve(rel)
                except ToolError:
                    continue  # dowiązanie poza repozytorium, do .git albo zepsute: nie proponujemy
                if real.is_file():
                    found.append(rel)
                if len(found) == _MAX_PATH_HINTS:
                    break
        except ToolError as exc:
            return f" (podpowiedź niedostępna: {exc})"
        return f" (najbliższe istniejące pliki: {', '.join(found)})" if found else ""

    def _is_in_git_dir(self, real: Path) -> bool:
        return any(part.casefold() == ".git" for part in real.relative_to(self.root).parts)

    def _rel(self, real: Path) -> str:
        return real.relative_to(self.root).as_posix()

    # --- read ----------------------------------------------------------------------------

    def _read_file_with_path(
        self, rel_path: str, *, max_bytes: int | None = None, hints: bool = True
    ) -> tuple[str, bytes]:
        """Czyta plik po rozwiązaniu bez podążania za podmienionym dowiązaniem (TOCTOU).

        `hints=False` dla ścieżek, których nie podał model (pliki ignorowania, zakresy `grep`).
        """
        real = self.resolve(rel_path) if hints else self._resolve(rel_path)
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
        try:
            before = os.lstat(real)
            if not stat.S_ISREG(before.st_mode):
                raise ToolError(f"to nie jest plik: {rel_path}")
            fd = os.open(real, flags)
        except OSError as exc:
            raise ToolError(f"nie można odczytać pliku {rel_path}: {exc}") from None

        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise ToolError(f"to nie jest plik: {rel_path}")
            if (st.st_dev, st.st_ino) != (before.st_dev, before.st_ino):
                raise ToolError(f"plik zmienił się w trakcie otwierania: {rel_path}")
            after = real.resolve(strict=True)
            if not after.is_relative_to(self.root) or self._is_in_git_dir(after):
                raise ToolError(f"ścieżka wyszła poza repozytorium podczas odczytu: {rel_path}")
            after_st = os.lstat(after)
            if (after_st.st_dev, after_st.st_ino) != (st.st_dev, st.st_ino):
                raise ToolError(f"plik zmienił się w trakcie otwierania: {rel_path}")
            if max_bytes is not None and st.st_size > max_bytes:
                raise ToolError(f"plik jest za duży: {rel_path} (> {max_bytes} bajtów)")
        except (OSError, RuntimeError) as exc:
            os.close(fd)
            raise ToolError(f"nie można odczytać pliku {rel_path}: {exc}") from None
        except ToolError:
            os.close(fd)
            raise

        try:
            with os.fdopen(fd, "rb") as stream:
                data = stream.read() if max_bytes is None else stream.read(max_bytes + 1)
        except OSError as exc:
            raise ToolError(f"nie można odczytać pliku {rel_path}: {exc}") from None
        if max_bytes is not None and len(data) > max_bytes:
            raise ToolError(f"plik jest za duży: {rel_path} (> {max_bytes} bajtów)")
        return self._rel(after), data

    def _read_lines_with_path(self, rel_path: str) -> tuple[str, list[str]]:
        canonical, data = self._read_file_with_path(rel_path)
        if b"\x00" in data:
            raise ToolError(f"plik binarny: {rel_path}")
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError as exc:
            # Odmowa zamiast cichego `errors="replace"`: model nie może dostać przekłamanej treści.
            raise ToolError(f"plik nie jest w UTF-8: {rel_path} ({exc.reason})") from None
        # Tylko "\n" kończy linię, tak jak w gicie, rg i gold (`regions.count_lines`).
        # `str.splitlines()` dzieli też na \f, \x1c i \u2028, co przesuwa numerację.
        lines = text.split("\n")
        if lines[-1] == "":
            lines.pop()
        return canonical, [line.removesuffix("\r") for line in lines]

    def read_lines(self, rel_path: str) -> list[str]:
        """Linie pliku tekstowego UTF-8 (bez `\\n` i końcowego `\\r`), numerowane jak w gicie."""
        return self._read_lines_with_path(rel_path)[1]

    def read(self, rel_path: str, start_line: int = 1, end_line: int | None = None) -> ToolResult:
        """Zwraca linie z numerami. Zakres jest domknięty i liczony od 1.

        `end_line` za końcem pliku jest przycinany do ostatniej linii z jawną informacją
        o liczbie linii w pliku; `start_line` poza plikiem nadal jest błędem.
        """
        _require_int("start_line", start_line)
        if end_line is not None:
            _require_int("end_line", end_line)
        canonical, lines = self._read_lines_with_path(rel_path)
        n = len(lines)
        if start_line < 1:
            raise ToolError("start_line musi być >= 1")
        if n == 0:
            if start_line != 1 or end_line not in (None, 0):
                raise ToolError(f"plik jest pusty: {rel_path}")
            return ToolResult(text="", truncated=False, omitted=0, resolved_path=canonical)
        if start_line > n:
            raise ToolError(f"start_line {start_line} poza plikiem ({n} linii): {rel_path}")
        last = n if end_line is None else end_line
        if last < start_line:
            raise ToolError("end_line musi być >= start_line")
        beyond_eof = last > n
        if beyond_eof:
            last = n
        stop = min(last, start_line + self.limits.max_read_lines - 1)
        body = [self.format_line(i, lines[i - 1]) for i in range(start_line, stop + 1)]
        if beyond_eof:
            body.append(f"[plik ma {n} linii]")
        omitted = last - stop
        return ToolResult(
            text="\n".join(body),
            truncated=omitted > 0,
            omitted=omitted,
            resolved_path=canonical,
        )

    # --- glob ----------------------------------------------------------------------------

    def glob(self, pattern: str) -> ToolResult:
        """Pliki pasujące do wzorca (składnia `pathlib`, `**` dla podkatalogów), posortowane.

        Respektuje repo-lokalne pliki ignorowania (`.gitignore`, `.ignore`, `.rgignore`), pomija
        katalogi `.git`, `.venv` i `node_modules` i nie odwiedza dowiązań do katalogów (D-016).
        """
        if not isinstance(pattern, str) or pattern == "":
            raise ToolError("wzorzec musi być niepustym napisem")
        if "\x00" in pattern:
            raise ToolError("wzorzec zawiera bajt NUL")
        pure = PurePosixPath(pattern)
        if pure.is_absolute() or Path(pattern).is_absolute():
            raise ToolError(f"wzorzec musi być względny: {pattern}")
        if ".." in pure.parts:
            raise ToolError(f"wzorzec nie może zawierać '..': {pattern}")
        # pathlib w Pythonie 3.12 wywraca się na tych wzorcach (IndexError, AttributeError,
        # ValueError), więc odrzucamy je tu z czytelnym powodem.
        if not pure.parts:
            raise ToolError(f"wzorzec {pattern!r} nie wybiera plików; podaj np. `*` albo `**/*.py`")
        if any("**" in part and part != "**" for part in pure.parts):
            raise ToolError(f"wzorzec: `**` musi być całym członem ścieżki: {pattern}")
        # W pathlib 3.12 wzorzec z ukośnikiem na końcu albo `**` na końcu pasuje tylko katalogi.
        if pattern.endswith("/") or pure.parts[-1] == "**":
            return ToolResult(text="", truncated=False, omitted=0)
        found: set[str] = set()
        rejected = 0
        for rel in self._walk_glob_entries(pure.parts):
            rel_parts = PurePosixPath(rel).parts
            if not glob_matches(rel_parts, pure.parts):
                continue
            try:
                real = self._resolve(rel)
            except ToolError:
                rejected += 1
                continue
            if real.is_file():
                found.add(rel)
        ordered = sorted(found)
        shown = ordered[: self.limits.max_glob_results]
        omitted = len(ordered) - len(shown)
        text = "\n".join(shown)
        if rejected:
            # Jawnie: model ma wiedzieć, że coś pominięto i dlaczego.
            text += f"\n[pominięto {rejected} ścieżek poza repozytorium, w .git lub zepsutych]"
        return ToolResult(text=text.strip("\n"), truncated=omitted > 0, omitted=omitted)

    def _walk_glob_entries(self, pattern: tuple[str, ...]) -> list[str]:
        """Kandydaci (pliki i dowiązania) w nieignorowanych katalogach, z limitem czasu.

        Dowiązania do katalogów nie są odwiedzane. Ignorowanie jest liczone z repo-lokalnych
        plików `.gitignore`, `.ignore` i `.rgignore`. `.git/info/exclude` nie jest czytane.
        """
        entries_found: list[str] = []
        deadline = time.monotonic() + self.limits.glob_timeout_s
        stack: list[tuple[PurePosixPath, tuple[IgnoreRule, ...]]] = [(PurePosixPath(), ())]
        while stack:
            self._check_glob_deadline(deadline)
            rel_dir, parent_rules = stack.pop()
            rules = parent_rules + self._read_ignore_rules(rel_dir, deadline)
            try:
                with os.scandir(self.root / rel_dir) as entries:
                    for entry in entries:
                        self._check_glob_deadline(deadline)
                        name = entry.name.casefold()
                        if name == ".git" or (
                            name in _GLOB_SKIP_NAMES
                            and (entry.is_symlink() or entry.is_dir(follow_symlinks=False))
                        ):
                            continue
                        rel = (rel_dir / entry.name).as_posix()
                        rel_parts = PurePosixPath(rel).parts
                        if entry.is_symlink():
                            if not is_ignored(rel_parts, False, rules):
                                entries_found.append(rel)
                        elif entry.is_dir(follow_symlinks=False):
                            if not is_ignored(rel_parts, True, rules) and dir_may_match(
                                rel_parts, pattern
                            ):
                                stack.append((PurePosixPath(rel), rules))
                        elif entry.is_file(follow_symlinks=False) and not is_ignored(
                            rel_parts, False, rules
                        ):
                            entries_found.append(rel)
            except OSError as exc:
                raise ToolError(f"nie można odczytać katalogu {rel_dir}: {exc}") from None
        return entries_found

    def _check_glob_deadline(self, deadline: float) -> None:
        if time.monotonic() > deadline:
            raise ToolError(f"glob przekroczył limit czasu {self.limits.glob_timeout_s} s")

    def _read_ignore_rules(self, rel_dir: PurePosixPath, deadline: float) -> tuple[IgnoreRule, ...]:
        base = rel_dir.parts if rel_dir != PurePosixPath() else ()
        rules: list[IgnoreRule] = []
        for name in _IGNORE_FILES:
            self._check_glob_deadline(deadline)
            rel_path = (rel_dir / name).as_posix()
            if not os.path.lexists(self.root / rel_path):
                continue
            _canonical, data = self._read_file_with_path(
                rel_path, max_bytes=_MAX_IGNORE_BYTES, hints=False
            )
            self._check_glob_deadline(deadline)
            try:
                text = data.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ToolError(f"plik nie jest w UTF-8: {rel_path} ({exc.reason})") from None
            rules.extend(parse_ignore_text(text, base))
            self._check_glob_deadline(deadline)
        return tuple(rules)

    def _run_rg(
        self,
        args: list[str],
        *,
        tool: str,
        timeout_s: float,
        input_data: bytes | None = None,
    ) -> subprocess.CompletedProcess[bytes]:
        try:
            if input_data is None:
                proc = subprocess.run(
                    args,
                    cwd=self.root,
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    timeout=timeout_s,
                    check=False,
                )
            else:
                proc = subprocess.run(
                    args,
                    cwd=self.root,
                    input=input_data,
                    capture_output=True,
                    timeout=timeout_s,
                    check=False,
                )
        except subprocess.TimeoutExpired:
            raise ToolError(f"{tool} przekroczył limit czasu {timeout_s} s") from None
        except OSError as exc:
            raise ToolError(f"nie można uruchomić {tool}: {exc}") from None
        if proc.returncode not in (0, 1):
            stderr = proc.stderr.decode("utf-8", errors="backslashreplace").strip()
            raise ToolError(f"{tool} zakończył się błędem: {stderr}")
        return proc

    # --- katalog główny -------------------------------------------------------------------

    def top_level(self) -> str:
        """Wpisy katalogu głównego (katalogi z `/`), posortowane, bez `.git` (D-035).

        Dowiązania wychodzące poza repozytorium albo zepsute są pomijane i liczone jawnie.
        """
        entries, total, skipped = self._top_level()
        lines = list(entries)
        if total > len(entries):
            lines.append(f"[ucięto: pominięto {total - len(entries)} wpisów]")
        if skipped:
            lines.append(f"[pominięto {skipped} dowiązań poza repozytorium lub zepsutych]")
        return "\n".join(lines)

    def top_level_entries(self) -> list[str]:
        """Te same wpisy, które `top_level` pokazuje modelowi, bez komunikatów o pominięciach."""
        return self._top_level()[0]

    def _top_level(self) -> tuple[list[str], int, int]:
        try:
            entries_on_disk = sorted(self.root.iterdir(), key=lambda p: p.name)
        except OSError as exc:
            raise ToolError(f"nie można odczytać katalogu repozytorium: {exc}") from None
        entries: list[str] = []
        skipped = 0
        for entry in entries_on_disk:
            if entry.name.casefold() == ".git":
                continue
            try:
                real = entry.resolve(strict=True)
            except (OSError, RuntimeError):
                skipped += 1
                continue
            if not real.is_relative_to(self.root):
                skipped += 1
                continue
            entries.append(entry.name + ("/" if real.is_dir() else ""))
        return entries[: self.limits.max_glob_results], len(entries), skipped

    # --- grep ----------------------------------------------------------------------------

    def grep(
        self,
        pattern: str,
        rel_path: str = ".",
        ignore_case: bool = False,
        file_glob: str | None = None,
    ) -> ToolResult:
        """Trafienia ripgrepa jako `ścieżka:linia: treść`. Bez podążania za dowiązaniami."""
        if not isinstance(pattern, str) or pattern == "":
            raise ToolError("wzorzec musi być niepustym napisem")
        if "\x00" in pattern:
            raise ToolError("wzorzec zawiera bajt NUL")
        rg = _find_rg()
        real = self.resolve(rel_path)
        target = self._rel(real) or "."
        try:
            target_is_file = stat.S_ISREG(real.stat().st_mode)
        except OSError as exc:
            raise ToolError(f"nie można odczytać ścieżki {rel_path}: {exc}") from None
        args = [
            rg,
            "--no-config",  # ignoruje RIPGREP_CONFIG_PATH użytkownika
            "--line-number",
            "--no-heading",
            "--with-filename",
            "--color=never",
            "--no-follow",
            "--sort=path",  # powtarzalna kolejność trafień (bez tego zależy od wątków)
            "--glob=!.git",
        ]
        if ignore_case:
            args.append("--ignore-case")
        if file_glob is not None:
            # Tylko zawężenie listy plików (np. "*.py"); ścieżki i tak ogranicza `rel_path`.
            if not file_glob or "\x00" in file_glob or "/" in file_glob or file_glob[0] == "!":
                raise ToolError(f"zły filtr plików: {file_glob!r} (oczekiwano np. '*.py')")
            args.append(f"--glob={file_glob}")
        input_data: bytes | None = None
        if target_is_file:
            # Plik czytamy przez bezpieczny fd i podajemy rg na stdin: jawne `rg -- ścieżka`
            # podąża za podmienionym dowiązaniem mimo `--no-follow`.
            canonical, data = self._read_file_with_path(rel_path)
            target = canonical
            args += ["-e", pattern, "-"]
            input_data = data
        else:
            args += ["-e", pattern, "--", target]
        proc = self._run_rg(
            args, tool="grep", timeout_s=self.limits.grep_timeout_s, input_data=input_data
        )
        if proc.returncode == 1:
            return ToolResult(text="", truncated=False, omitted=0)
        if not target_is_file:
            try:
                after_target = self._rel(self.resolve(rel_path)) or "."
            except ToolError as exc:
                raise ToolError(f"ścieżka zmieniła się w trakcie wyszukiwania: {exc}") from None
            if after_target != target:
                raise ToolError(f"ścieżka zmieniła się w trakcie wyszukiwania: {rel_path}")
        # Jak w `read_lines`: tylko "\n" rozdziela trafienia (linia może zawierać \u2028).
        out = proc.stdout.decode("utf-8", errors="backslashreplace").split("\n")
        if out[-1] == "":
            out.pop()
        if target_is_file:
            out = [f"{target}:{line.removeprefix('<stdin>:')}" for line in out]
        elif target == ".":
            # Dla katalogu głównego rg poprzedza ścieżki „./”; reszta API używa ścieżek bez niego.
            out = [line.removeprefix("./") for line in out]
        limit = self.limits.max_grep_matches
        hidden: list[tuple[str, int]] = []
        if self.grep_rank:
            shown, hidden = _rank_grep_rows(out, limit)
        else:
            shown = out[:limit]
        omitted = len(out) - len(shown)
        if self.grep_scope:
            preloaded = {target: input_data} if input_data is not None else None
            rows = self._annotate_grep_matches(shown, preloaded)
        else:
            rows = [self._clip(line) for line in shown]
        if hidden:
            rows.append(self._clip_hidden(hidden))
        text = "\n".join(rows)
        return ToolResult(text=text, truncated=omitted > 0, omitted=omitted)

    def _clip_hidden(self, hidden: list[tuple[str, int]]) -> str:
        named = hidden[:_GREP_HIDDEN_FILES]
        text = ", ".join(f"{self._clip(path)} (+{count})" for path, count in named)
        rest = hidden[_GREP_HIDDEN_FILES:]
        if rest:
            hits = sum(count for _path, count in rest)
            text += f" i {len(rest)} inne pliki ({hits} trafień)"
        return f"[pominięte trafienia: {text}]"

    def _annotate_grep_matches(
        self, lines: list[str], preloaded: dict[str, bytes] | None = None
    ) -> list[str]:
        spans_cache: dict[str, list[Span] | None] = {}
        rendered: list[str] = []
        for raw_line in lines:
            clipped = self._clip(raw_line)
            match = _GREP_ROW.match(raw_line)
            if match is None:
                rendered.append(clipped)
                continue
            rel_path = match.group(1)
            if not rel_path.endswith(".py"):
                rendered.append(clipped)
                continue
            if rel_path not in spans_cache:
                spans_cache[rel_path] = self._load_python_spans(rel_path, preloaded)
            spans = spans_cache[rel_path]
            span = region_for_line(spans, int(match.group(2))) if spans is not None else None
            if span is None:
                rendered.append(clipped)
                continue
            rendered.append(f"{clipped}  [{_format_scope(span)}]")
        return rendered

    def _load_python_spans(
        self, rel_path: str, preloaded: dict[str, bytes] | None
    ) -> list[Span] | None:
        if preloaded is not None and rel_path in preloaded:
            data = preloaded[rel_path]
        else:
            try:
                _canonical, data = self._read_file_with_path(rel_path, hints=False)
            except ToolError:
                return None
        try:
            return find_spans(data)
        except RegionError:
            return None

    def format_line(self, line_no: int, line: str) -> str:
        """Renderuje numerowaną linię z przycięciem do `limits.max_line_chars`."""
        return f"{line_no}: {self._clip(line)}"

    def _clip(self, line: str) -> str:
        limit = self.limits.max_line_chars
        if len(line) <= limit:
            return line
        return f"{line[:limit]}… [+{len(line) - limit} znaków]"


class _MissingPath(ToolError):
    """Ścieżka nie istnieje: jedyny błąd `resolve`, do którego dodajemy podpowiedź."""


def _similarity(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a.casefold(), b.casefold(), autojunk=False).ratio()


def _find_rg() -> str:
    rg = shutil.which("rg")
    if rg is None:
        # Bez tego użytkownik dostawał FileNotFoundError z subprocess, bez podpowiedzi.
        raise ToolError(
            "nie znaleziono `rg` (ripgrep) w PATH; grep go wymaga — "
            "zainstaluj ripgrep: `brew install ripgrep` (macOS) "
            "albo `sudo apt-get install ripgrep` (Linux)"
        )
    return rg


def _grep_file_class(path: str) -> int:
    """0: kod, 1: testy, 2: dokumentacja i reszta."""
    pure = PurePosixPath(path)
    if pure.suffix not in _CODE_SUFFIXES or _DOC_DIRS.intersection(pure.parts[:-1]):
        return 2
    # Sam katalog `test/` to nie testy: np. `django/test/` jest kodem biblioteki.
    if (
        "tests" in pure.parts[:-1]
        or pure.name == "conftest.py"
        or pure.name.startswith("test_")
        or pure.stem.endswith("_test")
    ):
        return 1
    return 0


def _rank_grep_rows(rows: list[str], limit: int) -> tuple[list[str], list[tuple[str, int]]]:
    """Grupuje trafienia po plikach (kod, testy, reszta) i wybiera najwyżej `limit` linii.

    Każdy plik dostaje najpierw do `_GREP_PER_FILE` miejsc; wolne miejsca wracają do plików
    w tej samej kolejności. Zwraca też liczbę ukrytych trafień w każdym pliku.
    """
    files: dict[str, list[str]] = {}
    for row in rows:
        match = _GREP_ROW_PATH.match(row)
        files.setdefault(match.group(1) if match else row, []).append(row)
    order = sorted(files, key=_grep_file_class)  # sortowanie stabilne: w klasie kolejność rg
    taken: dict[str, int] = {}
    free = limit
    for path in order:
        taken[path] = min(len(files[path]), _GREP_PER_FILE, free)
        free -= taken[path]
    for path in order:
        extra = min(len(files[path]) - taken[path], free)
        taken[path] += extra
        free -= extra
    shown = [row for path in order for row in files[path][: taken[path]]]
    hidden = [(path, len(files[path]) - taken[path]) for path in order]
    return shown, [(path, count) for path, count in hidden if count]


def _format_scope(span: Span) -> str:
    kind = "funkcja" if span.kind == "function" else "klasa"
    lines = f"linia {span.start}" if span.start == span.end else f"linie {span.start}–{span.end}"
    return f"{kind} {span.name}, {lines}"


def _require_int(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ToolError(f"{name} musi być liczbą całkowitą")
