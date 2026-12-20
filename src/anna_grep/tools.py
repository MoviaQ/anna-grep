"""Narzędzia agenta tylko do odczytu, zamknięte w katalogu repozytorium (D-016).

Bezpieczeństwo jest egzekwowane tutaj, w programie, a nie w prompcie (synteza 2026-12-07, §3.6):
każda ścieżka jest rozwiązywana do realpath i musi leżeć w realpath repozytorium. Dowiązanie
symboliczne wskazujące poza repozytorium jest odrzucane tak samo jak `../`.

Wyniki są ograniczone limitami. Ucięcie jest jawne (`truncated`, `omitted`), zgodnie z D-015.
Wartości limitów nie mają wartości domyślnych, bo D-015 każe je wyznaczyć z danych.
"""

from __future__ import annotations

import math
import os
import shutil
import stat
import subprocess
from dataclasses import dataclass
from fnmatch import fnmatchcase
from functools import cache
from pathlib import Path, PurePosixPath


class ToolError(Exception):
    """Odmowa wykonania narzędzia z czytelnym powodem, który trafia do modelu i do logu."""


@dataclass(frozen=True)
class Limits:
    max_read_lines: int
    max_grep_matches: int
    max_glob_results: int
    max_line_chars: int
    grep_timeout_s: float

    def __post_init__(self) -> None:
        for name in ("max_read_lines", "max_grep_matches", "max_glob_results", "max_line_chars"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} musi być liczbą całkowitą")
            if value < 1:
                raise ValueError(f"{name} musi być >= 1")
        timeout = self.grep_timeout_s
        valid_timeout = not isinstance(timeout, bool) and isinstance(timeout, (int, float))
        if valid_timeout:
            try:
                valid_timeout = math.isfinite(timeout) and timeout > 0
            except OverflowError:
                valid_timeout = False
        if not valid_timeout:
            raise ValueError("grep_timeout_s musi być skończoną liczbą > 0")


@dataclass(frozen=True)
class ToolResult:
    text: str
    truncated: bool
    omitted: int  # ile pozycji (linii, trafień, ścieżek) pominięto przez limit
    resolved_path: str | None = None  # kanoniczna ścieżka względna dla `read` (bez wyścigu w logu)


class RepoTools:
    """`read`, `grep` i `glob` dla jednego repozytorium."""

    def __init__(self, root: Path, limits: Limits) -> None:
        try:
            resolved = Path(root).resolve(strict=True)
            is_dir = resolved.is_dir()
        except (OSError, RuntimeError):
            raise ToolError(f"nie można rozwiązać korzenia repozytorium: {root}") from None
        if not is_dir:
            raise ToolError(f"korzeń repozytorium nie jest katalogiem: {root}")
        self.root = resolved
        self.limits = limits

    # --- ścieżki -------------------------------------------------------------------------

    def resolve(self, rel_path: str) -> Path:
        """Zamienia ścieżkę względną na realpath w repozytorium albo zgłasza ToolError."""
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
            raise ToolError(f"nie ma takiej ścieżki: {rel_path}") from None
        except (OSError, RuntimeError) as exc:  # pętla dowiązań, brak uprawnień
            raise ToolError(f"nie można rozwiązać ścieżki {rel_path}: {exc}") from None
        if not real.is_relative_to(self.root):
            raise ToolError(f"ścieżka wychodzi poza repozytorium: {rel_path}")
        if self._is_in_git_dir(real):
            raise ToolError(f"katalog .git nie jest dostępny: {rel_path}")
        return real

    def _is_in_git_dir(self, real: Path) -> bool:
        return ".git" in real.relative_to(self.root).parts

    def _rel(self, real: Path) -> str:
        return real.relative_to(self.root).as_posix()

    # --- read ----------------------------------------------------------------------------

    def _read_file_with_path(self, rel_path: str) -> tuple[str, bytes]:
        """Czyta plik po rozwiązaniu bez podążania za podmienionym dowiązaniem (TOCTOU)."""
        real = self.resolve(rel_path)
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
        except (OSError, RuntimeError) as exc:
            os.close(fd)
            raise ToolError(f"nie można odczytać pliku {rel_path}: {exc}") from None
        except ToolError:
            os.close(fd)
            raise

        try:
            with os.fdopen(fd, "rb") as stream:
                data = stream.read()
        except OSError as exc:
            raise ToolError(f"nie można odczytać pliku {rel_path}: {exc}") from None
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
        """Zwraca linie z numerami. Zakres jest domknięty i liczony od 1."""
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
        if last > n:
            raise ToolError(f"end_line {last} poza plikiem ({n} linii): {rel_path}")
        stop = min(last, start_line + self.limits.max_read_lines - 1)
        body = [self.format_line(i, lines[i - 1]) for i in range(start_line, stop + 1)]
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

        Pomija wpisy z `.gitignore` oraz katalogi `.git`, `.venv` i `node_modules` (D-016).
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
        found: set[str] = set()
        rejected = 0
        # Katalogi z widocznymi plikami (i korzeń): tylko tam szukamy dowiązań, bo `rg --files`
        # samych dowiązań nie wypisuje, a katalogi ignorowane są pomijane.
        scan_dirs: set[PurePosixPath] = {PurePosixPath()}
        for rel in self._rg_files():
            rel_path = PurePosixPath(rel)
            parent = rel_path.parent
            while parent != PurePosixPath():
                scan_dirs.add(parent)
                parent = parent.parent
            if _glob_matches(rel_path.parts, pure.parts) and self._accept_glob_path(rel, found):
                rejected += 1
        for rel_dir in sorted(scan_dirs):
            try:
                with os.scandir(self.root / rel_dir) as entries:
                    symlinks = [entry.name for entry in entries if entry.is_symlink()]
            except OSError as exc:
                raise ToolError(f"nie można odczytać katalogu {rel_dir}: {exc}") from None
            for name in symlinks:
                rel = (rel_dir / name).as_posix()
                if _glob_matches(PurePosixPath(rel).parts, pure.parts) and self._accept_glob_path(
                    rel, found
                ):
                    rejected += 1
        ordered = sorted(found)
        shown = ordered[: self.limits.max_glob_results]
        omitted = len(ordered) - len(shown)
        text = "\n".join(shown)
        if rejected:
            # Jawnie: model ma wiedzieć, że coś pominięto i dlaczego.
            text += f"\n[pominięto {rejected} ścieżek poza repozytorium, w .git lub zepsutych]"
        return ToolResult(text=text.strip("\n"), truncated=omitted > 0, omitted=omitted)

    def _rg_files(self) -> list[str]:
        """Ścieżki plików z ripgrepa: z `.gitignore`, z ukrytymi, bez ciężkich katalogów."""
        rg = _find_rg("glob")
        args = [
            rg,
            "--files",
            "--null",
            "--no-config",
            "--no-follow",
            "--hidden",
            "--no-require-git",
            "--glob=!.git",
            "--glob=!.venv",
            "--glob=!node_modules",
        ]
        try:
            proc = subprocess.run(
                args,
                cwd=self.root,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=self.limits.grep_timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            raise ToolError(
                f"glob przekroczył limit czasu {self.limits.grep_timeout_s} s"
            ) from None
        except OSError as exc:
            raise ToolError(f"nie można uruchomić glob: {exc}") from None
        if proc.returncode == 1:
            return []
        if proc.returncode != 0:
            stderr = proc.stderr.decode("utf-8", errors="backslashreplace").strip()
            raise ToolError(f"glob zakończył się błędem: {stderr}")
        raw = proc.stdout.split(b"\x00")
        if raw and raw[-1] == b"":
            raw.pop()
        return [os.fsdecode(item) for item in raw if item]

    def _accept_glob_path(self, rel: str, found: set[str]) -> bool:
        """Dodaje plik do wyniku; True, gdy ścieżka jest poza repozytorium, w `.git` lub zepsuta."""
        try:
            real = (self.root / rel).resolve(strict=True)
        except (OSError, RuntimeError):
            return True
        rel_parts = PurePosixPath(rel).parts
        if ".git" in rel_parts or not real.is_relative_to(self.root) or self._is_in_git_dir(real):
            return True
        if real.is_file():
            found.add(rel)
        return False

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
            if entry.name == ".git":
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
        rg = _find_rg("grep")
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
        try:
            timeout = self.limits.grep_timeout_s
            if input_data is None:
                proc = subprocess.run(
                    args,
                    cwd=self.root,
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    timeout=timeout,
                    check=False,
                )
            else:
                proc = subprocess.run(
                    args,
                    cwd=self.root,
                    input=input_data,
                    capture_output=True,
                    timeout=timeout,
                    check=False,
                )
        except subprocess.TimeoutExpired:
            raise ToolError(
                f"grep przekroczył limit czasu {self.limits.grep_timeout_s} s"
            ) from None
        except OSError as exc:
            raise ToolError(f"nie można uruchomić grep: {exc}") from None
        if proc.returncode == 1:
            return ToolResult(text="", truncated=False, omitted=0)
        if proc.returncode != 0:
            stderr = proc.stderr.decode("utf-8", errors="backslashreplace").strip()
            raise ToolError(f"grep zakończył się błędem: {stderr}")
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
        shown = out[: self.limits.max_grep_matches]
        omitted = len(out) - len(shown)
        text = "\n".join(self._clip(line) for line in shown)
        return ToolResult(text=text, truncated=omitted > 0, omitted=omitted)

    def format_line(self, line_no: int, line: str) -> str:
        """Renderuje numerowaną linię z przycięciem do `limits.max_line_chars`."""
        return f"{line_no}: {self._clip(line)}"

    def _clip(self, line: str) -> str:
        limit = self.limits.max_line_chars
        if len(line) <= limit:
            return line
        return f"{line[:limit]}… [+{len(line) - limit} znaków]"


def _find_rg(tool: str) -> str:
    rg = shutil.which("rg")
    if rg is None:
        # Bez tego użytkownik dostawał FileNotFoundError z subprocess, bez podpowiedzi.
        raise ToolError(
            f"nie znaleziono `rg` (ripgrep) w PATH; {tool} go wymaga — "
            "zainstaluj ripgrep: `brew install ripgrep` (macOS) "
            "albo `sudo apt-get install ripgrep` (Linux)"
        )
    return rg


def _glob_matches(parts: tuple[str, ...], pattern: tuple[str, ...]) -> bool:
    """Dopasowanie ścieżki do wzorca `pathlib` (`**` to cały człon, zero lub więcej)."""

    @cache
    def match(path_index: int, pattern_index: int) -> bool:
        if pattern_index == len(pattern):
            return path_index == len(parts)
        part = pattern[pattern_index]
        if part == "**":
            if match(path_index, pattern_index + 1):
                return True
            return path_index < len(parts) and match(path_index + 1, pattern_index)
        if path_index == len(parts) or not fnmatchcase(parts[path_index], part):
            return False
        return match(path_index + 1, pattern_index + 1)

    return match(0, 0)


def _require_int(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ToolError(f"{name} musi być liczbą całkowitą")
