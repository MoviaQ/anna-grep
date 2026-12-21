"""Dopasowywanie wzorców plików i reguł repo-lokalnych plików ignorowania."""

from __future__ import annotations

import re
from dataclasses import dataclass
from fnmatch import fnmatchcase
from functools import cache


@dataclass(frozen=True)
class IgnoreRule:
    base: tuple[str, ...]
    pattern: str
    negated: bool
    dir_only: bool
    anchored: bool


def glob_matches(parts: tuple[str, ...], pattern: tuple[str, ...]) -> bool:
    """Ścieżka pasująca do wzorca `pathlib` (`**` to cały człon, zero lub więcej)."""
    reachable = [True] + [False] * len(parts)
    for part in pattern:
        nxt = [False] * (len(parts) + 1)
        if part == "**":
            seen = False
            for index, active in enumerate(reachable):
                seen = seen or active
                nxt[index] = seen
        else:
            for index in range(len(parts)):
                if reachable[index] and fnmatchcase(parts[index], part):
                    nxt[index + 1] = True
        reachable = nxt
    return reachable[len(parts)]


def dir_may_match(dir_parts: tuple[str, ...], pattern: tuple[str, ...]) -> bool:
    """Czy katalog może zawierać plik pasujący do wzorca (przycinanie spaceru)."""
    if not dir_parts:
        return True
    if "**" not in pattern:
        if len(dir_parts) >= len(pattern):
            return False
        return all(fnmatchcase(dir_parts[i], pattern[i]) for i in range(len(dir_parts)))
    first_double_star = pattern.index("**")
    if len(dir_parts) <= first_double_star:
        return all(fnmatchcase(dir_parts[i], pattern[i]) for i in range(len(dir_parts)))
    return True


def parse_ignore_text(text: str, base: tuple[str, ...]) -> tuple[IgnoreRule, ...]:
    """Reguły z treści `.gitignore`/`.ignore`/`.rgignore` (repo-lokalne)."""
    rules: list[IgnoreRule] = []
    for raw_line in text.split("\n"):
        line = _strip_trailing_spaces(raw_line.removesuffix("\r"))
        if not line or line.startswith("#"):
            continue
        negated = line.startswith("!")
        if negated:
            line = line[1:]
        dir_only = line.endswith("/") and not _is_escaped(line, len(line) - 1)
        if dir_only:
            line = line[:-1]
        if not line:
            continue
        anchored = line.startswith("/") or "/" in line
        rules.append(IgnoreRule(base, line.lstrip("/"), negated, dir_only, anchored))
    return tuple(rules)


def is_ignored(rel_parts: tuple[str, ...], is_dir: bool, rules: tuple[IgnoreRule, ...]) -> bool:
    ignored = False
    for rule in rules:
        if rule.dir_only and not is_dir:
            continue
        if len(rel_parts) < len(rule.base) or rel_parts[: len(rule.base)] != rule.base:
            continue
        sub_parts = rel_parts[len(rule.base) :]
        if not sub_parts:
            continue
        if rule.anchored:
            if _gitignore_path_matches(sub_parts, rule.pattern):
                ignored = not rule.negated
        elif _segment_matches(sub_parts[-1], rule.pattern):
            ignored = not rule.negated
    return ignored


def _strip_trailing_spaces(line: str) -> str:
    end = len(line)
    while end > 0 and line[end - 1] == " ":
        if _is_escaped(line, end - 1):
            break
        end -= 1
    return line[:end]


def _is_escaped(text: str, index: int) -> bool:
    backslashes = 0
    pos = index - 1
    while pos >= 0 and text[pos] == "\\":
        backslashes += 1
        pos -= 1
    return backslashes % 2 == 1


def _gitignore_path_matches(parts: tuple[str, ...], pattern: str) -> bool:
    pattern_parts = tuple(pattern.split("/"))
    reachable = [True] + [False] * len(parts)
    for pattern_index, pattern_part in enumerate(pattern_parts):
        nxt = [False] * (len(parts) + 1)
        if pattern_part == "**":
            if pattern_index == len(pattern_parts) - 1:
                seen = False
                for index in range(len(parts)):
                    seen = seen or reachable[index]
                    nxt[index + 1] = seen
            else:
                seen = False
                for index in range(len(parts) + 1):
                    seen = seen or reachable[index]
                    nxt[index] = seen
        else:
            for index in range(len(parts)):
                if reachable[index] and _segment_matches(parts[index], pattern_part):
                    nxt[index + 1] = True
        reachable = nxt
    return reachable[len(parts)]


def _segment_matches(segment: str, pattern: str) -> bool:
    return _segment_regex(pattern).fullmatch(segment) is not None


@cache
def _segment_regex(pattern: str) -> re.Pattern[str]:
    out: list[str] = []
    index = 0
    while index < len(pattern):
        char = pattern[index]
        if char == "\\" and index + 1 < len(pattern):
            out.append(re.escape(pattern[index + 1]))
            index += 2
        elif char == "*":
            out.append("[^/]*")
            index += 1
        elif char == "?":
            out.append("[^/]")
            index += 1
        elif char == "[":
            end = index + 1
            if end < len(pattern) and pattern[end] in "!^":
                end += 1
            if end < len(pattern) and pattern[end] == "]":
                end += 1
            while end < len(pattern) and pattern[end] != "]":
                end += 2 if pattern[end] == "\\" and end + 1 < len(pattern) else 1
            if end >= len(pattern):
                out.append(re.escape(char))
                index += 1
            else:
                out.append(f"[{_class_regex(pattern[index + 1 : end])}]")
                index = end + 1
        else:
            out.append(re.escape(char))
            index += 1
    return re.compile("".join(out))


def _class_regex(content: str) -> str:
    out: list[str] = []
    index = 0
    if content.startswith(("!", "^")):
        out.append("^")
        index = 1
    if index < len(content) and content[index] == "]":
        out.append(r"\]")
        index += 1
    while index < len(content):
        char = content[index]
        if char == "\\" and index + 1 < len(content):
            out.append(re.escape(content[index + 1]))
            index += 2
        elif char == "-":
            out.append("-")
            index += 1
        else:
            out.append(re.escape(char))
            index += 1
    return "".join(out)
