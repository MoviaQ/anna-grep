"""Testy parsera diffów na ręcznie napisanych patchach.

Każdy test opisuje jeden przypadek z planu etapu 1. Numery linii zawsze dotyczą
starej strony patcha (wersji `base_commit`), bo tę wersję przeszukuje model.
"""

from anna_grep.harness.diff import Insertion, parse_patch


def _one(patch: str):
    files = parse_patch(patch)
    assert len(files) == 1
    return files[0]


def test_changed_line_is_reported_on_old_side():
    patch = (
        "diff --git a/m.py b/m.py\n"
        "--- a/m.py\n"
        "+++ b/m.py\n"
        "@@ -1,3 +1,3 @@\n"
        " def f():\n"
        "-    return 1\n"
        "+    return 2\n"
        " \n"
    )
    f = _one(patch)
    assert f.status == "modified"
    assert f.old_path == "m.py"
    assert f.changed_lines == (2,)
    assert f.insertions == ()


def test_pure_addition_in_the_middle_is_one_insertion():
    patch = (
        "diff --git a/m.py b/m.py\n"
        "--- a/m.py\n"
        "+++ b/m.py\n"
        "@@ -1,2 +1,4 @@\n"
        " a = 1\n"
        "+b = 2\n"
        "+b2 = 2\n"
        " c = 3\n"
    )
    f = _one(patch)
    assert f.changed_lines == ()
    # Dwie dopisane linie pod rząd to jedno miejsce wstawienia (D-025): przed starą linią 2.
    assert f.insertions == (Insertion(insert_before=2),)


def test_addition_at_start_of_file():
    patch = "diff --git a/m.py b/m.py\n--- a/m.py\n+++ b/m.py\n@@ -1 +1,2 @@\n+import os\n a = 1\n"
    assert _one(patch).insertions == (Insertion(insert_before=1),)


def test_addition_at_end_of_file():
    patch = "diff --git a/m.py b/m.py\n--- a/m.py\n+++ b/m.py\n@@ -2 +2,2 @@\n last = 1\n+new = 2\n"
    # Wstawienie za ostatnią linią (2) = przed nieistniejącą linią 3.
    assert _one(patch).insertions == (Insertion(insert_before=3),)


def test_zero_context_addition_uses_git_convention():
    # Przy `-U0` nagłówek "-5,0" oznacza wstawienie ZA linią 5, czyli przed linią 6.
    patch = "diff --git a/m.py b/m.py\n--- a/m.py\n+++ b/m.py\n@@ -5,0 +6 @@\n+x = 1\n"
    assert _one(patch).insertions == (Insertion(insert_before=6),)


def test_deletion_marks_removed_lines():
    patch = (
        "diff --git a/m.py b/m.py\n"
        "--- a/m.py\n"
        "+++ b/m.py\n"
        "@@ -1,4 +1,2 @@\n"
        " a = 1\n"
        "-b = 2\n"
        "-c = 3\n"
        " d = 4\n"
    )
    f = _one(patch)
    assert f.changed_lines == (2, 3)
    assert f.insertions == ()


def test_mixed_hunk_replacement_is_not_an_insertion():
    # Blok "-b +B +B2" to zamiana (liczy się usunięta linia 2), a osobne "+d" to dopisanie.
    patch = (
        "diff --git a/m.py b/m.py\n"
        "--- a/m.py\n"
        "+++ b/m.py\n"
        "@@ -1,4 +1,6 @@\n"
        " a\n"
        "-b\n"
        "+B\n"
        "+B2\n"
        " c\n"
        "+d\n"
        " e\n"
    )
    f = _one(patch)
    assert f.changed_lines == (2,)
    assert f.insertions == (Insertion(insert_before=4),)


def test_several_hunks_in_one_file():
    patch = (
        "diff --git a/m.py b/m.py\n"
        "--- a/m.py\n"
        "+++ b/m.py\n"
        "@@ -2,3 +2,3 @@\n"
        " a\n"
        "-b\n"
        "+B\n"
        " c\n"
        "@@ -20,2 +20,3 @@\n"
        " x\n"
        "+y\n"
        " z\n"
    )
    f = _one(patch)
    assert f.changed_lines == (3,)
    assert f.insertions == (Insertion(insert_before=21),)


def test_no_newline_marker_is_ignored():
    patch = (
        "diff --git a/m.py b/m.py\n"
        "--- a/m.py\n"
        "+++ b/m.py\n"
        "@@ -1,2 +1,2 @@\n"
        " def g():\n"
        "-    return 2\n"
        "\\ No newline at end of file\n"
        "+    return 3\n"
        "\\ No newline at end of file\n"
    )
    f = _one(patch)
    assert f.changed_lines == (2,)
    assert f.insertions == ()


def test_rename_keeps_old_path_for_search():
    patch = (
        "diff --git a/old.py b/new.py\n"
        "similarity index 95%\n"
        "rename from old.py\n"
        "rename to new.py\n"
        "--- a/old.py\n"
        "+++ b/new.py\n"
        "@@ -4,3 +4,3 @@\n"
        " x_4 = 1\n"
        "-x_5 = 1\n"
        "+x_5 = 2\n"
        " x_6 = 1\n"
    )
    f = _one(patch)
    assert f.status == "renamed"
    assert (f.old_path, f.new_path) == ("old.py", "new.py")
    assert f.changed_lines == (5,)


def test_new_and_deleted_files():
    patch = (
        "diff --git a/new.py b/new.py\n"
        "new file mode 100644\n"
        "--- /dev/null\n"
        "+++ b/new.py\n"
        "@@ -0,0 +1 @@\n"
        "+x = 2\n"
        "diff --git a/old.py b/old.py\n"
        "deleted file mode 100644\n"
        "--- a/old.py\n"
        "+++ /dev/null\n"
        "@@ -1,2 +0,0 @@\n"
        "-x = 1\n"
        "-y = 1\n"
    )
    added, deleted = parse_patch(patch)
    assert added.status == "added"
    assert added.old_path is None
    assert added.new_path == "new.py"
    assert deleted.status == "deleted"
    assert deleted.old_path == "old.py"
    assert deleted.changed_lines == (1, 2)


def test_status_comes_from_dev_null_headers_not_hunk_shape():
    # Istniejący pusty plik, który dostaje treść, to zmiana, a nie nowy plik.
    filled = "diff --git a/e.py b/e.py\n--- a/e.py\n+++ b/e.py\n@@ -0,0 +1,2 @@\n+a\n+b\n"
    # Plik opróżniony, ale nieusunięty: zmienione linie zostają we wzorcu.
    emptied = "diff --git a/e.py b/e.py\n--- a/e.py\n+++ b/e.py\n@@ -1,2 +0,0 @@\n-a\n-b\n"
    f = _one(filled)
    assert f.status == "modified"
    assert f.insertions == (Insertion(insert_before=1),)
    g = _one(emptied)
    assert g.status == "modified"
    assert g.changed_lines == (1, 2)
