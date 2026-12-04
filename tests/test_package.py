import anna_grep


def test_version_matches_installed_metadata():
    # Sprawdza, że pakiet jest zainstalowany przez `uv sync`, a nie tylko leży na dysku.
    assert anna_grep.__version__ == "0.0.0"
