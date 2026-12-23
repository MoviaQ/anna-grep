import anna_grep


def test_version_matches_installed_metadata():
    assert anna_grep.__version__ == "0.1.0"
