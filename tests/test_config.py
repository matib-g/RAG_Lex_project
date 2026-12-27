from src.utils.config import PROJECT_ROOT, get_env, get_path_env


def test_values_are_cast(monkeypatch):
    monkeypatch.setenv("X_NUMBER", "1024")
    monkeypatch.setenv("X_FLAG", "true")
    assert get_env("X_NUMBER", 1, int) == 1024
    assert get_env("X_FLAG", False, bool) is True


def test_empty_value_means_default(monkeypatch):
    monkeypatch.setenv("X_NUMBER", "")
    assert get_env("X_NUMBER", 7, int) == 7


def test_relative_paths_start_at_project_root(monkeypatch):
    monkeypatch.setenv("X_DIR", "some/dir")
    assert get_path_env("X_DIR", "other") == PROJECT_ROOT / "some/dir"
