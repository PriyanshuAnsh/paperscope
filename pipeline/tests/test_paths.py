from paperscope.paths import data_dir


def test_data_dir_honours_env(tmp_path, monkeypatch):
    target = tmp_path / "data"
    monkeypatch.setenv("PAPERSCOPE_DATA", str(target))
    assert data_dir() == target
    assert target.is_dir()


def test_data_dir_defaults_to_home(tmp_path, monkeypatch):
    monkeypatch.delenv("PAPERSCOPE_DATA", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    assert data_dir() == tmp_path / "paperscope-data"
