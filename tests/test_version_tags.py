"""Tags on a registered version, at.get_version, and non-text run tags."""
import pytest

import authtracker as at
from authtracker.settings import Settings


@pytest.fixture(params=["local", "mlflow"])
def s(request, tmp_path):
    if request.param == "mlflow":
        pytest.importorskip("mlflow")
        uri = f"sqlite:///{tmp_path}/m.db"
    else:
        uri = str(tmp_path / "store")
    at.finish()
    settings = Settings(backend=request.param, tracking_uri=uri, owner="t", capture_env=False, capture_logs=False,
                        system_metrics=False, save_code=False, queue_dir=str(tmp_path / "q"), retry_wait=0.0)
    at.configure(settings)
    yield settings
    at.finish()
    at.configure(None)


def _log_and_register(tmp_path, **kw):
    f = tmp_path / "weights.txt"
    f.write_text("w")
    at.init("m", "e")
    at.start("r")
    at.log_model(str(f))
    return at.register(**kw)


def test_tags_round_trip_by_number_and_alias(s, tmp_path):
    v = _log_and_register(tmp_path, tags={"backbone_uri": "models:/b/1", "epochs": 7})
    at.promote("m", v, "production")
    for ref in (v, int(v), "production"):
        info = at.get_version("m", ref)
        assert info["version"] == v and info["name"] == "m"
        assert info["tags"] == {"backbone_uri": "models:/b/1", "epochs": "7"}
        assert info["run_id"]


def test_version_without_tags_and_unknown_alias(s, tmp_path):
    v = _log_and_register(tmp_path)
    assert at.get_version("m", v)["tags"] == {}
    with pytest.raises(at.ValidationError):
        at.get_version("m", "nope")
    with pytest.raises(at.BackendError):
        at.get_version("m", 99)


def test_numeric_run_tags_are_stored_as_text(s):
    at.init("m", "e", tags={"layers": 12, "ratio": 0.5})
    run = at.current_run()
    assert run.tags["layers"] == "12"
