"""at.delete_version, at.log_model(name=...) and the hint when a run has no logged model."""
import os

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


def _weights(tmp_path, text="w"):
    path = tmp_path / "weights.txt"
    path.write_text(text)
    return str(path)


def _logged_model_ids(s):
    from mlflow import MlflowClient
    client = MlflowClient(s.tracking_uri)
    exp_ids = [e.experiment_id for e in client.search_experiments()]
    return {m.model_id: m.name for m in client.search_logged_models(experiment_ids=exp_ids)}


def _two_versions(tmp_path):
    at.init("m", "e")
    at.start("r")
    at.log_model(_weights(tmp_path, "one"))
    first = at.register()
    at.log_model(_weights(tmp_path, "two"))
    second = at.register()
    return at.current_run(), first, second


def test_a_deleted_version_is_gone_with_its_aliases_and_its_logged_model(s, tmp_path):
    run, first, second = _two_versions(tmp_path)
    at.promote("m", first, "staging")
    at.promote("m", second, "production")
    at.promote("m", first, "production")                                  # leaves previous-production on `second`
    before = _logged_model_ids(s) if s.backend == "mlflow" else None
    at.delete_version("m", second)
    with pytest.raises(at.BackendError):
        at.get_version("m", second)
    assert at.get_version("m", first)["version"] == first                 # the other version is untouched
    assert at.load_model("m", "staging")
    if s.backend == "mlflow":
        assert len(_logged_model_ids(s)) == len(before) - 1
    with pytest.raises(at.PromotionError):
        at.rollback("m")                                                  # previous-production went with the version


def test_a_version_number_is_not_reused(s, tmp_path):
    run, first, second = _two_versions(tmp_path)
    at.delete_version("m", second)
    at.log_model(_weights(tmp_path, "three"))
    assert at.register() == str(int(second) + 1)


def test_the_run_can_no_longer_register_a_model_that_was_deleted(s, tmp_path):
    at.init("m", "e")
    at.start("r")
    at.log_model(_weights(tmp_path))
    version = at.register()
    at.delete_version("m", version)
    with pytest.raises(at.ValidationError, match="no logged model"):
        at.register()


def test_a_version_an_alias_points_at_is_refused_unless_forced(s, tmp_path):
    _, first, second = _two_versions(tmp_path)
    at.promote("m", second, "production")
    with pytest.raises(at.ValidationError, match="production"):
        at.delete_version("m", second)
    assert at.get_version("m", second)["version"] == second              # still there
    at.delete_version("m", second, force=True)
    with pytest.raises(at.BackendError):
        at.get_version("m", second)
    assert at.get_version("m", first)


def test_a_logged_model_two_versions_share_survives_until_the_last_is_deleted(s, tmp_path):
    at.init("m", "e")
    at.start("r")
    at.log_model(_weights(tmp_path))
    one, two = at.register(), at.register()                              # both made from the same logged model
    at.delete_version("m", one)
    assert at.load_model("m", int(two))                                   # still loads
    at.delete_version("m", two)
    with pytest.raises(at.BackendError):
        at.get_version("m", two)


def test_bad_versions_are_refused(s, tmp_path):
    _two_versions(tmp_path)
    with pytest.raises(at.ValidationError, match="number"):
        at.delete_version("m", "production")
    with pytest.raises(at.BackendError):
        at.delete_version("m", 99)


# ------------------------------------------------------------------ name=
def test_log_model_takes_a_name(s, tmp_path):
    at.init("m", "e")
    at.start("r")
    at.log_model(_weights(tmp_path), name="memorybank-v1")
    version = at.register()
    assert at.load_model("m", int(version))
    if s.backend == "mlflow":
        assert set(_logged_model_ids(s).values()) == {"memorybank-v1"}


def test_the_default_name_is_still_model(s, tmp_path):
    at.init("m", "e")
    at.start("r")
    at.log_model(_weights(tmp_path))
    if s.backend == "mlflow":
        assert set(_logged_model_ids(s).values()) == {"model"}


def test_a_background_upload_keeps_the_name(s, tmp_path):
    at.init("m", "e")
    at.start("r")
    at.log_model(_weights(tmp_path), name="detector", background=True)
    at.finish()
    if s.backend == "mlflow":
        assert set(_logged_model_ids(s).values()) == {"detector"}


def test_a_library_model_and_a_bundle_take_a_name(s, tmp_path):
    torch = pytest.importorskip("torch")
    at.init("m", "e")
    at.start("r")
    net = torch.nn.Linear(2, 2)
    at.log_model(net, flavor="pickle", name="bundle-name")
    if s.backend == "mlflow":
        assert "bundle-name" in _logged_model_ids(s).values()
    if s.backend == "mlflow":
        pytest.importorskip("sklearn")
        from sklearn.linear_model import LinearRegression
        at.log_model(LinearRegression().fit([[0], [1]], [0, 1]), name="sk-name")
        assert "sk-name" in _logged_model_ids(s).values()


@pytest.mark.parametrize("bad", ["", "  ", 3])
def test_a_bad_name_is_refused(s, tmp_path, bad):
    at.init("m", "e")
    at.start("r")
    with pytest.raises(at.ValidationError, match="name"):
        at.log_model(_weights(tmp_path), name=bad)


# ------------------------------------------------------------------ the hint
def test_registering_the_experiment_run_says_where_the_model_is(s, tmp_path):
    experiment_run = at.init("m", "e")
    at.start("train")
    at.log_model(_weights(tmp_path))
    with pytest.raises(at.ValidationError) as error:
        at.register(experiment_run)
    text = str(error.value)
    assert "trial" in text and "at.register(trial)" in text and experiment_run.id in text


def test_a_run_with_no_model_at_all_keeps_a_plain_message(s):
    at.init("m", "e")
    trial = at.start("train")
    with pytest.raises(at.ValidationError) as error:
        at.register(trial)
    assert "no logged model" in str(error.value) and "trial" not in str(error.value)
