import os
import shutil

import pytest


@pytest.fixture(autouse=True)
def _run_in_tmp_dir(tmp_path, monkeypatch):
    """MLflow writes artifacts to ./mlruns by default; keep that out of the project folder."""
    monkeypatch.chdir(tmp_path)


@pytest.fixture(autouse=True, scope="session")
def _skip_mlflow_requirements_inference():
    """MLflow works out a model's pip requirements by loading it in a subprocess: 7 to 11 seconds on EVERY
    `save(model)`, and most tests save one. No test needs the inferred list, so use MLflow's own defaults."""
    try:
        import mlflow.models
    except ImportError:                       # MLflow not installed: nothing to speed up
        yield
        return
    patch = pytest.MonkeyPatch()
    patch.setattr(mlflow.models, "infer_pip_requirements",
                  lambda model_uri, flavor, fallback=None, **kwargs: list(fallback or []))
    yield
    patch.undo()


@pytest.fixture(autouse=True, scope="session")
def _reuse_a_prepared_mlflow_database(tmp_path_factory):
    """A new SQLite store makes MLflow create every table and run its migrations, about a second each time, and
    nearly every MLflow test starts one. Prepare one database per worker and copy it for each new store."""
    try:
        from mlflow.store.model_registry.sqlalchemy_store import SqlAlchemyStore as RegistryStore
        from mlflow.store.tracking.sqlalchemy_store import SqlAlchemyStore as TrackingStore
    except ImportError:                       # MLflow not installed (or the light client): no database to prepare
        yield
        return
    folder = tmp_path_factory.mktemp("mlflow-template")
    template = folder / "template.db"
    TrackingStore(f"sqlite:///{template}", str(folder / "artifacts"))
    patch = pytest.MonkeyPatch()

    def copying(original):
        def __init__(self, db_uri, *args, **kwargs):
            if str(db_uri).startswith("sqlite:///"):
                path = str(db_uri)[len("sqlite:///"):]
                if path and not os.path.exists(path) and os.path.isdir(os.path.dirname(path) or "."):
                    shutil.copy(template, path)
            original(self, db_uri, *args, **kwargs)
        return __init__

    for store in (TrackingStore, RegistryStore):
        patch.setattr(store, "__init__", copying(store.__init__))
    yield
    patch.undo()


def pytest_collection_modifyitems(items):
    """Tests that start separate processes take seconds each with MLflow (every process imports it). Releases run
    their `local` variant and skip the MLflow one (`-m "not slow"`); plain `pytest` runs both."""
    for item in items:
        if item.get_closest_marker("spawns_process") and "[mlflow" in item.name:
            item.add_marker(pytest.mark.slow)
