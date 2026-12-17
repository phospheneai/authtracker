"""at.load_model, at.load_file and weights=False."""
import os
import sys
import textwrap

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


@pytest.fixture
def make_class(tmp_path, monkeypatch):
    """A network class in its own file (inside a package folder when asked), imported like a user's would be."""
    torch = pytest.importorskip("torch")
    made = []

    def _make(module="arch_for_load", package=None):
        folder = tmp_path / "src" / package if package else tmp_path / "src"
        folder.mkdir(parents=True, exist_ok=True)
        if package:
            (folder / "__init__.py").write_text("")
        (folder / f"{module}.py").write_text(textwrap.dedent("""
            import torch.nn as nn
            class Net(nn.Module):
                def __init__(self, hidden=4):
                    super().__init__()
                    self.a = nn.Linear(3, hidden)
                    self.b = nn.Linear(hidden, 2)
                def forward(self, x):
                    return self.b(self.a(x))
        """))
        monkeypatch.syspath_prepend(str(tmp_path / "src"))
        name = f"{package}.{module}" if package else module
        made.append(name.split(".")[0])
        __import__(name)
        return sys.modules[name].Net

    yield _make
    for name in [n for n in sys.modules if n.split(".")[0] in made]:
        del sys.modules[name]
    del torch


def two_versions(make_class):
    """Version 1 (production) and version 2 (staging) of 'churn'. Returns (nets, uris, input)."""
    import torch
    Net = make_class()
    nets, uris = [], []
    at.init("churn", "baseline")
    at.start("r")
    for seed in (1, 2):
        torch.manual_seed(seed)
        net = Net(hidden=8).eval()
        uris.append(at.log_model(net, flavor="bundle", init_args={"hidden": 8}, extras={"labels": ["a", "b"]}))
        version = at.register()
        at.promote("churn", version, "production" if seed == 1 else "staging")
        nets.append(net)
    at.finish()
    return nets, uris, torch.ones(1, 3)


def same(model, net, x):
    import torch
    return torch.allclose(model(x), net(x), atol=1e-6)


# ------------------------------------------------------------------ load_model
def test_load_model_by_label_number_and_address(s, make_class):
    (one, two), (first_uri, _), x = two_versions(make_class)
    assert same(at.load_model("churn"), one, x)                    # production is the default
    assert same(at.load_model("churn", "staging"), two, x)
    assert same(at.load_model("churn", 2), two, x)
    assert same(at.load_model("churn", 1), one, x)
    assert same(at.load_model(first_uri), one, x)                  # what log_model returned
    assert same(at.load_model("models:/churn@staging"), two, x)
    assert same(at.load_model("models:/churn/1"), one, x)
    assert same(at.load("churn"), one, x)                          # the earlier name still works


def test_loading_a_bundle_leaves_nothing_in_the_temp_folder(s, make_class, tmp_path, monkeypatch):
    import glob
    import tempfile
    mine = tmp_path / "scratch"
    mine.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(mine))
    (one, _), (first_uri, _), x = two_versions(make_class)
    for ref in ("churn", ("churn", 1), first_uri, "models:/churn/1"):
        model = at.load_model(*ref) if isinstance(ref, tuple) else at.load_model(ref)
        assert same(model, one, x)
    assert glob.glob(str(mine / "authtracker-*")) == []


def test_load_model_takes_a_model_that_was_never_registered(s, make_class):
    Net = make_class()
    at.init("churn", "baseline")
    at.start("r")
    net = Net().eval()
    uri = at.log_model(net, flavor="bundle")
    at.finish()
    import torch
    assert same(at.load_model(uri), net, torch.ones(1, 3))


def test_load_model_of_a_files_model_and_a_library_model(s, tmp_path):
    from sklearn.linear_model import LogisticRegression
    (tmp_path / "w.pth").write_text("weights")
    at.init("files", "e")
    at.start("r")
    uri = at.log_model(str(tmp_path / "w.pth"))
    at.promote("files", at.register(), "production")
    at.finish()
    for folder in (at.load_model("files"), at.load_model("files", 1), at.load_model(uri)):
        assert open(os.path.join(folder, "w.pth")).read() == "weights"

    clf = LogisticRegression().fit([[0], [1], [2], [3]], [0, 0, 1, 1])
    at.init("skl", "e")
    at.start("r")
    uri = at.log_model(clf, flavor="sklearn")
    at.promote("skl", at.register(), "production")
    at.finish()
    for loaded in (at.load_model("skl"), at.load_model("skl", 1), at.load_model(uri)):
        assert loaded.predict([[3]]).tolist() == [1]


# ------------------------------------------------------------------ weights=False
def fetched_files(monkeypatch, s):
    """Record every address the backend is asked to download."""
    if s.backend == "local":
        from authtracker.backends.local import LocalBackend as cls
    else:
        from authtracker.backends.mlflow_backend import MlflowBackend as cls
    seen = []
    original = cls.download

    def download(self, uri, folder):
        seen.append(uri)
        return original(self, uri, folder)

    monkeypatch.setattr(cls, "download", download)
    return seen


def test_without_weights_only_the_structure_is_downloaded(s, make_class, monkeypatch):
    (one, two), (first_uri, _), x = two_versions(make_class)
    seen = fetched_files(monkeypatch, s)
    for source in (("churn",), ("churn", 1), (first_uri,)):        # by label, by number, by address
        model = at.load_model(*source, weights=False)
        assert type(model).__name__ == "Net" and model.a.out_features == 8 and model.labels == ["a", "b"]
        assert not same(model, one, x), "the weights are random"
        model.load_state_dict(two.state_dict())                    # your own weights
        assert same(model, two, x)
    assert not any("weights.pth" in uri or "model.pkl" in uri for uri in seen), seen
    assert any(uri.endswith("bundle.json") for uri in seen)


def test_without_weights_works_for_a_factory_and_a_code_folder(s, make_class):
    import torch
    Net = make_class(module="net", package="loadpkg")
    at.init("churn", "baseline")
    at.start("r")
    uri = at.log_model(Net(hidden=6), flavor="bundle", code=os.path.dirname(sys.modules["loadpkg"].__file__),
                       init_args={"hidden": 6})
    at.finish()
    model = at.load_model(uri, weights=False)
    assert model.a.out_features == 6
    model.load_state_dict(Net(hidden=6).state_dict())


def test_without_weights_refuses_what_is_not_a_bundle(s, make_class, tmp_path):
    (tmp_path / "w.pth").write_text("x")
    at.init("files", "e")
    at.start("r")
    at.promote("files", (at.log_model(str(tmp_path / "w.pth")), at.register())[1], "production")
    at.finish()
    with pytest.raises(at.ValidationError, match="needs a PyTorch bundle"):
        at.load_model("files", weights=False)

    Net = make_class()
    at.init("pickled", "e")
    at.start("r")
    at.promote("pickled", (at.log_model(Net(), flavor="pickle", check=False), at.register())[1], "production")
    at.finish()
    with pytest.raises(at.ValidationError, match="cannot be used with a pickle"):
        at.load_model("pickled", weights=False)


# ------------------------------------------------------------------ load_file
def test_load_file_from_the_current_run_or_by_address(s, tmp_path):
    (tmp_path / "epoch2.pth").write_text("epoch 2")
    at.init("churn", "baseline")
    run = at.start("r")
    at.save(str(tmp_path / "epoch2.pth"))
    assert open(at.load_file("epoch2.pth")).read() == "epoch 2"
    assert at.load_file("epoch9.pth") is None                      # so one script serves first run and restart
    at.finish()
    path = at.load_file(f"runs:/{run.id}/epoch2.pth", str(tmp_path / "here"))     # no run open
    assert open(path).read() == "epoch 2" and path.startswith(str(tmp_path / "here"))
    with pytest.raises(at.AuthTrackerError, match="No active run"):
        at.load_file("epoch2.pth")
