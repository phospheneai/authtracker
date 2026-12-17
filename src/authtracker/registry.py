"""Versioning: register, promote (with gates), rollback, load, best_run."""
from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Union

from . import bundle, uploads
from .backends import Backend, get_backend
from .backends.base import TAG_LEVEL, TAG_MODEL_URI
from .errors import PromotionError, ValidationError
from .run import Run
from .settings import Settings, get_settings

RunRef = Union[Run, str, Dict[str, Any]]


def _ctx(settings: Optional[Settings], backend: Optional[Backend]):
    s = settings or get_settings()
    return s, backend or get_backend(s)


def _run_id(ref: RunRef) -> str:
    if isinstance(ref, Run):
        return ref.id
    if isinstance(ref, dict):
        return ref["run_id"]
    return ref


def best_run(model: str, experiment: str, metric: str, mode: str = "max",
             *, settings=None, backend=None) -> Optional[Dict[str, Any]]:
    """Best child run of `experiment` under `model` by `metric` (None if no runs)."""
    if mode not in ("max", "min"):
        raise ValueError("mode must be 'max' or 'min'")
    _, b = _ctx(settings, backend)
    runs = b.search_runs(model, {"model": model, "experiment": experiment, TAG_LEVEL: "run"},
                         metric, mode, 1)
    return runs[0] if runs else None


def register(run: Optional[RunRef] = None, name: Optional[str] = None, *,
             tags: Optional[Mapping[str, Any]] = None, settings=None, backend=None) -> str:
    """Create a new model version from the model logged in `run` (default: the current run).

    `tags` are stored on the version (values become text); read them back with `get_version`.
    """
    uploads.wait()
    _, b = _ctx(settings, backend)
    if run is None:
        from .simple import current_run
        run = current_run()
    info = b.get_run(_run_id(run))
    uri = info["tags"].get(TAG_MODEL_URI)
    if not uri:
        hint = ""
        if info["tags"].get(TAG_LEVEL) == "experiment":
            hint = (" A model logged between at.start(...) and at.finish() belongs to that trial, not to the "
                    "experiment run at.init returned: register the trial (at.register(trial), the run at.start "
                    "returned), or the run from at.best_run(...).")
        raise ValidationError(f"Run {info['run_id']} has no logged model; call at.log_model(...) first.{hint}")
    model = name or info["tags"]["model"]
    if tags:
        return b.register(info["run_id"], model, uri, {k: str(v) for k, v in tags.items()})
    return b.register(info["run_id"], model, uri)


def get_version(name: str, version: Union[str, int] = "production", *, settings=None, backend=None) -> Dict[str, Any]:
    """Describe one model version: {"name", "version", "run_id", "tags", "aliases"}.

    `version` is a number, or an alias such as "production" (the default), which is turned into its number.
    """
    _, b = _ctx(settings, backend)
    number = str(version)
    if not number.isdigit():
        found = b.get_alias(name, number)
        if found is None:
            raise ValidationError(f"Model {name!r} has no alias {number!r}")
        number = found
    return {"name": name, "version": number, **b.version_info(name, number)}


def _metric(b: Backend, name: str, version: str, metric: str) -> Optional[float]:
    return b.get_run(b.version_run_id(name, version))["metrics"].get(metric)


def _check_gate(s: Settings, b: Backend, name: str, version: str, to: str) -> None:
    if s.promote_metric is None:
        return
    value = _metric(b, name, version, s.promote_metric)
    if value is None:
        raise PromotionError(f"Version {version} has no metric {s.promote_metric!r}")
    if s.promote_min is not None and value < s.promote_min:
        raise PromotionError(
            f"{s.promote_metric}={value} is below the minimum {s.promote_min} for {to!r}")
    if s.promote_must_beat_prod:
        current = b.get_alias(name, to)
        if current is not None and current != version:
            cur_value = _metric(b, name, current, s.promote_metric)
            if cur_value is not None and value <= cur_value:
                raise PromotionError(
                    f"{s.promote_metric}={value} does not beat current {to!r} "
                    f"(v{current}: {cur_value})")


def delete_version(name: str, version: Union[str, int], *, force: bool = False, settings=None, backend=None) -> None:
    """Permanently delete one model version, and the logged model it was made from.

    The aliases that point at it go too, so a version that an alias such as `production` points at is refused unless
    `force=True`. A version number is never reused. The run that produced the model is kept.
    """
    uploads.wait()
    _, b = _ctx(settings, backend)
    number = str(version)
    if not number.isdigit():
        raise ValidationError(f"version must be a number (see at.get_version), not {version!r}")
    held = [a for a in b.version_info(name, number).get("aliases", []) if not a.startswith("previous-")]
    if held and not force:
        raise ValidationError(
            f"Version {number} of {name!r} is used by the alias {held}. Point the alias at another version with "
            "at.promote first, or pass force=True to delete it anyway.")
    b.delete_version(name, number)


def promote(name: str, version: Union[str, int], to: str, *, settings=None, backend=None) -> None:
    """Point alias `to` at `version`. Gated aliases must pass the configured checks."""
    s, b = _ctx(settings, backend)
    version = str(version)
    b.version_run_id(name, version)  # raises if it does not exist
    if to in s.gated_aliases:
        _check_gate(s, b, name, version, to)
    previous = b.get_alias(name, to)
    if previous is not None and previous != version:
        b.set_alias(name, previous, f"previous-{to}")
    b.set_alias(name, version, to)


def rollback(name: str, alias: str = "production", *, settings=None, backend=None) -> str:
    """Move `alias` back to the version it pointed at before the last promote."""
    _, b = _ctx(settings, backend)
    previous = b.get_alias(name, f"previous-{alias}")
    if previous is None:
        raise PromotionError(f"No previous version recorded for alias {alias!r}")
    current = b.get_alias(name, alias)
    b.set_alias(name, previous, alias)
    if current is not None:
        b.set_alias(name, current, f"previous-{alias}")
    return previous


def load_model(name: Union[str, "os.PathLike[str]"], alias: Union[str, int] = "production", *, weights: bool = True,
               device: str = "cpu", pickle: bool = False, settings=None, backend=None) -> Any:
    """Load a model, ready to use.

        load_model("churn")                 the version labelled "production"
        load_model("churn", "staging")      another label
        load_model("churn", 3)              a version number
        load_model(uri)                     what log_model returned, registered or not

    A PyTorch bundle comes back as the real torch.nn.Module (on `device`, in eval mode). A model that was stored as
    files (`log_model("weights.pth")`) comes back as the path of a new folder holding them: it is yours to use and
    delete. Any other model comes back as an MLflow model with predict().

    weights=False (bundles only) downloads everything except the weights and returns the network with RANDOM
    weights, ready for your own `load_state_dict`.
    """
    uploads.wait()
    _, b = _ctx(settings, backend)
    name = os.fspath(name)
    if name.startswith("models:/") and not name.startswith("models:/m-"):
        rest = name[len("models:/"):]
        name, _, label = rest.partition("@") if "@" in rest else rest.partition("/")
        alias = label if "@" in rest else int(label)

    is_address = name.startswith("models:/") or (os.sep in name and os.path.exists(name))
    if is_address or isinstance(alias, int):
        address = name if is_address else f"models:/{name}/{alias}"
        return _load_at(b, address, weights=weights, device=device, pickle=pickle)
    if not weights:
        return _load_at(b, f"models:/{name}@{alias}", weights=False, device=device, pickle=pickle)

    folder = b.download_bundle(name, alias)
    if folder is not None:
        try:
            return bundle.load_dir(folder, device=device, pickle=pickle)
        finally:
            shutil.rmtree(folder, ignore_errors=True)
    files = b.download_model_files(name, alias)
    if files is not None:
        return files
    return b.load(name, alias)


def _load_at(b: Backend, address: str, *, weights: bool, device: str, pickle: bool) -> Any:
    """Load the model at an address (or a local model folder), working out what it is from its files."""
    local = os.path.exists(address)
    if not weights:
        with tempfile.TemporaryDirectory(prefix="authtracker-skeleton-") as root:
            _fetch_without_weights(b, address, Path(root))
            return bundle.load_dir(root, device=device, pickle=pickle, weights=False)
    folder = None if local else tempfile.mkdtemp(prefix="authtracker-load-")
    path = address if local else b.download(address, folder)
    if os.path.isfile(os.path.join(path, bundle.MANIFEST)):
        try:
            return bundle.load_dir(path, device=device, pickle=pickle)
        finally:
            if folder:                      # only what we downloaded, never the caller's own folder, never the caller's own folder
                shutil.rmtree(folder, ignore_errors=True)
    if os.path.isfile(path) or os.path.isfile(os.path.join(path, "MLmodel")):
        return b.load_folder(path)
    return path


def _fetch_without_weights(b: Backend, address: str, root: Path) -> None:
    """Copy a bundle into `root`, file by file as its manifest lists them, leaving the weights behind."""
    def fetch(name: str) -> None:
        target = (root / name).resolve()
        if root.resolve() not in target.parents:
            raise ValidationError(f"The bundle lists a file outside itself: {name!r}")
        target.parent.mkdir(parents=True, exist_ok=True)
        if os.path.isdir(address):
            shutil.copy(Path(address) / name, target)
            return
        with tempfile.TemporaryDirectory() as staging:
            shutil.move(b.download(f"{address}/{name}", staging), target)

    try:
        fetch(bundle.MANIFEST)
    except Exception as e:
        raise ValidationError(
            f"weights=False needs a PyTorch bundle, and no {bundle.MANIFEST} could be read at {address} "
            f"({type(e).__name__}: {e})") from e
    for name in bundle.read_manifest(root).get("files", {}):
        if name not in bundle.WEIGHT_FILES:
            fetch(name)


def load(name: str, alias: str = "production", *, weights: bool = True, device: str = "cpu", pickle: bool = False,
         settings=None, backend=None) -> Any:
    """The earlier name of `load_model`; it does the same."""
    return load_model(name, alias, weights=weights, device=device, pickle=pickle, settings=settings, backend=backend)


def download(uri: str, folder: Union[None, str, "os.PathLike[str]"] = None, *, settings=None, backend=None) -> str:
    """Download by address and return the local path. No run needs to be open, so it works on another machine.

        download("runs:/<run_id>/latest_checkpoint.pth")    a file saved on a run
        download("models:/<name>@production")               the files of a model version (also models:/<name>/3)

    `folder` is where to put it (default: a new temporary folder).
    """
    if not uri.startswith(("runs:/", "models:/")):
        raise ValidationError(f"{uri!r} is not an address. Use runs:/<run_id>/<file> or models:/<name>@<alias>.")
    uploads.wait()
    _, b = _ctx(settings, backend)
    folder = os.fspath(folder) if folder is not None else tempfile.mkdtemp(prefix="authtracker-download-")
    os.makedirs(folder, exist_ok=True)
    return b.download(uri, folder)


def export_model(name: str, dest: Union[str, "os.PathLike[str]"], *, settings=None, backend=None) -> Dict[str, Any]:
    """Write model `name` (runs, files, model files, versions, aliases) into the empty folder `dest`.

    Returns a summary. Import the folder into another store with `import_model`. MLflow backend only.
    """
    _, b = _ctx(settings, backend)
    return b.export_model(name, os.fspath(dest))


def import_model(src: Union[str, "os.PathLike[str]"], name: Optional[str] = None, *,
                 settings=None, backend=None) -> Dict[str, Any]:
    """Read a folder written by `export_model` into the current store, as `name` (default: its own name).

    Refuses to add to a model that already has runs or versions. Run ids and version numbers are new;
    the result says how old versions map to new ones. MLflow backend only.
    """
    _, b = _ctx(settings, backend)
    return b.import_model(os.fspath(src), name)


def export_all(dest: Union[str, "os.PathLike[str]"], *, settings=None, backend=None) -> Dict[str, Any]:
    """`export_model` for every model that has runs, into one empty folder (one sub-folder per model).

    Returns {"path", "count", "models": {name: summary}}. Import it with `import_all`. MLflow backend only.
    """
    _, b = _ctx(settings, backend)
    return b.export_all(os.fspath(dest))


def import_all(src: Union[str, "os.PathLike[str]"], *, settings=None, backend=None) -> Dict[str, Any]:
    """Import every model of a folder written by `export_all`.

    A model that cannot be imported (for example it already exists here) is listed under "failed" and the
    others still go in. Returns {"imported": {name: summary}, "failed": {name: reason}, "count"}.
    """
    _, b = _ctx(settings, backend)
    return b.import_all(os.fspath(src))
