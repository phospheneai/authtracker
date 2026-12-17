"""The simple API: init -> start -> log -> save -> finish. No `with`, no run objects.

    at.init(model="fake-image", experiment="baseline", dataset_version="v1")   # level 2
    at.start("lr0.01", config={"lr": 0.01})                                    # level 3
    at.log({"loss": 0.4})
    at.log_model(model)
    at.finish()                                                                # optional

Level 1 (the model) is the MLflow experiment. Runs close themselves when the script ends;
if it ends with an unhandled exception they are marked FAILED with the traceback saved.
"""
from __future__ import annotations

import atexit
import json
import os
import shutil
import sys
from concurrent.futures import Future
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Union

from . import alerts as _alerts
from . import bundle, configfile, registry, retention, uploads
from . import dataset as dataset_module
from .errors import AuthTrackerError, ValidationError
from .run import Run
from .run import run as _open_experiment
from .settings import Settings, get_settings
from .watch import watch as _watch


class _State:
    def __init__(self, cm, parent: Run, resume: bool = False):
        self.parent_cm, self.parent = cm, parent
        self.resume = resume                 # the default for start(): continue earlier runs of the same name
        self.child_cm = None
        self.child: Optional[Run] = None
        self.count = 0                       # child runs started (for default names)
        self.steps: Dict[str, int] = {}      # run id -> last auto step


_state: Optional[_State] = None
_crash: Optional[tuple] = None   # (type, value, traceback) of an unhandled exception
_hooked = False


def _install_hooks() -> None:
    global _hooked
    if _hooked:
        return
    _hooked = True
    previous = sys.excepthook

    def hook(exc_type, exc, tb):
        global _crash
        _crash = (exc_type, exc, tb)
        previous(exc_type, exc, tb)

    sys.excepthook = hook
    atexit.register(finish)


def _need() -> _State:
    if _state is None:
        raise AuthTrackerError("No active run: call authtracker.init(model=..., experiment=...) first")
    return _state


def current_run() -> Run:
    """The run that log()/save() write to: the current child, else the experiment run."""
    s = _need()
    return s.child or s.parent


def _target(experiment: bool) -> Run:
    """Where log/save/set_tags write: the trial you are in by default, or the experiment itself."""
    return _need().parent if experiment else current_run()


def _continue_steps(s: _State, run: Run) -> None:
    """After a resume, the automatic step carries on from the last step already logged."""
    if run.resume_n:
        last = run._backend.last_step(run.id)
        if last is not None:
            s.steps[run.id] = last


def _close_child(s: _State, exc=(None, None, None)) -> None:
    if s.child_cm is not None:
        if not s.child.accepts_late_uploads:
            uploads.wait()
        cm, s.child_cm, s.child = s.child_cm, None, None
        cm.__exit__(*exc)


def init(model: Optional[str] = None, experiment: Optional[str] = None, *,
         config: Union[None, str, "os.PathLike[str]", Mapping[str, Any]] = None,
         dataset: Union[None, str, "os.PathLike[str]", Mapping[str, Any]] = None,
         dataset_version: Optional[str] = None, owner: Optional[str] = None,
         tags: Optional[Mapping[str, str]] = None, save_code: Optional[bool] = None,
         image: Optional[str] = None, system_metrics: Optional[bool] = None,
         resume: bool = False, settings: Optional[Settings] = None) -> Run:
    """Open the experiment run for `model`. Closes any run that is still open.

    config   a training YAML file (its path), or a dict of parameters. A YAML file is saved with the
             run, its settings are logged as parameters, and an optional `authtracker:` block in it
             can set model, experiment, dataset, tags and owner. Arguments given here win over it.
    dataset  the data this run uses: a path, or {"name", "version", "path", "hash"}. A fingerprint
             (hash) of it is stored with the run.
    save_code  store the uncommitted changes and your script with the run. Default True: pass
             save_code=False to keep them out (for example when the code holds secrets).
    image    the container image this runs in, ideally pinned with its digest:
             image="registry/app@sha256:...". Recorded with the run; a tag alone gets a warning.
    system_metrics  record CPU, memory and GPU use. Default True: pass system_metrics=False to switch it off
             (for example on the ranks of a multi-GPU job that are not tracking).
    resume   continue the latest earlier experiment run of this model and experiment (yours), if there is one,
             and the runs you start() in it with the same names.
    """
    global _state
    finish()
    params: Dict[str, Any] = {}
    block: Dict[str, Any] = {}
    config_path: Optional[str] = None
    if isinstance(config, (str, os.PathLike)):
        params, block, config_path = configfile.load(config)
    elif config:
        params = configfile.flat_params(config)

    model = model or block.get("model")
    experiment = experiment or block.get("experiment")
    if not model or not experiment:
        raise ValidationError(
            "model and experiment are required: pass them to init(...), or set them in the "
            "'authtracker:' block of the config file")

    spec = dataset if dataset is not None else block.get("dataset")
    record = dataset_module.describe(spec) if spec is not None else None
    version = dataset_version or block.get("dataset_version") or (record or {}).get("version")
    all_tags: Dict[str, str] = {**(block.get("tags") or {}), **(tags or {}),
                                **(dataset_module.as_tags(record) if record else {})}

    cm = _open_experiment(model, experiment, owner=owner or block.get("owner"),
                          dataset_version=version, tags=all_tags, save_code=save_code,
                          image=image, system_metrics=system_metrics, resume=resume, params=params, settings=settings)
    parent = cm.__enter__()
    _state = _State(cm, parent, resume)
    _install_hooks()
    _continue_steps(_state, parent)
    if config_path:                                            # the YAML itself, under its own name
        with open(config_path, encoding="utf-8") as f:
            parent.log_text(f.read(), parent._named(os.path.basename(config_path)))
    if record:
        parent.log_text(json.dumps(record, indent=2), parent._named("dataset.json"))
    return parent


def start(name: Optional[str] = None, config: Optional[Mapping[str, Any]] = None) -> Run:
    """Start a run (one trial) inside the experiment. Closes the previous run.

    After `init(..., resume=True)`, an earlier run with the same name is continued instead of starting a new one.
    """
    s = _need()
    _close_child(s)
    s.count += 1
    cm = s.parent.child(name or f"run-{s.count}", params=config, resume=s.resume)
    s.child = cm.__enter__()
    s.child_cm = cm
    _continue_steps(s, s.child)
    return s.child


def log(metrics: Mapping[str, float], step: Optional[int] = None, *, experiment: bool = False) -> None:
    """Log metrics to the current run. `step` counts up by itself unless you pass it.

    experiment=True logs to the experiment itself instead of the trial, for a result about the whole experiment
    (for example `at.log({"best_lr": 0.01}, experiment=True)` after comparing the trials).
    Metric names are checked against AUTHTRACKER_METRIC_NAMES when that is set.
    """
    s = _need()
    r = _target(experiment)
    r.check_metric_names(metrics)
    if step is None:
        step = s.steps.get(r.id, -1) + 1
    s.steps[r.id] = step
    r.log_metrics(metrics, step)


def restore(name: str, folder: Optional[str] = None) -> Optional[str]:
    """Download the file `name` that this run saved earlier (a checkpoint, say) and return its path.

    Returns None if the run has no such file, so one script serves both the first run and every restart:

        path = at.restore("ckpt.pt")
        start = torch.load(path)["epoch"] + 1 if path else 0
    """
    uploads.wait()
    return current_run().restore(name, folder)


def load_file(name: str, folder: Optional[str] = None) -> Optional[str]:
    """Get a saved file and return its local path.

        load_file("epoch2.pth")                    a file your current run saved earlier (None if it has none)
        load_file("runs:/<run_id>/epoch2.pth")     a file from any run, on any machine, with no run open
        load_file("models:/churn@production")      the files of a model version

    `folder` is where to put it (default: a new temporary folder). Models are loaded with `load_model`.
    """
    if name.startswith(("runs:/", "models:/")):
        return registry.download(name, folder)
    return restore(name, folder)


def watch(model: Any, every: int = 100) -> Any:
    """Log the gradient size of every layer of a PyTorch `model`, every `every` training steps.

    Call it once, after init() and before training. It logs `grad_norm/<layer>` and `grad_norm/total`
    (a step is one training forward pass). Returns a function that stops watching.
    """
    return _watch(model, every, current_run)


def alert(title: str, text: str = "", level: str = "warn") -> bool:
    """Send a message to the alert webhook (AUTHTRACKER_ALERT_WEBHOOK), for example when the loss turns NaN.

    level is "info", "warn" or "error": it labels the message. It is sent only if "custom" is among the events chosen
    in AUTHTRACKER_ALERT_ON (it is by default). The model, experiment and run are added when a run is open. Raises ValueError for a level that is not info, warn or error (a typo). Returns True if the webhook took it, and False
    when no webhook is set, "custom" is not chosen, or it could not be reached: it never raises, so it is safe inside a training loop.
    """
    fields = _alerts.run_fields(_state.parent.tags, current_run().id) if _state is not None else {}
    return _alerts.send(get_settings(), _alerts.Alert(_alerts.CUSTOM, title, text, level, fields))


def set_tags(tags: Mapping[str, Any], *, experiment: bool = False) -> None:
    """Add tags to the current run, or to the experiment itself with experiment=True."""
    _target(experiment).set_tags(tags)


def log_model(model: Any, *, experiment: bool = False, background: bool = False, name: str = "model",
              **kwargs: Any) -> Union[str, "Future[Optional[str]]"]:
    """Save a model so it can be versioned: register it, give it an alias, load it by alias. Returns its URI.
    The model is stored in MLflow's model section and linked to the run, so the run shows what it produced.

    * a model object  -> saved with its library's MLflow flavor (sklearn, PyTorch, XGBoost, ...), or as a PyTorch
                         bundle with `flavor="bundle"`; other keyword arguments go to the saver
    * a file or folder -> stored as files, with no loader: `at.load(...)` gives back a folder with them

    It goes to the trial you are in. With experiment=True it goes to the experiment itself (register it with
    `at.register(experiment_run)`, the run `at.init` returned). A model object saved with a library flavor can only
    go to the experiment before the first `at.start`; a bundle, a pickle, a file or a folder can go at any time.

    background=True snapshots the model now and uploads it in the background (files, folders, bundles and pickles
    only). It returns a Future of the URI; `register`, `load` and `finish` wait for it.

    `name` is what the model is called in the MLflow UI (default "model"), for example name="detector".
    """
    if not isinstance(name, str) or not name.strip():
        raise ValidationError("name must be a non-empty string, for example name='detector'")
    r = _target(experiment)
    is_bundle = kwargs.get("flavor") in (bundle.FLAVOR, bundle.PICKLE_FLAVOR)
    if isinstance(model, (str, os.PathLike)):
        if kwargs:
            raise ValidationError(f"{sorted(kwargs)} only apply to a model object, not to a file or folder")
        if background:
            return _log_files_model_later(r, os.fspath(model), name)
        uploads.wait()
        return r.log_model_files(model, name=name)
    if background:
        if not is_bundle:
            raise ValidationError(
                "background=True works for files, folders and PyTorch bundles: use flavor='bundle' (or 'pickle'), "
                "or torch.save the model and pass the file.")
        flavor = kwargs.pop("flavor")
        return _upload_later(r, uploads.BUNDLE, ["model"],
                             lambda data: r.build_bundle(model, str(data), flavor, **kwargs), model_name=name)
    if experiment and _state is not None and _state.child is not None and not is_bundle:
        raise ValidationError(
            "A model saved with a library flavor can only be logged on the innermost run, so it cannot go to the "
            "experiment while a trial is open. Use flavor='bundle', log it before at.start(), or log it on the trial.")
    uploads.wait()
    return r.log_model(model, name=name, **kwargs)


def _log_files_model_later(run: Run, path: str, name: str = "model") -> "Future[Optional[str]]":
    run.check_model_path(path)

    def snapshot(data: Path) -> None:
        if os.path.isdir(path):
            shutil.copytree(path, data, dirs_exist_ok=True)
        else:
            shutil.copy(path, data)

    return _upload_later(run, uploads.FILES_MODEL, ["model"], snapshot, model_name=name)


def _upload_later(run: Run, kind: str, names: list, snapshot: Callable[[Path], None],
                  keep_last: Optional[int] = None, model_name: str = "model") -> Future:
    """Copy what is to be uploaded with `snapshot(folder)` now, and upload it in the background."""
    job = uploads.Job(run.settings.queue_dir)
    try:
        snapshot(job.data)
    except BaseException:
        job.discard()
        raise
    return uploads.submit(job, run, uploads.Spec(run.id, run.resume_n, kind, names, keep_last, model_name))


def save(obj: Any, name: Optional[str] = None, *, experiment: bool = False, background: bool = False,
         keep_last: Optional[int] = None) -> Optional["Future[None]"]:
    """Save files to the current run (the trial you started with `start`) as artifacts. It does not take models.

    * a file path           -> artifact
    * a folder path         -> every file in it
    * a list of file paths  -> all of them
    * text (with name=...)  -> a text artifact such as a training log

    A model is saved with `log_model`, which puts it in MLflow's model section with a link to the run and lets you
    register, promote and load it. A weights file saved here is just a file; to version it, use `log_model(path)`.
    experiment=True saves on the experiment itself instead of the trial, for things every run of the experiment uses
    (a vocabulary, a label map, a dataset report). Names must be unique among the files kept on one experiment.

    background=True copies the files now and uploads the copies in the background, so training can go on (and
    overwrite the originals). Uploads happen in order, `finish` waits for them, and it returns a Future.
    keep_last=3 with a numbered file name ("epoch7.pth") then deletes older ones (epoch4.pth and before).
    """
    run = _target(experiment)
    is_path = isinstance(obj, (str, os.PathLike)) and os.path.exists(obj)
    if keep_last is not None:
        if keep_last < 1 or not (is_path and os.path.isfile(obj)):
            raise ValidationError("keep_last takes a number of 1 or more, and one numbered file such as 'epoch7.pth'")
        retention.series(os.path.basename(os.fspath(obj)))           # refuse a name without a number before uploading

    if is_path:
        path = os.fspath(obj)
        files = run.bundle_files(path) if os.path.isdir(path) else [path]
    elif isinstance(obj, (list, tuple)) and obj and all(isinstance(x, (str, os.PathLike)) and os.path.exists(x)
                                                        for x in obj):
        files = run.bundle_files([os.fspath(x) for x in obj])
    elif isinstance(obj, str):
        if name is None:
            raise ValidationError(
                f"{obj!r} is not an existing file or folder. To save text, pass a file name: "
                "save(text, name='train.log')")
        files = None
    else:
        raise ValidationError(
            f"at.save stores files, folders and text, not a {type(obj).__name__}. "
            "To save a model, use at.log_model(model).")

    names = [os.path.basename(name)] if files is None else [os.path.basename(f) for f in files]
    if background:
        def snapshot(data: Path) -> None:
            if files is None:
                (data / names[0]).write_text(obj)
            else:
                for file in files:
                    shutil.copy(file, data)

        return _upload_later(run, uploads.FILES, names, snapshot, keep_last)

    if uploads.is_pending(run.id, names):                              # never let an older copy land on top
        uploads.wait()
    if files is None:
        run.log_text(obj, name)
    else:
        _upload(run, files, keep_last)
    uploads.supersede(run.id, names)
    return None


def _upload(run: Run, files: list, keep_last: Optional[int]) -> None:
    for file in files:
        run.log_artifact(file)
    if keep_last is not None:
        retention.prune(run, os.path.basename(files[0]), keep_last)


def finish() -> None:
    """Wait for background uploads, then close the open runs. Optional: this also happens when the script ends."""
    global _state
    uploads.wait()
    s, _state = _state, None
    if s is None:
        return
    exc = _crash or (None, None, None)
    try:
        _close_child(s, exc)
    finally:
        s.parent_cm.__exit__(*exc)
