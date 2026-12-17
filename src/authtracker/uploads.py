"""Background uploads for `at.save(..., background=True)` and `at.log_model(..., background=True)`.

The caller snapshots the files into a job folder (training is free to overwrite the originals), then one worker
thread uploads the jobs in the order they were asked for. Each job is recorded on disk, so an upload cut short by
`kill -9` or an out-of-memory kill is finished later: when the run is resumed, or by `authtracker sync`.

    <queue>/staging/<process>/owner.lock        held while that process is alive
    <queue>/staging/<process>/<job>/job.json    what to upload, written once the snapshot is complete
    <queue>/staging/<process>/<job>/data/       the snapshot
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import queue
import shutil
import threading
import time
import uuid
from collections import Counter
from concurrent.futures import Future
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from . import retention

try:
    import fcntl

    def _lock_file(handle) -> None:                 # raises OSError when another open file holds the lock
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
except ImportError:                                 # Windows
    import msvcrt

    def _lock_file(handle) -> None:
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)

log = logging.getLogger("authtracker")

FILES, FILES_MODEL, BUNDLE = "files", "files_model", "bundle"


@dataclass
class Spec:
    """What a job uploads. `part` is how often the run had been resumed when the snapshot was taken."""
    run_id: str
    part: int
    kind: str                                       # FILES, FILES_MODEL or BUNDLE
    names: List[str]
    keep_last: Optional[int] = None
    model_name: str = "model"                       # what a model job is called in the UI


def upload(run: Any, spec: Spec, data: Path) -> Optional[str]:
    """Send one snapshot to `run`. Returns the model URI for a model job."""
    if spec.kind != FILES:
        return run.upload_model(str(data), files=spec.kind == FILES_MODEL, name=spec.model_name)
    for name in spec.names:
        run.log_artifact(str(data / name))
    if spec.keep_last is not None:
        retention.prune(run, spec.names[0], spec.keep_last)
    return None


def saved_tag(name: str) -> str:
    """The tag a resumed run carries for a file it saved: its value is the part that saved it last."""
    return "resume.saved." + hashlib.sha1(name.encode()).hexdigest()[:12]


def _root(queue_dir: Optional[str]) -> Path:
    return Path(queue_dir or Path.home() / ".authtracker" / "queue").expanduser()


# ------------------------------------------------------------------ this process's uploads
_jobs: "queue.Queue[tuple]" = queue.Queue()
_pending: Counter = Counter()                       # (run id, file name) still waiting to be uploaded
_lock = threading.RLock()
_worker: Optional[threading.Thread] = None
_sessions: Dict[Path, Tuple[Any, int]] = {}         # our session folder -> (held lock file, unfinished jobs)
_token = uuid.uuid4().hex
_failed: Dict[Tuple[str, str], Path] = {}           # (run id, file name) -> our job folder whose upload failed


def supersede(run_id: str, names: List[str]) -> None:
    """A newer copy of these files is on the run: throw away older copies that failed to upload."""
    with _lock:
        for name in names:
            folder = _failed.pop((run_id, name), None)
            if folder is not None:
                shutil.rmtree(folder, ignore_errors=True)


class Job:
    """One snapshot being prepared. Copy the files into `data`, then `submit` or `discard` it."""

    def __init__(self, queue_dir: Optional[str]):
        self.session = _root(queue_dir) / "staging" / f"{os.getpid()}-{_token}"
        self.folder = self.session / f"{time.time_ns():020d}"
        self.data = self.folder / "data"
        with _lock:
            if self.session not in _sessions:
                self.session.mkdir(parents=True, exist_ok=True)
                handle = open(self.session / "owner.lock", "w")
                _lock_file(handle)
                _sessions[self.session] = (handle, 0)
            handle, count = _sessions[self.session]
            _sessions[self.session] = (handle, count + 1)
            self.data.mkdir(parents=True)

    def discard(self) -> None:
        shutil.rmtree(self.folder, ignore_errors=True)
        self.release()

    def release(self) -> None:
        with _lock:
            handle, count = _sessions[self.session]
            _sessions[self.session] = (handle, count - 1)
            if count == 1 and not any(p.is_dir() for p in self.session.iterdir()):
                del _sessions[self.session]
                handle.close()
                shutil.rmtree(self.session, ignore_errors=True)


def submit(job: Job, run: Any, spec: Spec) -> Future:
    """Upload `job` later, to `run`."""
    global _worker
    record = job.folder / "job.json"
    record.with_suffix(".tmp").write_text(json.dumps(asdict(spec)))
    record.with_suffix(".tmp").replace(record)      # all or nothing: a half written record is never read
    future: Future = Future()
    with _lock:
        _pending.update((spec.run_id, name) for name in spec.names)
        if _worker is None or not _worker.is_alive():
            _worker = threading.Thread(target=_work, name="authtracker-upload", daemon=True)
            _worker.start()
    _jobs.put((job, run, spec, future))
    return future


def is_pending(run_id: str, names: List[str]) -> bool:
    with _lock:
        return any(_pending[(run_id, name)] for name in names)


def wait() -> None:
    """Block until every background upload has finished (or failed)."""
    if _worker is not None and _worker is not threading.current_thread():
        _jobs.join()


def _work() -> None:
    while True:
        job, run, spec, future = _jobs.get()
        try:
            future.set_result(upload(run, spec, job.data))
            shutil.rmtree(job.folder, ignore_errors=True)
            supersede(spec.run_id, spec.names)
        except BaseException as e:                  # reported, never raised into the training loop
            log.warning("Background upload of %s failed (%s: %s). A copy is kept in %s; `authtracker sync` "
                        "retries it after this process has ended.",
                        ", ".join(spec.names), type(e).__name__, e, job.data)
            with _lock:
                supersede(spec.run_id, spec.names)
                _failed.update({(spec.run_id, name): job.folder for name in spec.names})
            future.set_exception(e)
        finally:
            with _lock:
                _pending.subtract((spec.run_id, name) for name in spec.names)
            job.release()
            _jobs.task_done()


# ------------------------------------------------------------------ uploads left by dead processes
@dataclass
class Recovery:
    uploaded: int = 0
    failed: int = 0
    outdated: int = 0


def recover(queue_dir: Optional[str], run_for: Callable[[Spec], Optional[Any]],
            saved_part: Callable[[Spec], int]) -> Recovery:
    """Finish the uploads of processes that died, oldest first. Nothing on the server is deleted (`keep_last` is left
    to the next save).

    `run_for(spec)` gives the run to upload to, or None to leave that job for another time. `saved_part(spec)` is the
    latest part of that run that saved one of these files (0 if none since it was first run). A snapshot older than
    that is not uploaded, because the run holds a newer file: it is moved to <queue>/failed instead.
    """
    result = Recovery()
    root = _root(queue_dir)
    staging = root / "staging"
    if not staging.is_dir():
        return result
    jobs: List[Path] = []
    held = []
    for session in staging.iterdir():
        with _lock:
            if session in _sessions or not session.is_dir():
                continue
        handle = open(session / "owner.lock", "a")
        try:
            _lock_file(handle)
        except OSError:
            handle.close()                          # its process is still running
            continue
        held.append((session, handle))
        jobs += [p for p in session.iterdir() if p.is_dir()]
    try:
        # decide about every job before uploading any: an upload itself changes what the run has saved
        checked = [_check_job(folder, root, run_for, saved_part, result)
                   for folder in sorted(jobs, key=lambda p: p.name)]
        for folder, run, spec in filter(None, checked):
            try:
                upload(run, spec, folder / "data")
            except Exception as e:
                _report(folder, e, result)
                continue
            shutil.rmtree(folder, ignore_errors=True)
            log.info("Uploaded %s left by an earlier process", ", ".join(spec.names))
            result.uploaded += 1
    finally:
        for session, handle in held:
            handle.close()
            if not any(p.is_dir() for p in session.iterdir()):
                shutil.rmtree(session, ignore_errors=True)
    return result


def _check_job(folder: Path, root: Path, run_for, saved_part, result: Recovery) -> Optional[tuple]:
    """(folder, run, spec) if this leftover should be uploaded now, else None."""
    record = folder / "job.json"
    if not record.is_file():
        shutil.rmtree(folder, ignore_errors=True)   # killed while copying: the snapshot is incomplete
        return None
    try:
        spec = Spec(**json.loads(record.read_text()))
        spec.keep_last = None
        run = run_for(spec)
        if run is None:
            return None
        if spec.part < saved_part(spec):
            kept = root / "failed" / f"upload-{folder.name}"
            kept.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(folder), str(kept))
            log.warning("Not uploading an old copy of %s: a newer one was saved after the run was resumed. "
                        "The old copy is in %s", ", ".join(spec.names), kept)
            result.outdated += 1
            return None
    except Exception as e:
        _report(folder, e, result)
        return None
    return folder, run, spec


def _report(folder: Path, error: Exception, result: Recovery) -> None:
    log.warning("Could not upload the files kept in %s (%s: %s)", folder, type(error).__name__, error)
    result.failed += 1
