"""Long training runs: background uploads, download by address, keep_last."""
import logging
import os
import subprocess
import sys
import textwrap
import threading
import time

import pytest

import authtracker as at
from authtracker.backends.local import LocalBackend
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
                        system_metrics=False, save_code=False, queue_dir=str(tmp_path / "q"), retries=0, retry_wait=0.0)
    at.configure(settings)
    yield settings
    at.finish()
    at.configure(None)


def backend_class(s):
    if s.backend == "local":
        return LocalBackend
    from authtracker.backends.mlflow_backend import MlflowBackend
    return MlflowBackend


def files_on(s, run):
    from authtracker.backends import get_backend
    return sorted(get_backend(s).list_artifacts(run.id))


def read(run, name):
    return open(at.download(f"runs:/{run.id}/{name}")).read()


def start(tmp_path, content="weights-1", name="latest.pth"):
    (tmp_path / name).write_text(content)
    at.init("m", "e")
    return at.start("train"), str(tmp_path / name)


def slow_uploads(monkeypatch, s, gate):
    original = backend_class(s).log_artifact

    def waiting(self, run_id, path):
        assert gate.wait(30)
        original(self, run_id, path)

    monkeypatch.setattr(backend_class(s), "log_artifact", waiting)


# ------------------------------------------------------------------ background uploads
def test_a_background_save_returns_at_once_and_uploads_the_snapshot(s, tmp_path, monkeypatch):
    run, path = start(tmp_path)
    gate = threading.Event()
    slow_uploads(monkeypatch, s, gate)
    began = time.monotonic()
    future = at.save(path, background=True)
    assert time.monotonic() - began < 5 and not future.done()
    open(path, "w").write("weights-2, written while the upload is still waiting")
    at.log({"loss": 0.1})                                          # training carries on
    gate.set()
    at.finish()
    assert future.done() and future.exception() is None
    assert read(run, "latest.pth") == "weights-1"
    assert not os.listdir(tmp_path / "q" / "staging"), "the snapshot is removed once uploaded"


def test_background_uploads_happen_in_order_and_a_later_save_never_lands_underneath(s, tmp_path, monkeypatch):
    run, path = start(tmp_path)
    gate = threading.Event()
    slow_uploads(monkeypatch, s, gate)
    at.save(path, background=True)
    open(path, "w").write("weights-2")
    at.save(path, background=True)
    open(path, "w").write("weights-3")
    threading.Timer(0.3, gate.set).start()
    at.save(path)                                                  # same name: waits for the queued ones
    assert read(run, "latest.pth") == "weights-3"


def test_folders_lists_and_text_upload_in_the_background_too(s, tmp_path):
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports" / "a.csv").write_text("a")
    (tmp_path / "b.txt").write_text("b")
    run, _ = start(tmp_path)
    at.save(tmp_path / "reports", background=True)
    at.save([str(tmp_path / "b.txt")], background=True)
    at.save("hello", name="note.log", background=True)
    at.finish()
    assert {"a.csv", "b.txt", "note.log"} <= set(files_on(s, run))


def test_a_failed_background_upload_is_reported_and_training_goes_on(s, tmp_path, monkeypatch, caplog):
    run, path = start(tmp_path)

    def broken(self, run_id, path):
        raise PermissionError("not allowed")

    monkeypatch.setattr(backend_class(s), "log_artifact", broken)
    with caplog.at_level(logging.WARNING, logger="authtracker"):
        future = at.save(path, background=True)
        at.finish()                                                # does not raise
    assert isinstance(future.exception(), PermissionError)
    assert "latest.pth" in caplog.text and "A copy is kept in" in caplog.text
    kept = next((tmp_path / "q" / "staging").glob("*/*/data/latest.pth"))
    assert kept.read_text() == "weights-1"


def test_with_the_server_down_a_background_upload_joins_the_offline_queue(s, tmp_path, monkeypatch):
    run, path = start(tmp_path)
    original = backend_class(s).log_artifact

    def down(self, run_id, path):
        raise ConnectionError("server is down")

    monkeypatch.setattr(backend_class(s), "log_artifact", down)
    at.save(path, background=True).result(timeout=30)
    monkeypatch.setattr(backend_class(s), "log_artifact", original)
    from authtracker.backends import get_backend
    get_backend(s).flush(force=True, all_tokens=True)              # what `authtracker sync` does
    assert read(run, "latest.pth") == "weights-1"


def test_files_models_upload_in_the_background_and_register_waits(s, tmp_path, monkeypatch):
    run, path = start(tmp_path)
    original = backend_class(s).log_model_files

    def slow(self, run_id, folder):
        time.sleep(0.5)
        return original(self, run_id, folder)

    monkeypatch.setattr(backend_class(s), "log_model_files", slow)
    future = at.log_model(path, background=True)
    open(path, "w").write("overwritten")
    version = at.register()                                        # no explicit wait needed
    assert future.result(timeout=1)
    at.promote("m", version, "production")
    folder = at.load("m", "production")
    assert open(os.path.join(folder, "latest.pth")).read() == "weights-1"


def test_a_bundle_uploads_in_the_background_from_the_weights_at_call_time(s, tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    (tmp_path / "bg_arch.py").write_text(textwrap.dedent("""
        import torch.nn as nn
        class Tiny(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc = nn.Linear(3, 2)
            def forward(self, x):
                return self.fc(x)
    """))
    monkeypatch.syspath_prepend(str(tmp_path))
    from bg_arch import Tiny
    net = Tiny()
    x = torch.ones(1, 3)
    before = net(x).detach().clone()
    at.init("m", "e")
    at.start("train")
    at.log_model(net, flavor="bundle", init_args={}, background=True)
    with torch.no_grad():
        net.fc.weight += 1                                         # the next epoch
    at.promote("m", at.register(), "production")
    assert torch.allclose(at.load("m", "production")(x), before)
    sys.modules.pop("bg_arch", None)


def test_a_library_model_object_cannot_be_logged_in_the_background(s, tmp_path):
    start(tmp_path)
    with pytest.raises(at.ValidationError, match="files, folders and PyTorch bundles"):
        at.log_model(object(), background=True)


@pytest.mark.spawns_process
def test_a_script_that_ends_without_finish_still_uploads(s, tmp_path):
    (tmp_path / "w.pth").write_text("x" * 100_000)
    script = textwrap.dedent(f"""
        import authtracker as at
        at.init("m", "e")
        run = at.start("train")
        at.save({str(tmp_path / 'w.pth')!r}, background=True)
        print(run.id)
    """)
    env = {**os.environ, "AUTHTRACKER_BACKEND": s.backend, "AUTHTRACKER_TRACKING_URI": s.tracking_uri,
           "AUTHTRACKER_QUEUE_DIR": s.queue_dir, "AUTHTRACKER_SYSTEM_METRICS": "false",
           "AUTHTRACKER_SAVE_CODE": "false", "AUTHTRACKER_CAPTURE_ENV": "false"}
    result = subprocess.run([sys.executable, "-c", script], cwd=tmp_path, env=env, capture_output=True, text=True,
                            timeout=300)
    assert result.returncode == 0, result.stderr[-2000:]
    run_id = result.stdout.split()[-1]
    assert len(open(at.download(f"runs:/{run_id}/w.pth")).read()) == 100_000, result.stderr[-2000:]


# ------------------------------------------------------------------ download by address
def test_download_by_run_and_by_model_address_without_an_open_run(s, tmp_path):
    run, path = start(tmp_path, name="latest_checkpoint.pth")
    at.save(path)
    at.log_model(path)
    at.promote("m", at.register(), "production")
    at.finish()
    os.remove(path)                                                # "another machine"
    one = at.download(f"runs:/{run.id}/latest_checkpoint.pth")
    assert open(one).read() == "weights-1"
    for address in ("models:/m@production", "models:/m/1"):
        folder = at.download(address, tmp_path / address[-1])
        found = [os.path.join(d, f) for d, _, fs in os.walk(folder) for f in fs if f == "latest_checkpoint.pth"]
        assert found and open(found[0]).read() == "weights-1", address


def test_download_refuses_what_is_not_an_address_or_not_there(s, tmp_path):
    with pytest.raises(at.ValidationError, match="not an address"):
        at.download("latest.pth")
    run, _ = start(tmp_path)
    with pytest.raises(Exception):
        at.download(f"runs:/{run.id}/nothing.pth")


# ------------------------------------------------------------------ keep_last
def save_epochs(tmp_path, epochs, **kwargs):
    for epoch in epochs:
        path = tmp_path / f"epoch{epoch}.pth"
        path.write_text(str(epoch))
        at.save(str(path), **kwargs)


@pytest.mark.parametrize("background", [False, True])
def test_keep_last_keeps_the_newest_of_the_series_and_nothing_else_is_touched(s, tmp_path, background):
    run, path = start(tmp_path)
    at.save(path)
    (tmp_path / "epoch_notes.pth").write_text("notes")
    at.save(tmp_path / "epoch_notes.pth")
    save_epochs(tmp_path, range(1, 13), keep_last=3, background=background)
    at.finish()
    assert files_on(s, run) == ["epoch10.pth", "epoch11.pth", "epoch12.pth", "epoch_notes.pth", "latest.pth"]


def test_keep_last_never_deletes_the_file_just_saved(s, tmp_path):
    run, _ = start(tmp_path)
    save_epochs(tmp_path, [7, 8, 9])
    save_epochs(tmp_path, [2], keep_last=2)                        # training restarted from an earlier epoch
    assert files_on(s, run) == ["epoch2.pth", "epoch9.pth"]


def test_keep_last_refuses_what_it_cannot_number(s, tmp_path):
    run, path = start(tmp_path)                                    # latest.pth has no number
    with pytest.raises(at.ValidationError, match="numbered file name"):
        at.save(path, keep_last=3)
    with pytest.raises(at.ValidationError, match="one numbered file"):
        at.save("text", name="epoch1.txt", keep_last=3)
    with pytest.raises(at.ValidationError, match="1 or more"):
        at.save(path, keep_last=0)
    assert files_on(s, run) == [], "nothing was uploaded"


# ------------------------------------------------------------------ a killed process
def environment(s):
    return {**os.environ, "AUTHTRACKER_BACKEND": s.backend, "AUTHTRACKER_TRACKING_URI": s.tracking_uri,
            "AUTHTRACKER_QUEUE_DIR": s.queue_dir, "AUTHTRACKER_OWNER": "t", "AUTHTRACKER_SYSTEM_METRICS": "false",
            "AUTHTRACKER_SAVE_CODE": "false", "AUTHTRACKER_CAPTURE_ENV": "false",
            "AUTHTRACKER_CAPTURE_LOGS": "false"}


def killed_while_uploading(s, tmp_path, save="at.save('latest.pth', background=True)"):
    """Run a script that is killed with SIGKILL while its upload is still going. Returns the run id."""
    (tmp_path / "latest.pth").write_text("epoch 9")
    backend = backend_class(s)
    script = textwrap.dedent(f"""
        import os, signal, time
        import authtracker as at
        from {backend.__module__} import {backend.__name__} as B
        B.log_artifact = B.log_model_files = lambda *a, **k: time.sleep(600)
        at.init("m", "e")
        run = at.start("train")
        {save}
        print(run.id, flush=True)
        os.kill(os.getpid(), signal.SIGKILL)
    """)
    result = subprocess.run([sys.executable, "-c", script], cwd=tmp_path, env=environment(s), capture_output=True,
                            text=True, timeout=300)
    assert result.returncode == -9, result.stderr[-2000:]
    return result.stdout.split()[-1]


def needs_sigkill(test):
    """A test that starts a process and kills it: not on Windows, and slow enough with MLflow to leave out of releases."""
    return pytest.mark.spawns_process(pytest.mark.skipif(sys.platform == "win32", reason="SIGKILL")(test))


def leftovers(tmp_path):
    return list((tmp_path / "q" / "staging").glob("*/*/job.json"))


@needs_sigkill
def test_resuming_uploads_what_a_killed_process_left_before_restore(s, tmp_path):
    run_id = killed_while_uploading(s, tmp_path)
    assert len(leftovers(tmp_path)) == 1
    os.remove(tmp_path / "latest.pth")
    at.init("m", "e", resume=True)
    run = at.start("train")
    assert run.id == run_id
    assert open(at.restore("latest.pth")).read() == "epoch 9"
    assert not leftovers(tmp_path) and not list((tmp_path / "q" / "staging").iterdir())


@needs_sigkill
def test_sync_uploads_what_a_killed_process_left(s, tmp_path, monkeypatch, capsys):
    from authtracker.cli import main
    run_id = killed_while_uploading(s, tmp_path)
    for key, value in environment(s).items():
        monkeypatch.setenv(key, value)
    at.configure(None)
    assert main(["sync"]) == 0
    assert "1 uploaded" in capsys.readouterr().out
    assert open(at.download(f"runs:/{run_id}/latest.pth")).read() == "epoch 9"
    assert not leftovers(tmp_path)


@needs_sigkill
def test_a_killed_model_upload_is_finished_too(s, tmp_path):
    killed_while_uploading(s, tmp_path, "at.log_model('latest.pth', background=True)")
    at.init("m", "e", resume=True)
    at.start("train")
    at.promote("m", at.register(), "production")
    folder = at.load("m", "production")
    assert open(os.path.join(folder, "latest.pth")).read() == "epoch 9"


@needs_sigkill
def test_an_old_copy_never_lands_on_a_run_that_was_resumed_since(s, tmp_path, caplog):
    from authtracker.backends import get_backend
    from authtracker.run import recover_uploads
    run_id = killed_while_uploading(s, tmp_path)
    kept = tmp_path / "q" / "staging"
    aside = tmp_path / "another-machine"
    kept.rename(aside)                                             # the next part runs somewhere else
    at.init("m", "e", resume=True)
    at.start("train")
    (tmp_path / "latest.pth").write_text("epoch 20")
    at.save(str(tmp_path / "latest.pth"))
    at.finish()
    aside.rename(kept)                                             # back on the first machine
    with caplog.at_level(logging.WARNING, logger="authtracker"):
        result = recover_uploads(get_backend(s), s)
    assert (result.uploaded, result.outdated) == (0, 1) and "a newer one was saved" in caplog.text
    assert open(at.download(f"runs:/{run_id}/latest.pth")).read() == "epoch 20"
    assert list((tmp_path / "q" / "failed").glob("upload-*/data/latest.pth")), "the old copy is kept"


def test_sync_leaves_the_uploads_of_a_live_process_alone(s, tmp_path, monkeypatch):
    from authtracker import uploads
    from authtracker.backends import get_backend
    from authtracker.run import recover_uploads
    run, path = start(tmp_path)
    gate = threading.Event()
    slow_uploads(monkeypatch, s, gate)
    future = at.save(path, background=True)
    assert recover_uploads(get_backend(s), s) == uploads.Recovery()
    # another process looking at the same folder sees the lock and keeps away too
    monkeypatch.setattr(uploads, "_sessions", dict(uploads._sessions))
    session = next((tmp_path / "q" / "staging").iterdir())
    hidden = uploads._sessions.pop(session)
    assert recover_uploads(get_backend(s), s) == uploads.Recovery()
    uploads._sessions[session] = hidden
    gate.set()
    future.result(timeout=30)


def test_a_half_copied_snapshot_is_thrown_away(s, tmp_path):
    from authtracker.backends import get_backend
    from authtracker.run import recover_uploads
    half = tmp_path / "q" / "staging" / "999-dead" / "00000000000000000001" / "data"
    half.mkdir(parents=True)
    (half / "latest.pth").write_text("half")
    result = recover_uploads(get_backend(s), s)
    assert (result.uploaded, result.failed) == (0, 0)
    assert not (tmp_path / "q" / "staging" / "999-dead").exists()


@needs_sigkill
def test_a_relaunch_that_fails_before_recovering_does_not_make_the_leftover_old(s, tmp_path, monkeypatch):
    run_id = killed_while_uploading(s, tmp_path)
    original = backend_class(s).log_artifact

    def down(self, run_id, path):
        raise PermissionError("no access yet")

    monkeypatch.setattr(backend_class(s), "log_artifact", down)
    at.init("m", "e", resume=True)                                 # first relaunch: the upload fails
    at.start("train")
    at.finish()
    assert len(leftovers(tmp_path)) == 1
    monkeypatch.setattr(backend_class(s), "log_artifact", original)
    at.init("m", "e", resume=True)                                 # second relaunch
    run = at.start("train")
    assert run.id == run_id and open(at.restore("latest.pth")).read() == "epoch 9"


@needs_sigkill
def test_of_two_leftovers_with_one_name_the_newer_wins(s, tmp_path):
    two = ("at.save('latest.pth', background=True); open('latest.pth', 'w').write('epoch 10'); "
           "at.save('latest.pth', background=True)")
    killed_while_uploading(s, tmp_path, two)
    assert len(leftovers(tmp_path)) == 2
    at.init("m", "e", resume=True)
    at.start("train")
    assert open(at.restore("latest.pth")).read() == "epoch 10"


@needs_sigkill
def test_recovering_never_deletes_newer_checkpoints(s, tmp_path):
    (tmp_path / "epoch1.pth").write_text("1")
    killed_while_uploading(s, tmp_path, "at.save('epoch1.pth', background=True, keep_last=1)")
    from authtracker.backends import get_backend
    from authtracker.run import recover_uploads
    kept = tmp_path / "q" / "staging"
    aside = tmp_path / "aside"
    kept.rename(aside)
    at.init("m", "e", resume=True)
    run = at.start("train")
    save_epochs(tmp_path, [7, 8])
    at.finish()
    aside.rename(kept)
    assert recover_uploads(get_backend(s), s).uploaded == 1
    assert files_on(s, run) == ["epoch1.pth", "epoch7.pth", "epoch8.pth"]


def test_a_failed_copy_is_dropped_once_a_newer_one_is_saved(s, tmp_path, monkeypatch):
    run, path = start(tmp_path)
    original = backend_class(s).log_artifact

    def broken(self, run_id, path):
        raise PermissionError("not allowed")

    monkeypatch.setattr(backend_class(s), "log_artifact", broken)
    future = at.save(path, background=True)
    assert isinstance(future.exception(timeout=30), PermissionError)
    monkeypatch.setattr(backend_class(s), "log_artifact", original)
    assert len(leftovers(tmp_path)) == 1
    open(path, "w").write("newer")
    at.save(path)
    assert not leftovers(tmp_path), "the older failed copy must never be uploaded over this"
    assert open(at.restore("latest.pth")).read() == "newer"
