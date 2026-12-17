"""authtracker: variable-configured experiment tracking and model versioning."""
from .errors import AuthTrackerError, BackendError, PromotionError, UnsupportedError, ValidationError
from .bundle import load_dir as load_bundle
from .registry import (best_run, delete_version, download, export_all, export_model, get_version, import_all, import_model, load, load_model, promote, register,
                       rollback)
from .run import Run, run
from .simple import alert, current_run, finish, init, load_file, log, log_model, restore, save, set_tags, start, watch
from .settings import ConfigError, Settings, configure, get_settings, get_tracking_uri, set_tracking_uri

__version__ = "0.0.13"

__all__ = [
    "init", "start", "log", "save", "log_model", "restore", "watch", "finish", "set_tags", "current_run", "alert",
    "run", "Run", "register", "get_version", "delete_version", "promote", "rollback", "load", "load_bundle", "load_model", "load_file", "download", "best_run",
    "export_model", "import_model", "export_all", "import_all",
    "Settings", "configure", "get_settings", "set_tracking_uri", "get_tracking_uri", "ConfigError",
    "AuthTrackerError", "ValidationError", "PromotionError", "BackendError", "UnsupportedError",
]
