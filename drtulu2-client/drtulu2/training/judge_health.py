"""Small shared health receipts; never persist judgment payloads here."""

import logging
import os
import uuid
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def request_status():
    directory = os.getenv("JUDGE_HEALTH_DIR")
    if not directory:
        yield lambda: None
        return
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    request_id = f"{os.getpid()}.{uuid.uuid4().hex}"
    pending = root / f"pending.{request_id}"
    pending.touch()

    def success():
        temporary = root / f".success.{request_id}"
        temporary.touch()
        temporary.replace(root / f"success.{os.getpid()}")

    try:
        yield success
    finally:
        pending.unlink(missing_ok=True)


def record_judgment(trace):
    """Bounded per-process receipts distinguish usable labels from HTTP health."""
    directory = os.getenv("JUDGE_HEALTH_DIR")
    if not directory or trace.get("status") == "cancelled":
        return
    root = Path(directory)
    try:
        root.mkdir(parents=True, exist_ok=True)
        if trace.get("valid") and trace.get("invoked"):
            (root / f"label_success.{os.getpid()}").touch()
            (root / f"label_failure.{os.getpid()}").unlink(missing_ok=True)
        elif not trace.get("valid"):
            failure = root / f"label_failure.{os.getpid()}"
            count = int(failure.read_text().strip() or "0") if failure.exists() else 0
            temporary = root / f".label_failure.{os.getpid()}"
            temporary.write_text(str(count + 1))
            temporary.replace(failure)
    except OSError:
        logging.getLogger(__name__).exception("Could not write judge health receipt")
