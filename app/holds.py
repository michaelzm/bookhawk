"""Optional: ask the host to stay awake while there is work (a JSON file that a sleep controller reads)."""
import json, os, threading, time

import config

_reasons: dict[str, float] = {}
_lock = threading.Lock()


def hold(reason: str, seconds: float) -> None:
    with _lock:
        _reasons[reason] = time.time() + seconds
        _write()


def release(reason: str) -> None:
    with _lock:
        _reasons.pop(reason, None)
        _write()


def _write() -> None:
    now = time.time()
    for k in [k for k, v in _reasons.items() if v <= now]:
        _reasons.pop(k)
    if not config.HOLDS_DIR.is_dir():
        return
    f = config.HOLDS_DIR / "bookhawk.json"
    try:
        if _reasons:
            tmp = f.with_suffix(".tmp")
            tmp.write_text(json.dumps({"until": max(_reasons.values()), "why": "BookHawk: " + ", ".join(sorted(_reasons))}))
            os.replace(tmp, f)
        elif f.exists():
            f.unlink()
    except OSError:
        pass
