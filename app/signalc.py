"""Optional: send to the owner over a signal-cli daemon (HTTP JSON-RPC), e.g. the one Hermes Agent already uses."""
import base64, io, json, logging, secrets, urllib.request

import config

log = logging.getLogger("bookhawk.signal")


def on() -> bool:
    return bool(config.SIGNAL_URL and config.SIGNAL_OWNER)


def rpc(method: str, params: dict, timeout: int = 60) -> dict | None:
    body = json.dumps({"jsonrpc": "2.0", "method": method, "params": params, "id": secrets.token_hex(4)}).encode()
    try:
        req = urllib.request.Request(f"{config.SIGNAL_URL}/api/v1/rpc", body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            out = json.load(r)
    except (OSError, ValueError) as e:
        log.warning("signal %s failed: %s", method, type(e).__name__)
        return None
    if "error" in out:
        log.warning("signal %s: %s", method, str((out["error"] or {}).get("message"))[:200])
        return None
    return out.get("result") or {}


def send(text: str, image=None, filename: str = "book.jpg", file: tuple[str, str, bytes] | None = None) -> str | None:
    """Text, optionally with a PIL image or a file (name, type, bytes) -> id (timestamp) of the message, for quoted replies."""
    if not on():
        log.info("no chat configured, not sent: %s", text[:100])
        return None
    p = {"recipient": [config.SIGNAL_OWNER], "message": text}
    if image is not None:
        buf = io.BytesIO(); image.convert("RGB").save(buf, "JPEG", quality=85)
        file = (filename, "image/jpeg", buf.getvalue())
    if file:
        fname, ctype, data = file
        p["attachments"] = [f"data:{ctype};filename={fname};base64," + base64.b64encode(data).decode()]
    r = rpc("send", p, timeout=180)
    return str(r["timestamp"]) if r and r.get("timestamp") else None
