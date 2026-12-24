"""The model: any OpenAI-compatible chat endpoint that accepts images."""
import base64, http.client, io, json, logging, re, threading, time, urllib.error, urllib.request

from PIL import Image

import config

log = logging.getLogger("bookhawk.llm")
_slots = threading.Semaphore(max(1, config.MODEL_PARALLEL))
used = {"requests": 0, "seconds": 0.0, "tokens": 0}


class ModelDown(Exception):
    pass


def _jpeg(im: Image.Image) -> str:
    w, h = im.size
    s = min(1.0, (config.MAX_IMAGE_MP * 1e6 / (w * h)) ** 0.5)
    if s < 1:
        im = im.resize((max(1, int(w * s)), max(1, int(h * s))), Image.LANCZOS)
    buf = io.BytesIO()
    im.convert("RGB").save(buf, "JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def ask(prompt: str, images: list[Image.Image] = (), max_tokens: int = 2000, temperature: float = 0.0,
        tries: int = 3, timeout: int = 600) -> str:
    """One answer as text. Raises ModelDown if the server cannot be reached (it may be loading: waits and retries)."""
    content = [{"type": "image_url", "image_url": {"url": _jpeg(i)}} for i in images] + [{"type": "text", "text": prompt}]
    body = {"model": config.MODEL, "max_tokens": max_tokens, "temperature": temperature,
            "messages": [{"role": "user", "content": content if images else prompt}], **config.MODEL_EXTRA}
    headers = {"Content-Type": "application/json"}
    if config.MODEL_KEY:
        headers["Authorization"] = f"Bearer {config.MODEL_KEY}"
    req = urllib.request.Request(f"{config.MODEL_URL}/chat/completions", json.dumps(body).encode(), headers)
    for attempt in range(tries):
        try:
            with _slots:
                t0 = time.time()
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    d = json.load(r)
                used["requests"] += 1; used["seconds"] += time.time() - t0
                used["tokens"] += (d.get("usage") or {}).get("completion_tokens") or 0
            return d["choices"][0]["message"]["content"] or ""
        except urllib.error.HTTPError as e:
            why = f"HTTP {e.code}: {e.read()[:200].decode(errors='replace')}"
            if e.code in (400, 401, 403, 404, 422):
                raise ModelDown(why) from e                    # asking again would not help
        except (OSError, ValueError, KeyError, http.client.HTTPException) as e:
            why = f"{type(e).__name__}: {e}"
        log.warning("model request failed (%d/%d): %s", attempt + 1, tries, why)
        if attempt + 1 < tries:
            time.sleep(10 * (attempt + 1))
    raise ModelDown(why)


def parse(t: str):
    """The JSON in an answer; of a list that was cut off, the complete objects."""
    t = re.sub(r"```(?:json)?", "", t or "")
    m = re.search(r"[\[{].*[\]}]", t, re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except ValueError:
            pass
    out = []
    for o in re.findall(r"\{[^{}]*\}", t):
        try:
            out.append(json.loads(o))
        except ValueError:
            pass
    return out or None


def ask_json(prompt: str, images: list[Image.Image] = (), max_tokens: int = 2000, kind: type = dict, **kw):
    """Parsed answer of the wanted type (dict or list), or None."""
    r = parse(ask(prompt, images, max_tokens, **kw))
    if kind is dict and isinstance(r, list):
        r = r[0] if r and isinstance(r[0], dict) else None
    if kind is list and isinstance(r, dict):
        r = [r]
    return r if isinstance(r, kind) else None


def embed(texts: list[str]) -> list[list[float]] | None:
    """Vectors for search by meaning; None if no embeddings server is configured or it does not answer."""
    if not config.EMBED_URL or not texts:
        return None
    req = urllib.request.Request(f"{config.EMBED_URL}/embeddings", json.dumps({"model": config.EMBED_MODEL, "input": texts}).encode(),
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return [x["embedding"] for x in json.load(r)["data"]]
    except (OSError, ValueError, KeyError, http.client.HTTPException) as e:
        log.warning("embeddings failed: %s", e)
        return None
