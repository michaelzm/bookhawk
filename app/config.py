"""All settings, from environment variables (see .env.example)."""
import json, os
from pathlib import Path


def env(name: str, default: str = "") -> str:
    return (os.environ.get(name) or default).strip()


def flag(name: str, default: bool) -> bool:
    v = env(name).lower()
    return default if not v else v in ("1", "true", "yes", "on")


LANG = env("BOOKHAWK_LANG", "en").lower()[:2]                       # en | de: language of messages, pages, summaries
DATA = Path(env("BOOKHAWK_DATA", "/data"))
UI_URL = env("BOOKHAWK_UI_URL", "http://localhost:8100").rstrip("/")   # what people should click
API_TOKEN = env("BOOKHAWK_API_TOKEN")                              # optional: required as "Authorization: Bearer ..." on :8101

# any OpenAI-compatible server with a vision model
MODEL_URL = env("BOOKHAWK_MODEL_URL", "http://host.docker.internal:8000/v1").rstrip("/")
MODEL = env("BOOKHAWK_MODEL", "qwen4")
MODEL_KEY = env("BOOKHAWK_MODEL_KEY")
MODEL_EXTRA = json.loads(env("BOOKHAWK_MODEL_EXTRA", '{"chat_template_kwargs": {"enable_thinking": false}}'))   # "{}" for OpenAI
MODEL_PARALLEL = int(env("BOOKHAWK_MODEL_PARALLEL", "2"))
MAX_IMAGE_MP = float(env("BOOKHAWK_MAX_IMAGE_MP", "0.98"))          # images are scaled to this many megapixels
MODEL_NAME = env("BOOKHAWK_MODEL_NAME", MODEL)                     # how the model is called in messages

EMBED_URL = env("BOOKHAWK_EMBED_URL").rstrip("/")                  # optional, OpenAI-compatible: search by meaning
EMBED_MODEL = env("BOOKHAWK_EMBED_MODEL", "embeddings")

SEARXNG_URL = env("BOOKHAWK_SEARXNG_URL").rstrip("/")              # optional: web search for spines no catalogue explains
USE_DNB = flag("BOOKHAWK_DNB", True)                               # German National Library (metadata is CC0)
USE_DNB_BLURBS = flag("BOOKHAWK_DNB_BLURBS", False)                # publisher blurbs: private use only
USE_OPENLIBRARY = flag("BOOKHAWK_OPENLIBRARY", True)
USE_WIKIPEDIA = flag("BOOKHAWK_WIKIPEDIA", True)                   # plot sections, only for the search by meaning
WIKIPEDIA_GAP = float(env("BOOKHAWK_WIKIPEDIA_GAP", "1" if env("BOOKHAWK_CONTACT") else "7"))   # seconds; without a contact address it allows 10 a minute
USE_WEB_PAGES = flag("BOOKHAWK_WEB_PAGES", True)                   # the same from pages SearXNG finds (robots.txt is respected)
CONTACT = env("BOOKHAWK_CONTACT")                                  # optional contact in the User-Agent (Open Library: 3x rate)
USER_AGENT = f"bookhawk/2 (self-hosted personal library{'; ' + CONTACT if CONTACT else ''})"

SIGNAL_URL = env("BOOKHAWK_SIGNAL_URL").rstrip("/")                # optional: signal-cli daemon (HTTP), sends messages itself
SIGNAL_OWNER = env("BOOKHAWK_SIGNAL_OWNER")
SESSION_IDLE_MIN = int(env("BOOKHAWK_SESSION_IDLE_MIN", "45"))     # forgotten "done": read the photos anyway
QUESTIONS = int(env("BOOKHAWK_QUESTIONS", "10"))                   # how many "which book is this?" at a time
HOLDS_DIR = Path(env("BOOKHAWK_HOLDS_DIR", "/holds"))              # optional: keep-awake files for a sleep controller
