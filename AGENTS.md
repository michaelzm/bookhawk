# For AI agents: installing and extending BookHawk

BookHawk turns photos of bookshelves into a library: a local vision model reads the spines, library catalogues confirm the
books, a chat assistant answers questions about them. One Python container, SQLite, no framework, no build step.

## Install (what to ask, what to do)

1. Ask the owner for: the address and model id of an OpenAI-compatible server **with a vision model**, the language (en/de),
   and whether they use Hermes Agent. Optional: SearXNG address, embeddings address, signal-cli HTTP daemon.
2. `cp .env.example .env`, fill in the top block, `mkdir -p data`, `docker compose up -d --build`.
3. Check: `curl -s localhost:8101/api/state` returns JSON; `docker logs bookhawk` ends with "BookHawk is up".
4. Try it without a camera: `python3 tools/demo_shelf.py shelf.jpg` (needs Pillow), then
   `curl -X POST localhost:8101/api/session/start -d '{}'`, `curl --data-binary @shelf.jpg localhost:8101/api/photo`,
   `curl -X POST localhost:8101/api/session/finish -d '{}'`, and watch `docker logs -f bookhawk`.
5. Hermes: `hermes plugins install michaelzm/bookhawk/hermes-plugin --enable`, then
   `hermes config set plugins.entries.bookhawk.settings.api_url http://127.0.0.1:8101` (and `…settings.language de`). That address is right for Hermes on the host and in Docker with `network_mode: host` (its own
   compose file does that). In a container with its own network it is `http://host.docker.internal:8101`, the container needs
   `extra_hosts: ["host.docker.internal:host-gateway"]`, and BookHawk's compose.yaml the commented `172.17.0.1` line.
   Restart the gateway. Test: `/books` in the chat. The plugin answers in the chat itself, so `plugins.isolation` must stay `in_process` (the default).

Ask before exposing any port beyond the home network: the web pages have no login, and the API can change the library.
- If the agent has a memory (Hindsight, Honcho, built-in): add the `SOUL.md` line from the README, then ask "do I own anything by <author on the shelf>?" and check that the tool `books` was called.

## Map

| File | Job |
|---|---|
| `app/reader.py` | photo → rows → overlapping pieces → list of spines → upright close-up of each |
| `app/fragments.py` | could these visible letters be this catalogue record? (`…` marks hidden letters) |
| `app/spine_numbers.py` | the small number on a paperback → ISBN candidates |
| `app/catalog.py` | German National Library, Open Library, SearXNG, private add-ons; cache, pacing, pause when a site says no |
| `app/identify.py` | order of searches, when a match is certain, which edition may be claimed |
| `app/process.py` | photo session, storing, report, worker thread |
| `app/dialog.py` | questions, answers in plain words, what the assistant may change |
| `app/enrich.py` | description, cover, rating, category, topics, summary, vectors |
| `app/details.py` | long plot texts for the search only: Wikipedia, web pages (robots.txt, public addresses only, copied text is checked) |
| `app/library.py` | search (words, passages by meaning), statistics, change log with undo, CSV |
| `app/export.py`, `app/ui.py` | the single HTML file, the web pages |
| `app/main.py` | the two HTTP servers |
| `hermes-plugin/` | tool `books`, command `/books`, photo and reply hook, skill |

## Rules that keep it honest

- The model never completes a name from memory. It proposes; the visible letters and a catalogue decide.
- Not certain → a question to the owner, never a guess in the library.
- What the owner said (`status = user`) is never overwritten by a photo.
- Every change through the chat goes through `library.change()`, so `undo` works.
- Sources: respect robots.txt, terms and rate limits. No CAPTCHA or block is worked around; the source gets a pause.
- Plot texts (`details`, `passages`) are never shown, exported or given to the assistant: spoilers, and other people's texts.
- Tests run offline: `cd tests && python3 -m unittest`. Invent titles for new tests.
