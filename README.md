# BookHawk 📚🦅

**Photograph your bookshelves, get a library you can talk to.** BookHawk reads the spines with a local vision model, confirms every
book in library catalogues, and asks you about the ones it cannot read. Self-hosted, no cloud LLM. Use it in your chat through
[Hermes Agent](https://github.com/NousResearch/hermes-agent), in the browser, or as one HTML file on your phone.

![A shelf photo and the library made from it](docs/demo.jpg)

- **Do I own that already?** Ask in the chat, in the shop, in your own words: *"Do I have anything by Stevenson?"*, *"something short for the train"*.
- **It does not guess.** The model reads letters; the German National Library and Open Library decide which book it is. Unclear spine? You get a picture with the
  book marked and answer in plain words: *"2"*, *"that's Carmilla"*, *"not a book"*.
- **Cut-off spines work.** `…ODOR …TANE – EFFI BRI…` is matched letter by letter; the small number on a paperback often is half the ISBN.
- **Your whole library in one file.** `/books file` sends a single HTML page with covers and summaries. It opens offline, also on an iPhone.
- **Search for what happens in a book:** "the one where a whale sinks the ship". With an embeddings server, BookHawk collects plot texts (Wikipedia, publisher and
  review pages) and searches them passage by passage. They stay in the search: no page, file or answer shows them, so nobody spoils an ending.
- **Everything else you do with books:** read / unread, your stars, notes, who borrowed what, wishlist, rooms and shelves, undo, CSV export for Goodreads, StoryGraph and Calibre.

> The demo shelf above is drawn, not photographed: `python3 tools/demo_shelf.py shelf.jpg` makes the same one, so you can try BookHawk without a camera.

## Quick start

You need Docker and an OpenAI-compatible server with a **vision** model (vLLM, llama.cpp, Ollama, LM Studio, ninfer, or a hosted one).

```bash
git clone https://github.com/michaelzm/bookhawk.git && cd bookhawk
cp .env.example .env        # set BOOKHAWK_MODEL_URL and BOOKHAWK_MODEL
mkdir -p data && docker compose up -d --build
```

The web pages are at <http://localhost:8100>.

### With Hermes Agent

```bash
hermes plugins install michaelzm/bookhawk/hermes-plugin --enable
```

Set `api_url` in the plugin's settings (`http://127.0.0.1:8101`; if Hermes runs in a container with its own network, see [AGENTS.md](AGENTS.md)), restart the gateway, and send:

| In the chat | What happens |
|---|---|
| `/books start living room` | photo session; send photos, one or two boards each, straight from the front |
| `/books done` | the photos are read, you get a report and pictures of unclear spines |
| `/books file` · `/books csv` | the whole library as one file |
| `/books more` | the next unclear spines |
| `/books stevenson` | quick search without the model |
| *"I finished Walden, 4 stars"* · *"lent Ivanhoe to Alex"* · *"what should I read next?"* | the assistant uses the `books` tool |
| quote any BookHawk message about a book and say what is wrong | the book is corrected |

With `language: de` there are German shortcuts: `/buchan`, `/buchaus`, `/buchabbruch`, `/buchmehr`, `/buchliste`.
Photo sessions and quoted replies were built and tested with Signal; the commands and the tool work on every Hermes platform.

**Does your agent have a memory?** Then add this to its `SOUL.md`, or it may answer from an old note instead of looking (ours did, and missed two books):

```
- My books live in BookHawk. For every question about them call the tool `books` first, even if a memory, an old chat or a file already names titles.
```

### Without a chat

```bash
curl -X POST localhost:8101/api/session/start -d '{"place": "hall"}'
curl --data-binary @shelf.jpg localhost:8101/api/photo
curl -X POST localhost:8101/api/session/finish -d '{}'
```

## How it reads a shelf

1. **Rows and pieces.** The model marks the shelf boards on a small copy. Each row is cut from the full-resolution photo into overlapping pieces, so the text keeps its size.
2. **List.** Every spine in a piece, with its position. Hidden letters become `…`; completing them from memory is forbidden.
3. **Close-up.** Each spine is cut out, turned upright and read again, large, including the small numbers.
4. **Which book is it?** ISBN from the printed number → title and author → only the visible letters → web search (optional) → a second look with the candidates side by side.
   A match counts if its letters explain the spine *and* no other book does so about as well. Year and publisher are only shown if the edition is known.
5. **Ask.** Whatever is left becomes a question, with up to three suggestions.
6. **Describe.** Cover, category, topics and a two-sentence summary written from catalogue texts, never from the model's memory.

No object detector and no segmentation model: on dense shelves, boxes from YOLO merged or halved neighbouring books (the first version of this project worked that way; it is still there
under the tag `v1-yolo-sam`).

### Measured

Four phone photos of a real, packed private shelf, every spine checked by hand afterwards: German and English paperbacks from the 1950s to today, tilted, worn, partly hidden by the board or
by the next book. Qwen4-35B (4-bit) on one RTX 3090:

| 316 spines found | |
|---|---|
| right book, confirmed by a catalogue | **255** |
| turned into a question instead of a guess | **54** |
| wrong book in the library | **0** |
| not checkable (too little visible for a human, too) | 7 |

Of the 300 spines counted by hand, 9 were not noticed at all, and a few were seen twice. Reading and checking took 2 to 5 minutes per photo (65 to 93 spines). The rules were developed on this shelf, so expect a few more
questions, and now and then a wrong book, on yours.

How well are answers understood? 34 sloppy replies such as *"nope, none of those, it's frau jenny treibel"*, *"first name is wrong, title is right"* or *"sold it"*: all 34 did the right thing.

## Honest limits

- It needs a capable vision model. Small ones read big titles and miss the rest.
- Handwritten, foil-stamped or very thin spines become questions. So does a book that no catalogue knows.
- Catalogues: very good for German books, good for English ones, thin elsewhere. Another catalogue is one function in `app/catalog.py`.
- The web pages have no login. Keep them in your home network.
- Languages of the interface: English and German.

## Settings, development

All settings are in [`.env.example`](.env.example). For AI agents there is [`AGENTS.md`](AGENTS.md) with installation steps and a map of the code.
Tests run offline: `cd tests && python3 -m unittest`.

Book data: [Deutsche Nationalbibliothek](https://www.dnb.de) (metadata CC0), [Open Library](https://openlibrary.org) and, for the search, [Wikipedia](https://www.wikipedia.org) (CC BY-SA). BookHawk caches answers, spaces its requests
(Open Library: one per second) and pauses when a site asks it to. For more self-hosted Hermes building blocks (memory, mail, archive, sleep mode) see
[hermes-improvement-kit](https://github.com/michaelzm/hermes-improvement-kit).

MIT license.
