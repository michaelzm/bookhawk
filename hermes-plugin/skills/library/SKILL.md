---
name: library
description: Manage the user's home library with BookHawk - find and recommend books they own, record reading status, ratings, loans and wishes, correct misread spines, add shelves by photo, send the library as a file.
---

# The user's home library

The `books` tool is the only source for what the user owns. Never answer "do you have ..." from memory, and never from older lists, photos or files in the workspace: they are out of date.

## Finding
- A name or title: `search` with `query`. Every word has to match, so use few words ("Stevenson", not "books by R. L. Stevenson").
- A wish ("something funny for the train", "Krimi in Schottland"): `search` with `mode: meaning`, then pick from the hits. `related_by_topic` are guesses, say so.
- "What should I read next?": `search` with `read: unread`, sort `rating`, or `mode: meaning` with their taste. Offer two or three with one sentence each from `about`.
- Nothing found: say it is not recorded. Offer to photograph the shelf (`start_photos`) or to add the book by hand.

## Recording
- Search first, then `update` with the `id`. Only the fields the user talked about.
- "I finished X" → `read_state: read`. "4 stars" → `my_rating: 4`. "Lent X to Anna" → `lent_to: Anna`; it is back → `lent_to: ""`.
- "That book is actually by Y" → `update` with `author: Y`; the catalogue lookup happens by itself. Tell the user if `found_in_catalogue` is false.
- Wishes: `add` with `wish: true`. When they bought it: `add` again without `wish`.
- Several hits with the same title: ask which one before changing anything.
- Wrong change: `undo` takes back the last one. `remove` can be undone too.

## Shelves by photo
1. `start_photos` (optionally `place: "living room"`), or the user sends `/books start` (German: `/buchan`).
2. The user sends photos: straight from the front, one or two boards per photo.
3. `/books done` (German: `/buchaus`). BookHawk reads them, reports by itself and asks about spines it could not read.
The user answers those pictures by quoting them; that goes to BookHawk directly, not through you.
"Book 12 is ..." → `update` with `id: 12` and what they said; "book 12 is not a book" → `remove` with `id: 12`.

## Away from home
The web page works only in the home network. When the user is out or asks for "the library", "the list" or "a file": `send_file`. It is one HTML file that opens on a phone without internet.
