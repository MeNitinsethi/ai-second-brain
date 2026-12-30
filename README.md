# AI Second Brain

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MeNitinsethi/ai-second-brain/blob/main/notebook.ipynb)

A personal note store that finds things for you: capture notes with tags,
search them by meaning of their words, see which notes are related as a
graph, and get a daily digest of what you captured and what is worth
revisiting. Plain JSON storage you own, fully offline.

## The story, in plain words

**Why this is used.** Everyone collects ideas — in notebooks, chats and
screenshots — and then cannot find them when they matter. Folders force one
home per note, but ideas belong to many topics at once. A second brain
solves this by *connecting* notes: search works even when you forget the
exact title, and related notes surface connections you did not file.

**Where else it is usable.** A teacher's lesson-idea bank, a researcher's
paper notes, a founder's product ideas, a student's revision system, or a
team's shared knowledge base with a digest for stand-ups.

**How Nitin can explain he worked on it.** "Notes are indexed with TF-IDF
over title, tags and body, with title and tags weighted double because they
are the strongest signals. Search is cosine similarity, related notes are
each note's nearest neighbours, and graph edges are every pair above a
similarity threshold — the same maths behind recommendation systems, in
miniature. The daily digest closes the loop: new captures, top tags, and
the oldest notes suggested for review, because a second brain only works
if you revisit it. Storage is one JSON file, so there is no vendor lock-in."

## Architecture

```
add_note(title, body, tags, date) -> JSON-serialisable store
  -> TF-IDF index (title/tags weighted x2)
  -> search(query)        ranked notes
  -> related(note_id)     nearest neighbours
  -> graph_edges()        linked pairs above threshold
  -> daily_digest(date)   new notes + top tags + review suggestions
```

- `src/second_brain.py` — `Note`, `SecondBrain` (capture, search, related,
  graph, digest, save/load), sample notes and demo.
- `tests/test_second_brain.py` — 8 tests (search ranking, related notes,
  tags, digest, save/load round trip).
- `notebook.ipynb` — guided walkthrough with a tag chart.

## Run it

```bash
pip install -r requirements.txt   # numpy only
python3 -m src.second_brain       # demo: search, related, graph, digest
python3 -m unittest discover -s tests -v
```

```python
from src.second_brain import SecondBrain
brain = SecondBrain()
brain.add_note("RAG chunking", "Overlap keeps context.", ["ml", "rag"])
print(brain.search("chunking context")[0].note.title)
brain.save("my_brain.json")
```

## Honest limits

TF-IDF connects notes that share words; true synonyms need embeddings,
which can replace the index later without changing the API. The digest
suggests review by age — a spaced-repetition schedule is a natural next
step.

## Inspiration credit

Project idea inspired by the "30 AI Projects" list by Instagram
[@jaggs.hq](https://www.instagram.com/jaggs.hq), credited as a reference
only. All code here is original, written for Unwrapping AI.
