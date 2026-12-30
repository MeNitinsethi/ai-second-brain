"""AI second brain: a personal note store that finds things for you.

Notes carry tags and a date. Search and "related notes" use TF-IDF cosine
similarity over titles, bodies and tags, so a note can be found by meaning
of its words rather than by remembering its exact title. A daily digest
summarises what was captured on a day and suggests older notes to revisit.
Storage is a plain JSON file you own; everything runs offline.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional, Union

import numpy as np

STOPWORDS = {"a", "an", "the", "and", "or", "of", "to", "in", "on", "for",
             "is", "are", "with", "by", "at", "from", "it", "this", "that"}
_TOKEN = re.compile(r"[a-z0-9][a-z0-9-]*")


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


@dataclass
class Note:
    id: int
    title: str
    body: str
    tags: list[str] = field(default_factory=list)
    created: str = "2026-12-30"  # ISO date, YYYY-MM-DD

    @property
    def searchable_text(self) -> str:
        # Title and tags count twice: they are the strongest signals.
        return f"{self.title} {self.title} {' '.join(self.tags)} " \
               f"{' '.join(self.tags)} {self.body}"


@dataclass
class ScoredNote:
    note: Note
    score: float


@dataclass
class Digest:
    date: str
    new_notes: list[Note] = field(default_factory=list)
    top_tags: list[tuple[str, int]] = field(default_factory=list)
    review_suggestions: list[Note] = field(default_factory=list)

    def to_text(self) -> str:
        lines = [f"Daily digest for {self.date}",
                 f"New notes: {len(self.new_notes)}"]
        lines += [f"  - {n.title} [{', '.join(n.tags)}]" for n in self.new_notes]
        if self.top_tags:
            lines.append("Top tags: " + ", ".join(
                f"{tag} ({count})" for tag, count in self.top_tags))
        if self.review_suggestions:
            lines.append("Worth revisiting:")
            lines += [f"  - {n.title} (from {n.created})"
                      for n in self.review_suggestions]
        return "\n".join(lines)


class SecondBrain:
    """Note store with TF-IDF search, related-note graph and digests."""

    def __init__(self) -> None:
        self.notes: dict[int, Note] = {}
        self._next_id = 1
        self._vocabulary: dict[str, int] = {}
        self._idf = np.zeros(0)
        self._matrix = np.zeros((0, 0))
        self._order: list[int] = []
        self._dirty = False

    # -- capture --------------------------------------------------------
    def add_note(self, title: str, body: str,
                 tags: Optional[list[str]] = None,
                 created: str = "2026-12-30") -> Note:
        if not title.strip():
            raise ValueError("a note needs a title")
        note = Note(id=self._next_id, title=title.strip(), body=body.strip(),
                    tags=sorted({t.strip().lower() for t in (tags or []) if t.strip()}),
                    created=created)
        self.notes[note.id] = note
        self._next_id += 1
        self._dirty = True
        return note

    def get(self, note_id: int) -> Note:
        return self.notes[note_id]

    def __len__(self) -> int:
        return len(self.notes)

    def notes_with_tag(self, tag: str) -> list[Note]:
        tag = tag.strip().lower()
        return [n for n in self.notes.values() if tag in n.tags]

    def all_tags(self) -> Counter:
        return Counter(tag for n in self.notes.values() for tag in n.tags)

    # -- TF-IDF core ----------------------------------------------------
    def _ensure_index(self) -> None:
        if not self._dirty:
            return
        self._order = sorted(self.notes)
        tokenised = [tokenize(self.notes[i].searchable_text) for i in self._order]
        vocab = sorted({t for toks in tokenised for t in toks})
        self._vocabulary = {t: i for i, t in enumerate(vocab)}
        doc_freq = Counter(t for toks in tokenised for t in set(toks))
        n_docs = max(len(self._order), 1)
        self._idf = np.array([math.log((1 + n_docs) / (1 + doc_freq[t])) + 1.0
                              for t in vocab])
        matrix = np.zeros((len(self._order), len(vocab)))
        for row, toks in enumerate(tokenised):
            for tok, count in Counter(toks).items():
                matrix[row, self._vocabulary[tok]] = count
        if matrix.size:
            matrix = matrix * self._idf
            norms = np.linalg.norm(matrix, axis=1, keepdims=True)
            self._matrix = matrix / np.where(norms == 0, 1.0, norms)
        else:
            self._matrix = matrix
        self._dirty = False

    def _vectorise(self, text: str) -> np.ndarray:
        vec = np.zeros(len(self._vocabulary))
        for tok, count in Counter(tokenize(text)).items():
            if tok in self._vocabulary:
                vec[self._vocabulary[tok]] = count
        vec = vec * self._idf if vec.size else vec
        norm = np.linalg.norm(vec)
        return vec / norm if norm else vec

    # -- recall ---------------------------------------------------------
    def search(self, query: str, top_k: int = 5) -> list[ScoredNote]:
        self._ensure_index()
        if not self._order or top_k <= 0:
            return []
        scores = self._matrix @ self._vectorise(query)
        order = np.argsort(scores)[::-1][:top_k]
        return [ScoredNote(self.notes[self._order[i]], float(scores[i]))
                for i in order if scores[i] > 0]

    def related(self, note_id: int, top_k: int = 3,
                min_score: float = 0.05) -> list[ScoredNote]:
        """Notes most similar to the given note (its graph neighbours)."""
        self._ensure_index()
        if note_id not in self.notes:
            raise KeyError(f"no note with id {note_id}")
        row = self._order.index(note_id)
        scores = self._matrix @ self._matrix[row]
        ranked = sorted(((float(scores[i]), self._order[i])
                         for i in range(len(self._order))
                         if self._order[i] != note_id), reverse=True)
        return [ScoredNote(self.notes[nid], score)
                for score, nid in ranked[:top_k] if score >= min_score]

    def graph_edges(self, min_score: float = 0.15) -> list[tuple[int, int, float]]:
        """All note pairs similar enough to be linked in a graph view."""
        self._ensure_index()
        edges = []
        for i, note_id in enumerate(self._order):
            for hit in self.related(note_id, top_k=len(self._order),
                                    min_score=min_score):
                if note_id < hit.note.id:
                    edges.append((note_id, hit.note.id, round(hit.score, 3)))
        return edges

    def daily_digest(self, date: str, review_count: int = 2) -> Digest:
        new_notes = [n for n in self.notes.values() if n.created == date]
        older = sorted((n for n in self.notes.values() if n.created < date),
                       key=lambda n: n.created)
        return Digest(date=date, new_notes=new_notes,
                      top_tags=self.all_tags().most_common(5),
                      review_suggestions=older[:review_count])

    # -- persistence ----------------------------------------------------
    def save(self, path: Union[str, Path]) -> None:
        data = {"next_id": self._next_id,
                "notes": [asdict(self.notes[i]) for i in sorted(self.notes)]}
        Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Union[str, Path]) -> "SecondBrain":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        brain = cls()
        for raw in data["notes"]:
            note = Note(**raw)
            brain.notes[note.id] = note
        brain._next_id = data.get("next_id", max(brain.notes, default=0) + 1)
        brain._dirty = True
        return brain


def sample_brain() -> SecondBrain:
    brain = SecondBrain()
    brain.add_note("Gradient boosting intuition",
                   "Trees correct the errors of earlier trees; a small "
                   "learning rate with many trees usually generalises best.",
                   ["ml", "teaching"], created="2026-12-28")
    brain.add_note("Reel hook ideas",
                   "Start with the mistake beginners make, then show the "
                   "fix in thirty seconds. Strong hooks lift retention.",
                   ["content", "teaching"], created="2026-12-29")
    brain.add_note("RAG chunking notes",
                   "Overlapping chunks keep context; TF-IDF retrieval with "
                   "citations is a strong offline baseline before embeddings.",
                   ["ml", "rag"], created="2026-12-30")
    brain.add_note("Teaching gradient boosting",
                   "Explain boosting with a team fixing each other's "
                   "mistakes; learners remember the story, then the maths.",
                   ["teaching", "ml"], created="2026-12-30")
    brain.add_note("Weekly review checklist",
                   "Review analytics, plan next week's lessons, and clear "
                   "the idea inbox into projects.",
                   ["productivity"], created="2026-12-30")
    return brain


def demo() -> SecondBrain:
    brain = sample_brain()
    print("Search: 'how to teach boosting'")
    for hit in brain.search("how to teach boosting", top_k=3):
        print(f"  {hit.score:.2f}  {hit.note.title}")
    print("\nRelated to note 1:")
    for hit in brain.related(1):
        print(f"  {hit.score:.2f}  {hit.note.title}")
    print("\nGraph edges:", brain.graph_edges())
    print("\n" + brain.daily_digest("2026-12-30").to_text())
    return brain


if __name__ == "__main__":
    demo()
