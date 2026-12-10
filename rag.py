"""RAG (Retrieval-Augmented Generation) module for the Kurinji Tiffin Service agent.

Provides:
  - STOPWORDS: 34-word set used by tokenize()
  - tokenize(text): lowercase word tokens with stopwords removed
  - load_chunks(docs_dir): split every .md file in docs/ into paragraph chunks
  - PolicySearch: BM25-based search over those chunks
  - main(argv): CLI entry point – python rag.py "<question>"
"""

import math
import os
import re
import sys

# ---------------------------------------------------------------------------
# 34-word stop-word set (exactly as specified in the assessment)
# ---------------------------------------------------------------------------
STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "to", "of", "and", "or",
    "in", "on", "for", "my", "i", "me", "you", "your", "we", "our",
    "it", "this", "that", "do", "does", "what", "how", "can", "with",
    "be", "if", "at", "by", "from",
}


def tokenize(text):
    """Return a list of lowercase alphanumeric tokens with stopwords removed."""
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [t for t in tokens if t not in STOPWORDS]


def load_chunks(docs_dir="docs"):
    """Read every .md file in docs_dir (sorted by filename, UTF-8).

    Split each file at blank lines, strip each block, skip empty blocks and
    blocks whose first non-whitespace character is '#' (headings).

    Returns a list of dicts:
        {"id": "<filename>#<n>", "source": "<filename>", "text": "<block>"}
    where n counts from 1 within each file.
    """
    chunks = []
    filenames = sorted(f for f in os.listdir(docs_dir) if f.endswith(".md"))
    for filename in filenames:
        path = os.path.join(docs_dir, filename)
        with open(path, encoding="utf-8") as fh:
            text = fh.read()
        blocks = re.split(r"\n\s*\n", text)
        chunk_num = 0
        for block in blocks:
            block = block.strip()
            if not block:
                continue
            if block.startswith("#"):
                continue
            chunk_num += 1
            chunks.append({
                "id": f"{filename}#{chunk_num}",
                "source": filename,
                "text": block,
            })
    return chunks


# ---------------------------------------------------------------------------
# BM25 search
# ---------------------------------------------------------------------------

class PolicySearch:
    """BM25-based search over the KTS policy documents.

    Parameters: k1 = 1.5, b = 0.75  (standard BM25 defaults)
    """

    K1 = 1.5
    B = 0.75

    def __init__(self, docs_dir="docs"):
        self.chunks = load_chunks(docs_dir)
        # Pre-compute tokenised chunks and document-frequency table
        self._tok_chunks = [tokenize(c["text"]) for c in self.chunks]
        self._avgdl = (
            sum(len(t) for t in self._tok_chunks) / len(self._tok_chunks)
            if self._tok_chunks else 1.0
        )
        # df[word] = number of chunks that contain word
        self._df = {}
        for tok_list in self._tok_chunks:
            for word in set(tok_list):
                self._df[word] = self._df.get(word, 0) + 1

    def search(self, query, k=3):
        """Score every chunk with BM25 and return the top-k results.

        Returns a list of dicts with keys: id, source, text, score.
        Ordering: highest score first; ties broken by id A–Z.
        Chunks with score == 0 are never returned.
        Scores are rounded to 3 decimal places.
        """
        query_words = set(tokenize(query))   # each DIFFERENT query word scored once
        N = len(self.chunks)
        k1 = self.K1
        b = self.B
        avgdl = self._avgdl

        scored = []
        for idx, (chunk, tok_list) in enumerate(zip(self.chunks, self._tok_chunks)):
            dl = len(tok_list)
            score = 0.0
            for word in query_words:
                if word not in self._df:
                    continue
                tf = tok_list.count(word)
                if tf == 0:
                    continue
                df = self._df[word]
                idf = math.log(1 + (N - df + 0.5) / (df + 0.5))
                score += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))
            if score > 0:
                scored.append((round(score, 3), chunk["id"], chunk))

        # Sort: highest score first, then id A–Z for ties
        scored.sort(key=lambda x: (-x[0], x[1]))

        results = []
        for score, _, chunk in scored[:k]:
            results.append({
                "id": chunk["id"],
                "source": chunk["source"],
                "text": chunk["text"],
                "score": round(score, 3),
            })
        return results


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main(argv=None):
    """python rag.py "<question>"  – prints one line per result.

    With no question prints a usage line to stderr and returns 1.
    """
    if argv is None:
        argv = sys.argv[1:]

    if not argv:
        print("Usage: python rag.py \"<question>\"", file=sys.stderr)
        return 1

    query = argv[0]
    ps = PolicySearch()
    results = ps.search(query)
    for r in results:
        preview = r["text"][:70].replace("\n", " ")
        print(f"{r['score']:.3f} {r['id']} {preview}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
