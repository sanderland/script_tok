"""Static subword tokenizer materialised from an Implicit Neural Tokenizer embedding.

Segmentation is the Uni-context-gram of Minixhofer et al. (arXiv:2612.26601): a Unigram-style Viterbi where the
score of token t starting at byte j is `s(t) + k1(t) . k2(u)`, with u the longest vocabulary token ending at j.
No neural network is needed once the vocabulary and its (s, k1, k2) readouts have been reconstructed.
"""

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from script_bpe.tokenizers.int.normalizer import INTNormalizer

NEG_INF = -1e9


class INTTokenizer:
    def __init__(
        self,
        vocab: list[bytes],
        scores: np.ndarray,
        k1: np.ndarray,
        k2: np.ndarray,
        normalizer: INTNormalizer | None,
        normalizer_id: int | None,
        embedding: np.ndarray | None,
        max_token_length: int,
        name: str | None = None,
    ):
        assert len(vocab) == len(scores) == len(k1) == len(k2)
        assert k1.shape == k2.shape
        self.vocab = vocab
        self.scores = np.ascontiguousarray(scores, dtype=np.float32)
        self.k1 = np.ascontiguousarray(k1, dtype=np.float32)
        self.k2 = np.ascontiguousarray(k2, dtype=np.float32)
        self.normalizer = normalizer
        self.normalizer_id = normalizer_id
        self.embedding = embedding
        self.max_token_length = max_token_length
        self.name = name

        self._children: list[dict[int, int]] = [{}]
        self._token_at: list[int] = [-1]
        for tid, tok in enumerate(vocab):
            if not tok or len(tok) > max_token_length:
                continue
            node = 0
            for b in tok:
                nxt = self._children[node].get(b)
                if nxt is None:
                    nxt = len(self._children)
                    self._children[node][b] = nxt
                    self._children.append({})
                    self._token_at.append(-1)
                node = nxt
            # Duplicate surfaces resolve to the smallest id.
            if self._token_at[node] == -1:
                self._token_at[node] = tid

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def __len__(self) -> int:
        return len(self.vocab)

    def normalize(self, text: str) -> bytes:
        return self.normalizer(text) if self.normalizer is not None else text.encode("utf-8")

    def _edges_by_end(self, data: bytes) -> list[list[tuple[int, int]]]:
        """Vocabulary matches as (start, token id), grouped by end offset, ascending token length."""
        n = len(data)
        edges: list[list[tuple[int, int]]] = [[] for _ in range(n + 1)]
        # Descending start means each end's list is ordered by ascending length, so [-1] is the longest.
        for start in range(n - 1, -1, -1):
            node = 0
            for pos in range(start, min(n, start + self.max_token_length)):
                node = self._children[node].get(data[pos])
                if node is None:
                    break
                tid = self._token_at[node]
                if tid != -1:
                    edges[pos + 1].append((start, tid))
        return edges

    def encode_bytes(self, data: bytes) -> list[int]:
        n = len(data)
        edges = self._edges_by_end(data)
        ctx = np.zeros((n + 1, self.k2.shape[1]), dtype=np.float32)
        for end in range(1, n + 1):
            if edges[end]:
                ctx[end] = self.k2[edges[end][-1][1]]

        best = np.full(n + 1, NEG_INF, dtype=np.float32)
        best[0] = 0.0
        prev = np.zeros(n + 1, dtype=np.int64)
        prev_tid = np.full(n + 1, -1, dtype=np.int64)
        for end in range(1, n + 1):
            if not edges[end]:
                continue
            starts = np.fromiter((s for s, _ in edges[end]), dtype=np.int64)
            tids = np.fromiter((t for _, t in edges[end]), dtype=np.int64)
            psi = self.scores[tids] + np.einsum("ed,ed->e", self.k1[tids], ctx[starts])
            cand = best[starts] + psi
            # argmax keeps the first maximum, i.e. the shortest token on ties.
            i = int(np.argmax(cand))
            best[end], prev[end], prev_tid[end] = cand[i], starts[i], tids[i]

        ids: list[int] = []
        cur = n
        while cur > 0:
            if prev_tid[cur] < 0:
                raise ValueError(f"No vocabulary token ends at byte offset {cur}")
            ids.append(int(prev_tid[cur]))
            cur = int(prev[cur])
        ids.reverse()
        return ids

    def encode(self, text: str) -> list[int]:
        return self.encode_bytes(self.normalize(text))

    def tokenize(self, text: str) -> list[bytes]:
        return [self.vocab[i] for i in self.encode(text)]

    def decode_bytes(self, ids: Sequence[int]) -> bytes:
        return b"".join(self.vocab[i] for i in ids)

    def decode(self, ids: Sequence[int], errors: str = "replace") -> str:
        return self.decode_bytes(ids).decode("utf-8", errors=errors)

    def save(self, directory: str | Path) -> None:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path / "tokenizer_arrays.npz",
            vocab_blob=np.frombuffer(b"".join(self.vocab), dtype=np.uint8),
            vocab_lengths=np.asarray([len(t) for t in self.vocab], dtype=np.int32),
            scores=self.scores,
            k1=self.k1,
            k2=self.k2,
            **({"embedding": self.embedding} if self.embedding is not None else {}),
        )
        (path / "tokenizer_metadata.json").write_text(
            json.dumps(
                {
                    "name": self.name,
                    "max_token_length": self.max_token_length,
                    "normalizer_id": self.normalizer_id,
                    "normalizer_entry": self.normalizer.entry if self.normalizer is not None else None,
                },
                indent=2,
            )
        )

    @classmethod
    def load(cls, directory: str | Path) -> "INTTokenizer":
        path = Path(directory)
        meta = json.loads((path / "tokenizer_metadata.json").read_text())
        with np.load(path / "tokenizer_arrays.npz") as z:
            blob = z["vocab_blob"].tobytes()
            offsets = np.concatenate([[0], np.cumsum(z["vocab_lengths"])])
            vocab = [blob[a:b] for a, b in zip(offsets[:-1], offsets[1:])]
            embedding = z["embedding"] if "embedding" in z else None
            return cls(
                vocab=vocab,
                scores=z["scores"],
                k1=z["k1"],
                k2=z["k2"],
                normalizer=INTNormalizer(meta["normalizer_entry"]) if meta["normalizer_entry"] is not None else None,
                normalizer_id=meta["normalizer_id"],
                embedding=embedding,
                max_token_length=meta["max_token_length"],
                name=meta["name"],
            )
