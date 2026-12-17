"""Text-to-bytes normalizers predicted by an INT.

Each INT normalizer class corresponds to a reference tokenizer's (normalizer, pre-tokenizer, decoder, added tokens).
Applying it yields the byte string the reference tokenizer's vocabulary actually matches against, e.g. with
GPT-2's byte-level alphabet or Metaspace marks already mapped back to raw bytes. This is a stock-`tokenizers`
re-implementation of the upstream fork's `normalized_bytes`.
"""

import json
import re
from typing import Any

from tokenizers import Tokenizer

_ENVELOPE = {
    "version": "1.0",
    "truncation": None,
    "padding": None,
    "added_tokens": [],
    "normalizer": None,
    "pre_tokenizer": None,
    "post_processor": None,
    "decoder": None,
    "model": {"type": "WordLevel", "vocab": {}, "unk_token": "<unk>"},
}


def _gpt2_char_to_byte() -> dict[str, int]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_CHAR_TO_BYTE = _gpt2_char_to_byte()


def _apply_replace_spec(token: str, spec: dict[str, Any]) -> str:
    pattern = spec["pattern"]
    content = spec["content"]
    if "String" in pattern:
        return token.replace(pattern["String"], content)
    return re.sub(pattern["Regex"], content, token)


def _parse_byte_fallback(token: str) -> bytes | None:
    if len(token) == 6 and token.startswith("<0x") and token.endswith(">"):
        return bytes([int(token[3:5], 16)])
    return None


def _decode_single_token_to_bytes(token: str, decoder_spec: dict[str, Any] | None, decoder) -> bytes:
    """Equivalent of the `tokenizers` fork's `Decoder::decode_single_token_to_bytes`."""
    if decoder_spec is None:
        return token.encode("utf-8")

    dtype = decoder_spec["type"]
    if dtype == "ByteLevel":
        if all(ch in _CHAR_TO_BYTE for ch in token):
            return bytes(_CHAR_TO_BYTE[ch] for ch in token)
        return token.encode("utf-8")

    if dtype == "ByteFallback":
        byte = _parse_byte_fallback(token)
        return byte if byte is not None else token.encode("utf-8")

    if dtype == "WordPiece":
        prefix = decoder_spec.get("prefix", "##")
        if token.startswith(prefix):
            return token[len(prefix) :].encode("utf-8")
        return b" " + token.encode("utf-8")

    if dtype == "Metaspace":
        return token.replace(decoder_spec.get("replacement", "\u2581"), " ").encode("utf-8")

    if dtype == "Sequence":
        decoders = decoder_spec["decoders"]
        fallback_idx = next((i for i, d in enumerate(decoders) if d["type"] == "ByteFallback"), None)
        if fallback_idx is not None:
            cur = token
            for d in decoders[:fallback_idx]:
                if d["type"] == "Replace":
                    cur = _apply_replace_spec(cur, d)
            byte = _parse_byte_fallback(cur)
            if byte is not None:
                return byte
            for d in decoders[fallback_idx + 1 :]:
                if d["type"] == "Metaspace":
                    cur = cur.replace(d.get("replacement", "\u2581"), " ")
                elif d["type"] == "Replace":
                    cur = _apply_replace_spec(cur, d)
            return cur.encode("utf-8")

    return decoder.decode([token]).encode("utf-8")


class _AddedTokenMatcher:
    """Leftmost-longest matcher for Hugging Face added tokens, honouring single_word/lstrip/rstrip."""

    def __init__(self, tokens: list[dict[str, Any]]):
        self.children: list[dict[str, int]] = [{}]
        self.payload: list[dict[str, Any] | None] = [None]
        for tok in tokens:
            node = 0
            for ch in tok["content"]:
                nxt = self.children[node].get(ch)
                if nxt is None:
                    nxt = len(self.children)
                    self.children[node][ch] = nxt
                    self.children.append({})
                    self.payload.append(None)
                node = nxt
            if self.payload[node] is None:
                self.payload[node] = tok

    @staticmethod
    def _is_word_char(ch: str) -> bool:
        return ch.isalnum() or ch == "_"

    def split(self, text: str) -> list[tuple[str, dict[str, Any] | None]]:
        n = len(text)
        out: list[tuple[str, dict[str, Any] | None]] = []
        plain_start = 0
        i = 0
        while i < n:
            node = 0
            best_end = -1
            best_tok = None
            j = i
            while j < n:
                nxt = self.children[node].get(text[j])
                if nxt is None:
                    break
                node = nxt
                j += 1
                tok = self.payload[node]
                if tok is None:
                    continue
                if tok["single_word"] and (
                    (i > 0 and self._is_word_char(text[i - 1])) or (j < n and self._is_word_char(text[j]))
                ):
                    continue
                best_end, best_tok = j, tok
            if best_tok is None:
                i += 1
                continue
            start, end = i, best_end
            if best_tok["lstrip"]:
                while start > plain_start and text[start - 1].isspace():
                    start -= 1
            if best_tok["rstrip"]:
                while end < n and text[end].isspace():
                    end += 1
            if start > plain_start:
                out.append((text[plain_start:start], None))
            out.append((text[start:end], best_tok))
            plain_start = i = end
        if plain_start < n:
            out.append((text[plain_start:], None))
        return out


def _spec(value: Any) -> Any:
    return json.loads(value) if isinstance(value, str) else value


class INTNormalizer:
    """One INT normalizer class, built from a `normalizers.json.gz` entry."""

    def __init__(self, entry: dict[str, Any]):
        self.entry = entry
        norm_spec = _spec(entry["normalizer"])
        self._pre_spec = _spec(entry["pre_tokenizer"])
        self._dec_spec = _spec(entry["decoder"])
        added = [
            {"id": idx, "special": False, "single_word": False, "lstrip": False, "rstrip": False, "normalized": True}
            | tok
            for idx, tok in enumerate(_spec(entry["added_tokens"]) or [])
        ]

        self._tokenizer = Tokenizer.from_str(
            json.dumps(
                _ENVELOPE
                | {
                    "normalizer": norm_spec,
                    "pre_tokenizer": self._pre_spec,
                    "decoder": self._dec_spec,
                    "added_tokens": added,
                }
            )
        )
        normalizer = self._tokenizer.normalizer
        unnormalized = [t for t in added if not t["normalized"]]
        # Added tokens with normalized=True are matched against the already-normalized text.
        normalized = [
            t | {"content": normalizer.normalize_str(t["content"]) if normalizer is not None else t["content"]}
            for t in added
            if t["normalized"]
        ]
        self._unnormalized_matcher = _AddedTokenMatcher(unnormalized) if unnormalized else None
        self._normalized_matcher = _AddedTokenMatcher([t for t in normalized if t["content"]]) if normalized else None

    def __call__(self, text: str) -> bytes:
        if not text:
            return b""
        normalizer = self._tokenizer.normalizer
        pre_tokenizer = self._tokenizer.pre_tokenizer
        decoder = self._tokenizer.decoder

        stage1 = self._unnormalized_matcher.split(text) if self._unnormalized_matcher else [(text, None)]
        stage2: list[tuple[str, dict[str, Any] | None]] = []
        for seg, tok in stage1:
            if tok is not None:
                stage2.append((seg, tok))
                continue
            normed = normalizer.normalize_str(seg) if normalizer is not None else seg
            if not normed:
                continue
            stage2.extend(self._normalized_matcher.split(normed) if self._normalized_matcher else [(normed, None)])

        # Metaspace(prepend_scheme="first") only prepends the mark to the first split of the whole input.
        first_mark: str | None = None
        if self._pre_spec is not None and self._pre_spec["type"] == "Metaspace":
            if self._pre_spec.get("prepend_scheme") == "first":
                first_mark = self._pre_spec.get("replacement", "\u2581")

        out = bytearray()
        for seg_idx, (seg, tok) in enumerate(stage2):
            if tok is not None:
                out.extend(_decode_single_token_to_bytes(tok["content"], self._dec_spec, decoder))
                continue
            if pre_tokenizer is None:
                pieces = [seg]
            else:
                pieces = [p for p, _ in pre_tokenizer.pre_tokenize_str(seg)]
                if (
                    first_mark is not None
                    and seg_idx > 0
                    and pieces
                    and not seg.startswith((" ", first_mark))
                    and pieces[0].startswith(first_mark)
                ):
                    pieces[0] = pieces[0][len(first_mark) :]
            for piece in pieces:
                out.extend(_decode_single_token_to_bytes(piece, self._dec_spec, decoder))
        return bytes(out)
