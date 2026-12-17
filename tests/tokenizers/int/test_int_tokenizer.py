import numpy as np
import pytest
import torch

from script_bpe.tokenizers.int import INTNormalizer, INTTokenizer
from script_bpe.tokenizers.int.model import INTConfig, INTModel

BYTES = [bytes([b]) for b in range(256)]


def make_tokenizer(extra: dict[bytes, tuple[float, list[float], list[float]]], ctx_dim: int = 2) -> INTTokenizer:
    vocab = BYTES + list(extra)
    scores = np.array([-1.0] * 256 + [v[0] for v in extra.values()])
    k1 = np.array([[0.0] * ctx_dim] * 256 + [v[1] for v in extra.values()])
    k2 = np.array([[0.0] * ctx_dim] * 256 + [v[2] for v in extra.values()])
    return INTTokenizer(vocab, scores, k1, k2, None, None, None, max_token_length=8)


def test_viterbi_prefers_higher_total_score():
    tok = make_tokenizer({b"ab": (-1.5, [0, 0], [0, 0]), b"abc": (-2.5, [0, 0], [0, 0])})
    # "ab"+"c" costs -2.5 and "abc" costs -2.5: the tie goes to the shorter last token.
    assert tok.tokenize("abc") == [b"ab", b"c"]
    assert tok.tokenize("abcd") == [b"ab", b"c", b"d"]
    tok = make_tokenizer({b"ab": (-1.5, [0, 0], [0, 0]), b"abc": (-2.0, [0, 0], [0, 0])})
    assert tok.tokenize("abc") == [b"abc"]


def test_context_term_uses_longest_token_ending_at_start():
    tok = make_tokenizer({b"xy": (-1.5, [0, 0], [1.0, 0.0]), b"zw": (-2.5, [5.0, 0.0], [0, 0])})
    # "xy" ends where "zw" starts, so zw gets +5 and xy+zw (-1.5 + 2.5 = 1.0) beats x+y+zw (-2 + 2.5 = 0.5).
    assert tok.tokenize("xyzw") == [b"xy", b"zw"]
    # Without that context zw scores -2.5 against -2 for z+w.
    assert tok.tokenize("zw") == [b"z", b"w"]


def test_save_load_roundtrip(tmp_path):
    tok = make_tokenizer({b"ab": (-1.5, [0.1, 0.2], [0.3, 0.4]), "é".encode(): (-0.9, [0, 0], [0, 0])})
    tok.save(tmp_path)
    loaded = INTTokenizer.load(tmp_path)
    text = "abab é café ab"
    assert loaded.vocab == tok.vocab
    assert loaded.encode(text) == tok.encode(text)
    assert loaded.decode(loaded.encode(text)) == text


def test_normalizer_byte_level_and_added_tokens():
    entry = {
        "normalizer": {"type": "NFKC"},
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": True},
        "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
        "added_tokens": [{"content": "<|eot|>", "special": True, "normalized": False}],
    }
    norm = INTNormalizer(entry)
    # NFKC folds the full-width A; the byte-level alphabet is mapped back to raw bytes.
    assert norm("Ａ b") == b"A b"
    assert norm("é") == "é".encode()
    assert norm("hi<|eot|>") == b"hi<|eot|>"


@pytest.fixture(scope="module")
def tiny_model():
    torch.manual_seed(0)
    cfg = INTConfig(
        hidden_size=16,
        num_layers=2,
        ffn_dim=32,
        mixer_state_size=8,
        tok_emb_size=4,
        maxlen=16,
        boundary_conv_kernel=16,
        ctx_dim=2,
        logit_bias=1.5,
        rms_norm_eps=1e-8,
        num_tokenizers=3,
        num_normalizers=1,
        tokenizer_names=["a", "b", "c"],
        normalizers_file="unused",
    )
    entry = {"normalizer": None, "pre_tokenizer": None, "decoder": None, "added_tokens": []}
    return INTModel(cfg, [entry]).eval()


def test_bfs_reconstruction_covers_all_bytes_and_roundtrips(tiny_model):
    tok = tiny_model.from_embedding(tiny_model.to_embedding("a"), max_depth=3, max_width=500)
    assert set(BYTES) <= set(tok.vocab)
    assert len(tok.vocab) == len(set(tok.vocab))
    assert tok.vocab_size > 256
    text = "Hello wörld 世界\n\x00\xff".encode("utf-8", errors="surrogateescape").decode("utf-8", errors="ignore")
    assert tok.decode(tok.encode(text)) == text
    # Any byte string is encodable, including invalid UTF-8.
    raw = bytes(range(256))
    assert tok.decode_bytes(tok.encode_bytes(raw)) == raw
