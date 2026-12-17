"""PyTorch Implicit Neural Tokenizer (Minixhofer et al., arXiv:2612.26601), inference only.

A byte-level causal GRU/SwiGLU network conditioned on a tokenizer embedding `e`. A breadth-first search over the byte
prefix trie reconstructs the vocabulary F(e) and the Uni-context-gram readouts (s, k1, k2) of G(e). Parameter names
match the released `benjamin/int-*` safetensors checkpoints.
"""

import gzip
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from script_bpe.tokenizers.int.normalizer import INTNormalizer
from script_bpe.tokenizers.int.tokenizer import INTTokenizer

MAX_VOCAB_SIZE = 262_144
MAX_WIDTH = 131_072


@dataclass(frozen=True)
class INTConfig:
    hidden_size: int
    num_layers: int
    ffn_dim: int
    mixer_state_size: int
    tok_emb_size: int
    maxlen: int
    boundary_conv_kernel: int
    ctx_dim: int
    logit_bias: float
    rms_norm_eps: float
    num_tokenizers: int
    num_normalizers: int
    tokenizer_names: list[str]
    normalizers_file: str

    @classmethod
    def from_json(cls, path: str | Path) -> "INTConfig":
        raw = json.loads(Path(path).read_text())
        return cls(**{f: raw[f] for f in cls.__dataclass_fields__})


class RMSNorm(nn.Module):
    def __init__(self, size: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        rms = torch.sqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf / rms).to(x.dtype) * (1.0 + self.weight)


class GRUMixer(nn.Module):
    def __init__(self, hidden: int, state: int):
        super().__init__()
        self.i_proj = nn.Linear(hidden, 3 * state, bias=False)
        self.h_proj = nn.Linear(state, 3 * state, bias=False)
        self.o_proj = nn.Linear(state, hidden, bias=False)

    def step(self, x: torch.Tensor, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ir, iz, i_n = self.i_proj(x).chunk(3, dim=-1)
        hr, hz, h_n = self.h_proj(h).chunk(3, dim=-1)
        r = torch.sigmoid(ir + hr)
        z = torch.sigmoid(iz + hz)
        n = torch.tanh(i_n + r * h_n)
        h_new = (1.0 - z) * n + z * h
        return self.o_proj(h_new), h_new


class MLP(nn.Module):
    """SwiGLU followed by the per-layer-embedding gating block."""

    def __init__(self, hidden: int, ffn: int, eps: float):
        super().__init__()
        self.w_gate = nn.Linear(hidden, ffn, bias=False)
        self.w_up = nn.Linear(hidden, ffn, bias=False)
        self.w_down = nn.Linear(ffn, hidden, bias=False)
        self.ple_emb_proj = nn.Linear(hidden, hidden, bias=False)
        self.ple_gate_proj = nn.Linear(hidden, hidden, bias=False)
        self.ple_proj = nn.Linear(hidden, hidden, bias=False)
        self.ple_in_norm = RMSNorm(hidden, eps)
        self.ple_emb_norm = RMSNorm(hidden, eps)

    def forward(self, normed: torch.Tensor, per_layer_embeds: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        mlp_out = self.w_down(F.silu(self.w_gate(normed)) * self.w_up(normed))
        gate = self.ple_gate_proj(self.ple_in_norm(residual + mlp_out))
        up = self.ple_emb_proj(self.ple_emb_norm(per_layer_embeds))
        return mlp_out + self.ple_proj(up * F.silu(gate))


class INTLayer(nn.Module):
    def __init__(self, cfg: INTConfig):
        super().__init__()
        H = cfg.hidden_size
        self.mixer_norm = RMSNorm(H, cfg.rms_norm_eps)
        self.mixer = GRUMixer(H, cfg.mixer_state_size)
        self.linear_y = nn.Linear(H, H, bias=False)
        self.linear_out = nn.Linear(H, H, bias=False)
        self.mlp_norm = RMSNorm(H, cfg.rms_norm_eps)
        self.mlp = MLP(H, cfg.ffn_dim, cfg.rms_norm_eps)

    def step(
        self, x: torch.Tensor, per_layer_embeds: torch.Tensor, state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        normed = self.mixer_norm(x)
        mixer_out, new_state = self.mixer.step(normed, state)
        x = x + self.linear_out(mixer_out * F.silu(self.linear_y(normed)))
        x = x + self.mlp(self.mlp_norm(x), per_layer_embeds, residual=x)
        return x, new_state


class VocabINT(nn.Module):
    def __init__(self, cfg: INTConfig):
        super().__init__()
        self.cfg = cfg
        H = cfg.hidden_size
        self.embedding = nn.Embedding(256, H)
        self.tokenizer_embedding = nn.Embedding(cfg.num_tokenizers, cfg.tok_emb_size)
        self.tokenizer_in_proj = nn.Linear(cfg.tok_emb_size, H, bias=False)
        self.position_embedding = nn.Embedding(cfg.maxlen, H)
        self.layers = nn.ModuleList([INTLayer(cfg) for _ in range(cfg.num_layers)])
        self.final_norm = RMSNorm(H, cfg.rms_norm_eps)
        self.edge_head = nn.Linear(H, 256, bias=False)
        self.is_token_head = nn.Linear(H, 1, bias=False)
        self.normalizer_head = nn.Linear(H, cfg.num_normalizers, bias=False)

    def step_bfs(
        self, byte_ids: torch.Tensor, pos_tok_embed: torch.Tensor, states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """One BFS depth for N frontier nodes: states are [N, num_layers, state]."""
        x = self.embedding(byte_ids) + pos_tok_embed
        per_layer_embeds = x
        new_states = []
        for i, layer in enumerate(self.layers):
            x, s = layer.step(x, per_layer_embeds, states[:, i, :])
            new_states.append(s)
        normed = self.final_norm(x)
        edge_logits = self.cfg.logit_bias + self.edge_head(normed)
        token_logits = self.cfg.logit_bias + self.is_token_head(normed).squeeze(-1)
        return edge_logits, token_logits, x, torch.stack(new_states, dim=1)


class INTModel(nn.Module):
    def __init__(self, cfg: INTConfig, normalizers: list[dict]):
        super().__init__()
        self.cfg = cfg
        self.vocab_int = VocabINT(cfg)
        self.score_head = nn.Linear(cfg.hidden_size, 1 + 2 * cfg.ctx_dim, bias=False)
        self._normalizers = normalizers
        self._normalizer_cache: dict[int, INTNormalizer] = {}
        self._name_to_id = {name: i for i, name in enumerate(cfg.tokenizer_names)}

    @classmethod
    def from_pretrained(cls, repo_or_dir: str, device: str = "cpu") -> "INTModel":
        """Load a `benjamin/int-*` checkpoint from a Hub repo id or a local directory."""

        def fetch(name: str) -> Path:
            local = Path(repo_or_dir) / name
            return local if local.is_dir() or local.is_file() else Path(hf_hub_download(repo_or_dir, name))

        cfg = INTConfig.from_json(fetch("config.json"))
        with gzip.open(fetch(cfg.normalizers_file), "rt", encoding="utf-8") as f:
            normalizers = json.load(f)
        model = cls(cfg, normalizers)
        model.load_state_dict(load_file(str(fetch("model.safetensors"))))
        return model.to(device).eval()

    @property
    def tokenizer_names(self) -> list[str]:
        return self.cfg.tokenizer_names

    def to_embedding(self, tokenizer: str | int) -> torch.Tensor:
        """Embedding of a reference tokenizer, by name or row index."""
        idx = self._name_to_id[tokenizer] if isinstance(tokenizer, str) else tokenizer
        return self.vocab_int.tokenizer_embedding.weight[idx].detach()

    def get_normalizer(self, normalizer_id: int) -> INTNormalizer:
        if normalizer_id not in self._normalizer_cache:
            self._normalizer_cache[normalizer_id] = INTNormalizer(self._normalizers[normalizer_id])
        return self._normalizer_cache[normalizer_id]

    @torch.inference_mode()
    def from_embedding(
        self,
        embedding: torch.Tensor | np.ndarray,
        *,
        max_depth: int = 64,
        score_threshold: float = 0.5,
        max_vocab_size: int = MAX_VOCAB_SIZE,
        max_width: int = MAX_WIDTH,
        batch_size: int = 1024,
        name: str | None = None,
    ) -> INTTokenizer:
        """Reconstruct the static tokenizer (V, T) at tokenizer embedding `embedding` by BFS over the byte trie.

        A prefix survives while its cumulative edge probability stays at or above `score_threshold`. A surviving
        node becomes a token when its cumulative is-token probability does, or when it is a leaf.
        """
        cfg = self.cfg
        assert max_depth <= cfg.maxlen
        w = self.vocab_int.embedding.weight
        emb = torch.as_tensor(embedding, dtype=w.dtype, device=w.device)
        assert emb.shape == (cfg.tok_emb_size,)
        tok_proj = self.vocab_int.tokenizer_in_proj(emb)
        normalizer_id = int(self.vocab_int.normalizer_head(tok_proj).argmax())

        norm_w = self.vocab_int.final_norm.weight.float()
        norm_eps = self.vocab_int.final_norm.eps
        score_w = self.score_head.weight.float()
        device = w.device

        frontier_bytes = torch.arange(256, device=device)
        frontier_scores = torch.ones(256, device=device)
        frontier_states = torch.zeros((256, cfg.num_layers, cfg.mixer_state_size), dtype=w.dtype, device=device)
        frontier_prefixes: list[bytes] = [bytes([b]) for b in range(256)]

        vocab: list[bytes] = []
        readouts: list[np.ndarray] = []
        for depth in range(max_depth):
            if len(frontier_bytes) == 0 or len(vocab) >= max_vocab_size:
                break
            pos_tok = (self.vocab_int.position_embedding.weight[depth] + tok_proj).unsqueeze(0)

            parents, child_bytes, child_scores, states_chunks = [], [], [], []
            for start in range(0, len(frontier_bytes), batch_size):
                sl = slice(start, start + batch_size)
                path_score = frontier_scores[sl]
                edge_logits, token_logits, hidden, new_states = self.vocab_int.step_bfs(
                    frontier_bytes[sl], pos_tok, frontier_states[sl]
                )
                edge_scores = path_score[:, None] * torch.sigmoid(edge_logits.float())
                token_probs = torch.sigmoid(token_logits.float())

                if depth < max_depth - 1:
                    edge_selected = edge_scores >= score_threshold
                else:
                    edge_selected = torch.zeros_like(edge_scores, dtype=torch.bool)
                is_leaf = ~edge_selected.any(dim=-1)
                # Depth 0 holds the 256 single bytes, which every vocabulary must contain.
                is_token = (
                    is_leaf | ((path_score * token_probs) >= score_threshold) if depth > 0 else torch.ones_like(is_leaf)
                )

                hit = torch.nonzero(is_token).squeeze(-1)[: max_vocab_size - len(vocab)]
                if len(hit):
                    h = hidden[hit].float()
                    h = h / torch.sqrt(h.pow(2).mean(dim=-1, keepdim=True) + norm_eps) * (1.0 + norm_w)
                    readouts.append(F.linear(h, score_w).cpu().numpy())
                    vocab.extend(frontier_prefixes[start + i] for i in hit.tolist())

                if depth < max_depth - 1 and len(vocab) < max_vocab_size:
                    states_chunks.append(new_states)
                    nz = torch.nonzero(edge_selected)
                    parents.append(nz[:, 0] + start)
                    child_bytes.append(nz[:, 1])
                    child_scores.append(edge_scores[nz[:, 0], nz[:, 1]])
                if len(vocab) >= max_vocab_size:
                    break

            if not parents or depth == max_depth - 1 or len(vocab) >= max_vocab_size:
                break
            next_parents = torch.cat(parents)
            next_bytes = torch.cat(child_bytes)
            next_scores = torch.cat(child_scores)
            if len(next_parents) > max_width:
                next_scores, keep = torch.topk(next_scores, k=max_width, sorted=False)
                next_parents, next_bytes = next_parents[keep], next_bytes[keep]

            frontier_states = torch.cat(states_chunks)[next_parents]
            frontier_bytes, frontier_scores = next_bytes, next_scores
            frontier_prefixes = [
                frontier_prefixes[p] + bytes([b]) for p, b in zip(next_parents.tolist(), next_bytes.tolist())
            ]

        readout = np.concatenate(readouts).astype(np.float32)
        c = cfg.ctx_dim
        return INTTokenizer(
            vocab=vocab,
            scores=readout[:, 0],
            k1=readout[:, 1 : 1 + c],
            k2=readout[:, 1 + c : 1 + 2 * c],
            normalizer=self.get_normalizer(normalizer_id),
            normalizer_id=normalizer_id,
            embedding=emb.float().cpu().numpy(),
            max_token_length=cfg.boundary_conv_kernel,
            name=name,
        )
