from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F

if TYPE_CHECKING:
    from .tokenizer import Tokenizer


class Model(nn.Module):
    """
    Transformer-based model for generating mathematical expressions.
    It processes both text and numerical tokens, using embeddings for each.
    """

    def __init__(self,
                 text_vocab_size: int,
                 exp_vocab_size: int,
                 text_embed_dim: int,
                 num_embed_dim: int,
                 mant_embed_dim: int,
                 exp_embed_dim: int,
                 embed_dim: int,
                 context_size: int,
                 n_layers: int,
                 n_heads: int,
                 tokenizer: "Tokenizer",
                 rbf_sigma: float = 0.5):
        super().__init__()
        self.text_vocab_size = text_vocab_size
        self.exp_vocab_size = exp_vocab_size
        self.text_embed_dim = text_embed_dim
        self.num_embed_dim = num_embed_dim
        self.mant_embed_dim = mant_embed_dim
        self.exp_embed_dim = exp_embed_dim
        self.embed_dim = embed_dim
        self.context_size = context_size
        self.n_layers = n_layers
        self.n_heads = n_heads

        self.t = tokenizer

        self.text_emb = nn.Embedding(text_vocab_size, text_embed_dim)
        self.shared_text_emb = nn.Parameter(torch.randn(text_embed_dim))

        self.qf = nn.Parameter(torch.linspace(-0.999, 0.999, mant_embed_dim),
                               requires_grad=False)
        self.rbf_sigma = rbf_sigma

        self.exp_emb = nn.Embedding(exp_vocab_size, exp_embed_dim)

        self.shared_num_emb = nn.Parameter(torch.randn(num_embed_dim))

        self.pos_emb = nn.Embedding(context_size, embed_dim)

        self.transform = nn.Linear(text_embed_dim+num_embed_dim, embed_dim)

        self.blocks = nn.ModuleList([
            DecoderBlock(self.embed_dim, n_heads) for _ in range(self.n_layers)
        ])

        self.layer_norm = nn.LayerNorm(embed_dim)

        self.selector_head = nn.Linear(embed_dim, 2)
        self.token_head = nn.Linear(embed_dim, text_vocab_size)
        self.exp_head = nn.Linear(embed_dim, exp_vocab_size)
        self.mant_head = nn.Linear(embed_dim, 1)

    @staticmethod
    def compute_rbf(m_vals: torch.Tensor, qf: torch.Tensor, sigma: float) -> torch.Tensor:
        B, T = m_vals.shape
        df = qf.shape[0]

        m_exp = m_vals.unsqueeze(-1)
        qf_exp = qf.view(1, 1, df)
        diff = m_exp - qf_exp
        rbf = torch.exp(- (diff ** 2) / (sigma ** 2))

        return rbf

    def forward(self,
                ids: torch.Tensor,
                isn: torch.Tensor,
                mants: torch.Tensor,
                exps: torch.Tensor) -> dict:
        B, T = ids.shape
        device = ids.device

        te = torch.zeros(B, T, self.text_embed_dim, device=device)

        mask_text = (isn == 0)
        mask_num = ~mask_text

        te[mask_text] = self.text_emb(ids[mask_text])

        te[mask_num] = self.shared_text_emb

        e_clamped = exps.clone()
        e_clamped[~mask_num] = 0
        ee = self.exp_emb(e_clamped)

        mf = self.compute_rbf(mants, self.qf, self.rbf_sigma)

        ee = torch.where(mask_num.unsqueeze(-1), ee, torch.zeros_like(ee))
        mf = torch.where(mask_num.unsqueeze(-1), mf, torch.zeros_like(mf))

        shared_num = self.shared_num_emb.view(1, 1, -1)
        shared_te = self.shared_text_emb.view(1, 1, -1)

        num_emb = torch.cat([ee, mf], dim=-1)
        num_emb = torch.where(mask_num.unsqueeze(-1), num_emb, shared_num)

        x = torch.cat([te, num_emb], dim=-1)

        pos_ids = torch.arange(T, device=device).unsqueeze(0).expand(B, T)

        x = self.transform(x) + self.pos_emb(pos_ids)

        mask = torch.triu(torch.ones(T, T, device=device), diagonal=1).bool()
        for block in self.blocks:
            x = block(x, mask)

        x = self.layer_norm(x)

        sel_logits = self.selector_head(x)
        tok_logits = self.token_head(x)
        exp_logits = self.exp_head(x)
        f_pred = torch.tanh(self.mant_head(x).squeeze(-1))

        return {
            "sel_logits": sel_logits,
            "tok_logits": tok_logits,
            "exp_logits": exp_logits,
            "f_pred": f_pred
        }


class DecoderBlock(nn.Module):
    """
    A single Transformer decoder block, including multi-head attention and a feed-forward network.
    """

    def __init__(self, embed_dim: int, n_heads: int):
        super().__init__()

        self.attn = nn.MultiheadAttention(embed_dim=embed_dim,
                                          num_heads=n_heads,
                                          batch_first=True)
        self.dropout1 = nn.Dropout(0.1)

        self.layer_norm1 = nn.LayerNorm(embed_dim)

        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim*4),
            nn.GELU(),
            nn.Linear(embed_dim*4, embed_dim),
            nn.Dropout(0.1)
        )

        self.layer_norm2 = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        attn_out, _ = self.attn(x, x, x, attn_mask=mask)
        x = self.layer_norm1(x + self.dropout1(attn_out))

        return self.layer_norm2(x + self.ffn(x))