import math

import torch
from torch import nn
from torch.nn import functional as F


class RNADrugCrossAttentionPredictor(nn.Module):
    def __init__(self, in_dim=128, emb_dim=1024, num_tokens=16, token_dim=64):
        super().__init__()
        assert num_tokens * token_dim == emb_dim

        self.num_tokens = num_tokens
        self.token_dim = token_dim
        self.rna_expand = nn.Linear(in_dim, emb_dim)
        self.drug_expand = nn.Linear(in_dim, emb_dim)
        self.rna_proj = nn.Linear(emb_dim, emb_dim)
        self.drug_proj = nn.Linear(emb_dim, emb_dim)
        self.attn_rna_to_drug = nn.MultiheadAttention(token_dim, num_heads=4, batch_first=True)
        self.attn_drug_to_rna = nn.MultiheadAttention(token_dim, num_heads=4, batch_first=True)
        self.fc = nn.Sequential(
            nn.Linear(2 * token_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward(self, H_rna, H_drug, edge_index):
        rna_emb = self.rna_expand(H_rna[edge_index[0]])
        drug_emb = self.drug_expand(H_drug[edge_index[1]])
        rna_tokens = self.rna_proj(rna_emb).view(-1, self.num_tokens, self.token_dim)
        drug_tokens = self.drug_proj(drug_emb).view(-1, self.num_tokens, self.token_dim)

        rna_attn, _ = self.attn_rna_to_drug(rna_tokens, drug_tokens, drug_tokens)
        drug_attn, _ = self.attn_drug_to_rna(drug_tokens, rna_tokens, rna_tokens)
        pair_repr = torch.cat((rna_attn.mean(dim=1), drug_attn.mean(dim=1)), dim=-1)
        return self.fc(pair_repr).squeeze(-1)


class SelfAttention(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.W_q = nn.Linear(dim, dim, bias=False)
        self.W_k = nn.Linear(dim, dim, bias=False)
        self.W_v = nn.Linear(dim, dim, bias=False)

    def forward(self, x):
        queries = self.W_q(x)
        keys = self.W_k(x)
        values = self.W_v(x)
        scores = torch.matmul(queries, keys.T) / math.sqrt(self.dim)
        attention = F.softmax(scores, dim=-1)
        return torch.matmul(attention, values), attention


class RNA_Drug_Predictor_Matrix(nn.Module):
    def __init__(
        self,
        drug_dim=736,
        mirna_dim_ex=938,
        mirna_dim_seq=84,
        hidden_dim=128,
        cnn_channels=64,
        kernel_sizes=(3, 5, 7),
        dropout=0.3,
        channels=32,
        conv_layers=1,
        use_attention=True,
    ):
        super().__init__()
        self.use_attention = use_attention

        encoder_options = (channels, conv_layers, cnn_channels, kernel_sizes, hidden_dim, dropout)
        self.drug_convs1, self.fc_drug = self._make_encoder(*encoder_options)
        self.rna_ex_convs1, self.fc_rna_ex = self._make_encoder(*encoder_options)
        self.rna_seq_convs1, self.fc_rna_seq = self._make_encoder(*encoder_options)
        self.predictor_ex = RNADrugCrossAttentionPredictor(in_dim=hidden_dim)
        self.predictor_seq = RNADrugCrossAttentionPredictor(in_dim=hidden_dim)

        if use_attention:
            self.self_att_ex = SelfAttention(dim=hidden_dim)
            self.self_att_seq = SelfAttention(dim=hidden_dim)
            self.self_att_drug = SelfAttention(dim=hidden_dim)

        self.register_load_state_dict_pre_hook(self._remove_unused_checkpoint_parameters)

    @staticmethod
    def _make_encoder(in_channels, depth, cnn_channels, kernel_sizes, hidden_dim, dropout):
        blocks = nn.ModuleList()
        out_channels = cnn_channels * len(kernel_sizes)
        for _ in range(depth):
            blocks.append(nn.ModuleList(
                nn.Conv1d(in_channels, cnn_channels, kernel_size, padding=kernel_size // 2)
                for kernel_size in kernel_sizes
            ))
            in_channels = out_channels

        projection = nn.Sequential(
            nn.Linear(out_channels, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        return blocks, projection

    @staticmethod
    def _remove_unused_checkpoint_parameters(module, state_dict, prefix, *args):
        retired = ("mlp.", "drug_fusion.", "drug_fuse_mlp.", "RNA_fuse_mlp.", "fc_pair.")
        retired_prefixes = tuple(prefix + name for name in retired)
        state_dict.pop(prefix + "fuse_weight", None)
        for key in list(state_dict):
            if key.startswith(retired_prefixes):
                del state_dict[key]

    def _conv_forward(self, x, conv_blocks):
        in_channels = conv_blocks[0][0].in_channels
        x = x.unsqueeze(1).repeat(1, in_channels, 1)
        for block in conv_blocks:
            outputs = [F.adaptive_max_pool1d(F.relu(conv(x)), 1) for conv in block]
            x = torch.cat(outputs, dim=1)
        return x.squeeze(2)

    def forward(self, rna_ex, rna_seq, drug_feat, edge_index=None):
        rna_ex_emb = self.fc_rna_ex(self._conv_forward(rna_ex, self.rna_ex_convs1))
        rna_seq_emb = self.fc_rna_seq(self._conv_forward(rna_seq, self.rna_seq_convs1))
        drug_emb = self.fc_drug(self._conv_forward(drug_feat, self.drug_convs1))

        if self.use_attention:
            _, expression_attention = self.self_att_ex(rna_ex_emb)
            _, sequence_attention = self.self_att_seq(rna_seq_emb)
            _, drug_attention = self.self_att_drug(drug_emb)
            rna_attention = torch.stack((expression_attention, sequence_attention), dim=0)

            expression_scores = self.predictor_ex(rna_ex_emb, drug_emb, edge_index)
            sequence_scores = self.predictor_seq(rna_seq_emb, drug_emb, edge_index)
            scores = expression_scores + sequence_scores
            return scores, rna_seq_emb, rna_ex_emb, drug_emb, rna_attention, drug_attention
