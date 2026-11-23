import math
from functools import reduce

import torch
import torch.nn as nn

from models.fourier_kan import FourierKANElementProjector


class FormulaBERTOSBlock(nn.Module):
    """Formula Transformer retained by the five selected property models."""

    def __init__(
        self,
        node_dim: int,
        max_formula_tokens: int = 100,
        num_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.1,
        use_oxidation_stats: bool = True,
        use_position_embedding: bool = True,
        use_global_context: bool = True,
        reduce_formula_tokens: bool = False,
        use_element_context: bool = False,
        use_fusion_gate: bool = True,
        use_fourier_element_projector: bool = False,
        element_kan_harmonics: int = 1,
        element_kan_hidden_dim: int = 96,
        element_kan_dropout: float = 0.0,
    ):
        super().__init__()
        if node_dim % num_heads != 0:
            raise ValueError("node_dim must be divisible by num_heads")
        if use_fourier_element_projector and not use_element_context:
            raise ValueError(
                "use_fourier_element_projector requires use_element_context=True"
            )
        if not use_global_context and not use_element_context:
            raise ValueError(
                "Formula context requires at least one of global or element context"
            )

        self.max_formula_tokens = max_formula_tokens
        self.use_oxidation_stats = use_oxidation_stats
        self.use_position_embedding = use_position_embedding
        self.use_global_context = use_global_context
        self.reduce_formula_tokens = reduce_formula_tokens
        self.use_element_context = use_element_context
        self.use_fusion_gate = use_fusion_gate
        self.cls_token_id = 119

        self.token_embedding = nn.Embedding(120, node_dim, padding_idx=0)
        self.position_embedding = (
            nn.Embedding(max_formula_tokens + 1, node_dim)
            if use_position_embedding
            else None
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=node_dim,
            nhead=num_heads,
            dim_feedforward=node_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.os_classifier = (
            nn.Linear(node_dim, 14)
            if use_global_context and use_oxidation_stats
            else None
        )
        graph_context_dim = node_dim + (4 if use_oxidation_stats else 0)
        self.graph_proj = (
            nn.Sequential(
                nn.LayerNorm(graph_context_dim),
                nn.Linear(graph_context_dim, node_dim),
                nn.SiLU(inplace=True),
                nn.Linear(node_dim, node_dim, bias=False),
            )
            if use_global_context
            else None
        )
        self.element_proj = (
            nn.Sequential(
                nn.LayerNorm(node_dim),
                nn.Linear(node_dim, node_dim),
                nn.SiLU(inplace=True),
                nn.Linear(node_dim, node_dim, bias=False),
            )
            if use_element_context
            else None
        )
        self.fusion_gate = (
            nn.Sequential(nn.Linear(node_dim * 3, node_dim), nn.Sigmoid())
            if use_element_context and use_global_context and use_fusion_gate
            else None
        )
        self.dropout = nn.Dropout(dropout)
        self.residual_scale = nn.Parameter(torch.tensor(0.1))
        self.register_buffer("os_values", torch.arange(-5, 9, dtype=torch.float32))

        if use_fourier_element_projector:
            # The legacy projector above consumes the historical RNG stream;
            # replacement initialization is isolated so all other weights match.
            with torch.random.fork_rng(devices=[], enabled=True):
                self.element_proj = FourierKANElementProjector(
                    input_dim=node_dim,
                    output_dim=node_dim,
                    hidden_dim=element_kan_hidden_dim,
                    harmonics=element_kan_harmonics,
                    dropout=element_kan_dropout,
                )

    def forward(
        self,
        x,
        atomic_numbers,
        batch_idx,
        num_graphs=None,
        formula_token_ids=None,
        formula_padding_mask=None,
    ):
        token_ids, padding_mask, token_batch = self._formula_tokens(
            atomic_numbers,
            batch_idx,
            num_graphs=num_graphs,
            formula_token_ids=formula_token_ids,
            formula_padding_mask=formula_padding_mask,
        )
        encoded = self.token_embedding(token_ids)
        if self.position_embedding is not None:
            positions = torch.arange(token_ids.shape[1], device=x.device)
            encoded = encoded + self.position_embedding(positions)
        encoded = self.encoder(encoded, src_key_padding_mask=padding_mask)

        token_repr = encoded[:, 1:, :]
        token_mask = ~padding_mask[:, 1:]
        global_update = None
        if self.use_global_context:
            graph_context = encoded[:, 0, :]
            if self.os_classifier is not None:
                logits = self.os_classifier(token_repr)
                probs = torch.softmax(logits, dim=-1)
                expected_os = (probs * self.os_values.view(1, 1, -1)).sum(dim=-1)
                confidence = probs.max(dim=-1).values

                denom = token_mask.sum(dim=-1).clamp_min(1).to(x.dtype)
                masked_expected = expected_os * token_mask.to(x.dtype)
                masked_confidence = confidence * token_mask.to(x.dtype)
                mean_os = masked_expected.sum(dim=-1) / denom
                mean_abs_os = masked_expected.abs().sum(dim=-1) / denom
                mean_conf = masked_confidence.sum(dim=-1) / denom
                charge_balance = masked_expected.sum(dim=-1) / denom
                graph_context = torch.cat(
                    (
                        graph_context,
                        mean_os.unsqueeze(-1) / 8.0,
                        mean_abs_os.unsqueeze(-1) / 8.0,
                        mean_conf.unsqueeze(-1),
                        charge_balance.unsqueeze(-1) / 8.0,
                    ),
                    dim=-1,
                )
            global_update = self.graph_proj(graph_context)[token_batch]

        if not self.use_element_context:
            return x + self.residual_scale * self.dropout(global_update)

        element_context = self._element_context_for_atoms(
            token_repr,
            token_ids[:, 1:],
            token_mask,
            atomic_numbers,
            batch_idx,
        )
        element_update = self.element_proj(element_context)
        if global_update is None:
            update = element_update
        elif self.fusion_gate is None:
            update = global_update + element_update
        else:
            gate = self.fusion_gate(
                torch.cat((x, global_update, element_update), dim=-1)
            )
            update = gate * (global_update + element_update)
        return x + self.residual_scale * self.dropout(update)

    @staticmethod
    def _element_context_for_atoms(
        token_repr, token_ids, token_mask, atomic_numbers, batch_idx
    ):
        atomic_numbers = atomic_numbers.view(-1).long().clamp(min=1, max=118)
        num_graphs, _, hidden_dim = token_repr.shape
        num_element_bins = 119
        graph_ids = torch.arange(num_graphs, device=token_repr.device).unsqueeze(1)
        keys = (graph_ids * num_element_bins + token_ids).reshape(-1)
        valid = token_mask.reshape(-1)
        keys = keys[valid]
        flat_repr = token_repr.reshape(-1, hidden_dim)[valid]

        num_contexts = num_graphs * num_element_bins
        context_sum = token_repr.new_zeros((num_contexts, hidden_dim))
        context_count = token_repr.new_zeros((num_contexts, 1))
        context_sum.index_add_(0, keys, flat_repr)
        context_count.index_add_(
            0, keys, token_repr.new_ones((keys.shape[0], 1))
        )
        context_mean = context_sum / context_count.clamp_min(1.0)
        atom_keys = batch_idx.long() * num_element_bins + atomic_numbers
        return context_mean[atom_keys]

    def _formula_tokens(
        self,
        atomic_numbers,
        batch_idx,
        num_graphs=None,
        formula_token_ids=None,
        formula_padding_mask=None,
    ):
        width = self.max_formula_tokens + 1
        if formula_token_ids is not None and formula_padding_mask is not None:
            if formula_token_ids.dim() == 3 and formula_token_ids.shape[1] == 1:
                formula_token_ids = formula_token_ids.squeeze(1)
            if formula_padding_mask.dim() == 3 and formula_padding_mask.shape[1] == 1:
                formula_padding_mask = formula_padding_mask.squeeze(1)
            if formula_token_ids.dim() == 1:
                formula_token_ids = formula_token_ids.view(-1, width)
            if formula_padding_mask.dim() == 1:
                formula_padding_mask = formula_padding_mask.view(-1, width)
            if (
                formula_token_ids.shape[-1] == width
                and formula_padding_mask.shape[-1] == width
            ):
                return (
                    formula_token_ids.to(atomic_numbers.device, dtype=torch.long),
                    formula_padding_mask.to(atomic_numbers.device, dtype=torch.bool),
                    batch_idx,
                )
        return self._build_formula_tokens(atomic_numbers, batch_idx, num_graphs)

    def _build_formula_tokens(self, atomic_numbers, batch_idx, num_graphs=None):
        device = atomic_numbers.device
        atomic_numbers = atomic_numbers.view(-1).long().clamp(min=1, max=118)
        if num_graphs is None:
            num_graphs = int(batch_idx.max().item() + 1)
        width = self.max_formula_tokens + 1
        token_ids = torch.zeros(num_graphs, width, dtype=torch.long, device=device)
        padding_mask = torch.ones(num_graphs, width, dtype=torch.bool, device=device)
        token_ids[:, 0] = self.cls_token_id
        padding_mask[:, 0] = False
        for graph_id in range(num_graphs):
            atoms = atomic_numbers[batch_idx == graph_id]
            if atoms.numel() == 0:
                continue
            atoms = (
                self._reduced_formula_atoms(atoms)
                if self.reduce_formula_tokens
                else torch.sort(atoms).values[: self.max_formula_tokens]
            )
            count = min(atoms.numel(), self.max_formula_tokens)
            token_ids[graph_id, 1 : count + 1] = atoms[:count]
            padding_mask[graph_id, 1 : count + 1] = False
        return token_ids, padding_mask, batch_idx

    def _reduced_formula_atoms(self, atoms):
        elements, counts = torch.unique(atoms, sorted=True, return_counts=True)
        count_list = [int(count) for count in counts.detach().cpu().tolist()]
        divisor = reduce(math.gcd, count_list)
        reduced_counts = [count // divisor for count in count_list]
        reduced_counts = self._allocate_reduced_counts(
            reduced_counts, self.max_formula_tokens
        )
        repeated = [
            elements[index].repeat(reduced_counts[index])
            for index in range(len(reduced_counts))
            if reduced_counts[index] > 0
        ]
        return torch.cat(repeated, dim=0) if repeated else elements[:0]

    @staticmethod
    def _allocate_reduced_counts(counts, max_tokens):
        if sum(counts) <= max_tokens:
            return counts
        if len(counts) >= max_tokens:
            return [1] * max_tokens
        remaining = max_tokens - len(counts)
        total = float(sum(counts))
        exact_extra = [count * remaining / total for count in counts]
        allocated = [1 + int(value) for value in exact_extra]
        leftover = max_tokens - sum(allocated)
        order = sorted(
            range(len(counts)),
            key=lambda index: exact_extra[index] - int(exact_extra[index]),
            reverse=True,
        )
        for index in order[:leftover]:
            allocated[index] += 1
        return allocated
