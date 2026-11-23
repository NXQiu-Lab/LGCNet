from typing import List, Optional

import torch
from torch import nn

from .modules import FormulaContextBlock, VirtualBridgeBlock


class ConvLayer(nn.Module):
    """The local crystal graph convolution from CGCNN."""

    def __init__(self, atom_fea_len: int, nbr_fea_len: int):
        super().__init__()
        self.atom_fea_len = atom_fea_len
        self.fc_full = nn.Linear(
            2 * atom_fea_len + nbr_fea_len, 2 * atom_fea_len
        )
        self.sigmoid = nn.Sigmoid()
        self.softplus1 = nn.Softplus()
        self.bn1 = nn.BatchNorm1d(2 * atom_fea_len)
        self.bn2 = nn.BatchNorm1d(atom_fea_len)
        self.softplus2 = nn.Softplus()

    def forward(self, atom_in_fea, nbr_fea, nbr_fea_idx):
        num_atoms, num_nbrs = nbr_fea_idx.shape
        atom_nbr_fea = atom_in_fea[nbr_fea_idx]
        atom_self_fea = atom_in_fea.unsqueeze(1).expand(
            num_atoms, num_nbrs, self.atom_fea_len
        )
        total_nbr_fea = torch.cat(
            (atom_self_fea, atom_nbr_fea, nbr_fea), dim=2
        )
        total_gated_fea = self.bn1(
            self.fc_full(total_nbr_fea).view(-1, 2 * self.atom_fea_len)
        ).view(num_atoms, num_nbrs, 2 * self.atom_fea_len)
        nbr_filter, nbr_core = total_gated_fea.chunk(2, dim=2)
        nbr_filter = self.sigmoid(nbr_filter)
        nbr_core = self.softplus1(nbr_core)
        nbr_sum = torch.sum(nbr_filter * nbr_core, dim=1)
        nbr_sum = self.bn2(nbr_sum)
        return self.softplus2(atom_in_fea + nbr_sum)


class CrystalGraphConvNet(nn.Module):
    """CGCNN backbone with switchable global and composition paths.

    ``framework`` is one of ``baseline``, ``global``, ``composition`` or
    ``full``. The baseline constructs no unused LGC parameters.
    """

    FRAMEWORKS = {"baseline", "global", "composition", "full"}

    def __init__(
        self,
        orig_atom_fea_len: int,
        nbr_fea_len: int,
        atom_fea_len: int = 64,
        n_conv: int = 3,
        h_fea_len: int = 128,
        n_h: int = 1,
        framework: str = "baseline",
        property_head: str = "legacy",
        cgcnn_head_order: str = "current",
        virtual_num_nodes: int = 8,
        virtual_hidden_dim: Optional[int] = None,
        virtual_num_heads: int = 4,
        virtual_basis_dim: int = 16,
        virtual_dropout: float = 0.1,
        virtual_mix_slots: bool = True,
        max_formula_tokens: int = 100,
        composition_num_layers: int = 2,
        composition_num_heads: int = 4,
        composition_dropout: float = 0.1,
        reduce_formula_tokens: bool = True,
        use_element_context: bool = True,
        use_fourier_element_projector: bool = False,
        element_kan_harmonics: int = 1,
        element_kan_hidden_dim: int = 96,
        element_kan_dropout: float = 0.0,
        distance_dmin: float = 0.0,
        distance_dmax: float = 8.0,
        distance_step: float = 0.2,
    ):
        super().__init__()
        if framework not in self.FRAMEWORKS:
            raise ValueError(
                f"framework must be one of {sorted(self.FRAMEWORKS)}"
            )
        self.framework = framework
        if property_head not in {"legacy", "composition_residual"}:
            raise ValueError("property_head must be legacy or composition_residual")
        self.property_head = property_head
        if cgcnn_head_order not in {"current", "official"}:
            raise ValueError("cgcnn_head_order must be current or official")
        self.cgcnn_head_order = cgcnn_head_order
        self.use_global = framework in {"global", "full"}
        self.use_composition = framework in {"composition", "full"}
        self.embedding = nn.Linear(orig_atom_fea_len, atom_fea_len)
        distance_centers = torch.arange(
            distance_dmin,
            distance_dmax + distance_step,
            distance_step,
            dtype=torch.float32,
        )
        if distance_centers.numel() != nbr_fea_len:
            distance_centers = torch.linspace(
                distance_dmin, distance_dmax, nbr_fea_len, dtype=torch.float32
            )
            distance_step = (
                (distance_dmax - distance_dmin) / (nbr_fea_len - 1)
                if nbr_fea_len > 1
                else 1.0
            )
        self.register_buffer("distance_centers", distance_centers)
        self.distance_variance = float(distance_step)
        self.convs = nn.ModuleList(
            [ConvLayer(atom_fea_len, nbr_fea_len) for _ in range(n_conv)]
        )

        self.virtual_bridges = None
        if self.use_global:
            virtual_dim = virtual_hidden_dim or atom_fea_len
            # Keep the random stream for the shared CGCNN head identical in
            # every ablation mode. Optional modules still initialize normally.
            with torch.random.fork_rng(devices=[], enabled=True):
                self.virtual_bridges = nn.ModuleList(
                    [
                        VirtualBridgeBlock(
                            node_dim=atom_fea_len,
                            num_virtual_nodes=virtual_num_nodes,
                            virtual_dim=virtual_dim,
                            num_heads=virtual_num_heads,
                            basis_dim=virtual_basis_dim,
                            dropout=virtual_dropout,
                            mix_slots=virtual_mix_slots,
                        )
                        for _ in range(n_conv)
                    ]
                )

        self.composition = None
        if self.use_composition:
            with torch.random.fork_rng(devices=[], enabled=True):
                self.composition = FormulaContextBlock(
                    node_dim=atom_fea_len,
                    max_formula_tokens=max_formula_tokens,
                    num_layers=composition_num_layers,
                    num_heads=composition_num_heads,
                    dropout=composition_dropout,
                    reduce_formula_tokens=reduce_formula_tokens,
                    use_element_context=use_element_context,
                    use_fourier_element_projector=use_fourier_element_projector,
                    element_kan_harmonics=element_kan_harmonics,
                    element_kan_hidden_dim=element_kan_hidden_dim,
                    element_kan_dropout=element_kan_dropout,
                )

        self.conv_to_fc = nn.Linear(atom_fea_len, h_fea_len)
        self.conv_to_fc_softplus = nn.Softplus()
        self.fcs = nn.ModuleList(
            [nn.Linear(h_fea_len, h_fea_len) for _ in range(n_h - 1)]
        )
        self.softpluses = nn.ModuleList([nn.Softplus() for _ in range(n_h - 1)])
        self.fc_out = nn.Linear(h_fea_len, 1)
        self.composition_head = None
        self.structure_residual_scale = None
        if property_head == "composition_residual":
            with torch.random.fork_rng(devices=[], enabled=True):
                self.composition_head = nn.Sequential(
                    nn.Embedding(119, atom_fea_len),
                )
                nn.init.xavier_uniform_(self.composition_head[0].weight)
                self.composition_head_mlp = nn.Sequential(
                    nn.Linear(atom_fea_len, atom_fea_len // 2),
                    nn.SiLU(inplace=True),
                    nn.Linear(atom_fea_len // 2, 1),
                )
                self.structure_residual_scale = nn.Parameter(torch.tensor(0.1))

    @staticmethod
    def _atom_batch_index(
        crystal_atom_idx: List[torch.Tensor], num_atoms: int, device
    ) -> torch.Tensor:
        batch = torch.empty(num_atoms, dtype=torch.long, device=device)
        for graph_id, indices in enumerate(crystal_atom_idx):
            batch[indices] = graph_id
        return batch

    def forward(
        self,
        atom_fea: torch.Tensor,
        nbr_fea: torch.Tensor,
        nbr_fea_idx: torch.Tensor,
        crystal_atom_idx: List[torch.Tensor],
        atom_pos: Optional[torch.Tensor] = None,
        atomic_numbers: Optional[torch.Tensor] = None,
        formula_token_ids: Optional[torch.Tensor] = None,
        formula_padding_mask: Optional[torch.Tensor] = None,
        reduced_formula_token_ids: Optional[torch.Tensor] = None,
        reduced_formula_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if nbr_fea.dim() == 2:
            nbr_fea = torch.exp(
                -(
                    (
                        nbr_fea.unsqueeze(-1)
                        - self.distance_centers.to(nbr_fea.dtype)
                    )
                    ** 2
                )
                / self.distance_variance**2
            )
        atom_fea = self.embedding(atom_fea)
        atom_batch = None
        if self.use_global or self.use_composition:
            atom_batch = self._atom_batch_index(
                crystal_atom_idx, atom_fea.shape[0], atom_fea.device
            )
        virtual_geometry = None
        if self.use_global:
            if atom_pos is None:
                raise ValueError("global framework requires atom_pos")
            virtual_geometry = self.virtual_bridges[0].prepare_geometry(
                atom_pos, atom_batch, len(crystal_atom_idx)
            )
        for layer_id, conv in enumerate(self.convs):
            atom_fea = conv(atom_fea, nbr_fea, nbr_fea_idx)
            if self.use_global:
                atom_fea = self.virtual_bridges[layer_id](
                    atom_fea,
                    atom_pos,
                    atom_batch,
                    len(crystal_atom_idx),
                    geometry=virtual_geometry,
                )
        if self.use_composition:
            if atomic_numbers is None:
                raise ValueError(
                    "composition framework requires atomic_numbers"
                )
            selected_token_ids = (
                reduced_formula_token_ids
                if self.composition.reduce_formula_tokens
                else formula_token_ids
            )
            selected_padding_mask = (
                reduced_formula_padding_mask
                if self.composition.reduce_formula_tokens
                else formula_padding_mask
            )
            atom_fea = self.composition(
                atom_fea,
                atomic_numbers,
                atom_batch,
                len(crystal_atom_idx),
                formula_token_ids=selected_token_ids,
                formula_padding_mask=selected_padding_mask,
            )
        crystal_fea = self.pooling(atom_fea, crystal_atom_idx)
        if self.cgcnn_head_order == "official":
            # txie-93/cgcnn applies Softplus both before and after conv_to_fc.
            crystal_fea = self.conv_to_fc_softplus(crystal_fea)
            crystal_fea = self.conv_to_fc(crystal_fea)
            crystal_fea = self.conv_to_fc_softplus(crystal_fea)
        else:
            # Preserve the behavior used by all results produced before the
            # official-head compatibility option was introduced.
            crystal_fea = self.conv_to_fc_softplus(self.conv_to_fc(crystal_fea))
        for fc, softplus in zip(self.fcs, self.softpluses):
            crystal_fea = softplus(fc(crystal_fea))
        structure_prediction = self.fc_out(crystal_fea).squeeze(-1)
        if self.property_head == "legacy":
            return structure_prediction
        if atomic_numbers is None:
            raise ValueError("composition_residual head requires atomic_numbers")
        element_features = self.composition_head[0](
            atomic_numbers.view(-1).long().clamp(0, 118)
        )
        composition_features = self.pooling(element_features, crystal_atom_idx)
        composition_prediction = self.composition_head_mlp(
            composition_features
        ).squeeze(-1)
        return (
            composition_prediction
            + self.structure_residual_scale * structure_prediction
        )

    @staticmethod
    def pooling(atom_fea, crystal_atom_idx):
        if sum(len(indices) for indices in crystal_atom_idx) != atom_fea.shape[0]:
            raise ValueError("crystal_atom_idx does not cover every atom")
        return torch.stack(
            [torch.mean(atom_fea[indices], dim=0) for indices in crystal_atom_idx],
            dim=0,
        )
