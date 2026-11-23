# Copyright Universitat Polit猫cnica de Catalunya 2024 https://imatge.upc.edu
# Distributed under the MIT License.
# (See accompanying file README.md file or copy at http://opensource.org/licenses/MIT)

import torch
import torch_geometric.nn as pyg_nn
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.graphgym.config import cfg
from torch_scatter import scatter
from models.utils import ExpNormalSmearing, CosineCutoff
from models.virtual_bridge import GlobalBridgeBlock
from models.context import FormulaBERTOSBlock
from typing import Any, Dict, Optional, Union
import os
import sys

try:
    from les import Les
    LES_AVAILABLE = True
except ImportError:
    les_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "les", "src"
    )
    if os.path.exists(les_path) and les_path not in sys.path:
        sys.path.insert(0, les_path)
    try:
        from les import Les
        LES_AVAILABLE = True
    except ImportError:
        Les = None
        LES_AVAILABLE = False


class LGCNet(torch.nn.Module):
    """LGCNet: local geometry, global communication and composition fusion.

    LocalMessagePassing and the geometric encoder derive from CartNet.
    Upstream copyright and license notices are retained above.
    """


    def __init__(self, 
        dim_in: int, 
        dim_rbf: int, 
        num_layers: int,
        radius: float = 5.0,
        invariant: bool = False,
        temperature: bool = True, 
        use_envelope: bool = True,
        atom_types: bool = True,
        use_virtual_bridge: bool = False,
        virtual_num_nodes: int = 4,
        virtual_hidden_dim: int = 256,
        virtual_num_heads: int = 4,
        virtual_basis_dim: int = 16,
        virtual_dropout: float = 0.1,
        virtual_position: str = "post",
        virtual_mix_slots: bool = False,
        use_composition_fingerprint: bool = False,
        bertos_max_formula_tokens: int = 100,
        bertos_num_layers: int = 2,
        bertos_num_heads: int = 4,
        bertos_use_oxidation_stats: bool = True,
        bertos_use_position_embedding: bool = True,
        bertos_use_global_context: bool = True,
        bertos_reduce_formula_tokens: bool = False,
        bertos_use_element_context: bool = False,
        bertos_use_fusion_gate: bool = True,
        bertos_use_fourier_element_projector: bool = False,
        bertos_element_kan_harmonics: int = 1,
        bertos_element_kan_hidden_dim: int = 96,
        bertos_element_kan_dropout: float = 0.0,
        property_target: str = "",
        property_head: str = "legacy",
        bandgap_metal_threshold: float = 1e-8,
        bandgap_aux_classification_weight: float = 0.1,
        bandgap_nonmetal_regression_weight: float = 0.1,
        formation_positive_threshold: float = 0.0,
        formation_sign_aux_weight: float = 0.05,
        context_dropout: float = 0.1,
        use_les: bool = False,
        les_arguments: Optional[Union[Dict[str, Any], str]] = None):
        super().__init__()
    
        self.encoder = Encoder(
            dim_in,
            dim_rbf=dim_rbf,
            radius=radius,
            invariant=invariant,
            temperature=temperature,
            atom_types=atom_types,
        )
        self.dim_in = dim_in

        layers = []
        for _ in range(num_layers):
            layers.append(LocalMessagePassing(
                dim_in=dim_in,
                use_envelope=use_envelope,
            ))
        self.layers = torch.nn.ModuleList(layers)

        # Virtual bridge adds graph-wide atom communication while keeping the
        # original CartNet path disabled by default.
        self.use_virtual_bridge = use_virtual_bridge
        self.virtual_position = virtual_position
        if self.use_virtual_bridge:
            if self.virtual_position not in ["post", "interleave"]:
                raise ValueError("virtual_position must be 'post' or 'interleave'")
            virtual_kwargs = {
                "node_dim": dim_in,
                "num_virtual_nodes": virtual_num_nodes,
                "virtual_dim": virtual_hidden_dim,
                "num_heads": virtual_num_heads,
                "basis_dim": virtual_basis_dim,
                "dropout": virtual_dropout,
                "mix_slots": virtual_mix_slots,
            }
            if self.virtual_position == "interleave":
                self.virtual_bridge_blocks = torch.nn.ModuleList(
                    [GlobalBridgeBlock(**virtual_kwargs) for _ in range(num_layers)]
                )
            else:
                self.virtual_bridge = GlobalBridgeBlock(**virtual_kwargs)

        # GitHub-aligned context blocks. They are optional and residual so the
        # original D_mix_slots path remains the stable baseline.
        self.bertos_formula = (
            FormulaBERTOSBlock(
                dim_in,
                max_formula_tokens=bertos_max_formula_tokens,
                num_layers=bertos_num_layers,
                num_heads=bertos_num_heads,
                dropout=context_dropout,
                use_oxidation_stats=bertos_use_oxidation_stats,
                use_position_embedding=bertos_use_position_embedding,
                use_global_context=bertos_use_global_context,
                reduce_formula_tokens=bertos_reduce_formula_tokens,
                use_element_context=bertos_use_element_context,
                use_fusion_gate=bertos_use_fusion_gate,
                use_fourier_element_projector=bertos_use_fourier_element_projector,
                element_kan_harmonics=bertos_element_kan_harmonics,
                element_kan_hidden_dim=bertos_element_kan_hidden_dim,
                element_kan_dropout=bertos_element_kan_dropout,
            )
            if use_composition_fingerprint
            else None
        )

        if use_les and not LES_AVAILABLE:
            raise ImportError("LES was requested but the local les package is unavailable")
        self.use_les = use_les
        self.les = None
        self.les_fusion = None
        if self.use_les:
            # LES is an add-on experiment. Isolate its initialization so the
            # Formula block and property head keep the same RNG state as the
            # corresponding no-LES model.
            with torch.random.fork_rng(devices=[], enabled=True):
                self.les = Les(les_arguments or {}, descriptor_dim=dim_in)
                if not self.les.use_atomwise:
                    raise ValueError(
                        "LGCNet LES integration requires use_atomwise=True"
                    )
                self.les_fusion = pyg_nn.Linear(1, dim_in, bias=False)

        self.head = build_property_head(
            dim_in=dim_in,
            target=property_target,
            head_type=property_head,
            bandgap_metal_threshold=bandgap_metal_threshold,
            bandgap_aux_classification_weight=bandgap_aux_classification_weight,
            bandgap_nonmetal_regression_weight=bandgap_nonmetal_regression_weight,
            formation_positive_threshold=formation_positive_threshold,
            formation_sign_aux_weight=formation_sign_aux_weight,
        )

    @staticmethod
    def _num_graphs(batch):
        num_graphs = getattr(batch, "num_graphs", None)
        if num_graphs is not None:
            return int(num_graphs)
        if hasattr(batch, "ptr"):
            return batch.ptr.numel() - 1
        return int(batch.batch.max().item() + 1)

    def forward(self, batch):
        batch = self.encoder(batch)

        for layer_id, layer in enumerate(self.layers):
            batch = layer(batch)
            if self.use_virtual_bridge and self.virtual_position == "interleave":
                batch = self.virtual_bridge_blocks[layer_id](batch)

        if self.use_virtual_bridge and self.virtual_position == "post":
            batch = self.virtual_bridge(batch)

        if self.bertos_formula is not None:
            if self.bertos_formula.reduce_formula_tokens:
                formula_token_ids = getattr(batch, "reduced_formula_token_ids", None)
                formula_padding_mask = getattr(batch, "reduced_formula_padding_mask", None)
            else:
                formula_token_ids = getattr(batch, "formula_token_ids", None)
                formula_padding_mask = getattr(batch, "formula_padding_mask", None)
            batch.x = self.bertos_formula(
                batch.x,
                batch.atomic_numbers,
                batch.batch,
                num_graphs=self._num_graphs(batch),
                formula_token_ids=formula_token_ids,
                formula_padding_mask=formula_padding_mask,
            )

        if self.use_les:
            batch = self._apply_les_fusion(batch)

        pred, true = self.head(batch)
        
        return pred, true

    def get_auxiliary_loss(self):
        """Return all model-owned auxiliary objectives for the latest batch."""
        head_loss = getattr(self.head, "last_auxiliary_loss", None)
        return head_loss

    def get_auxiliary_metrics(self):
        """Return detached-friendly scalar diagnostics produced by the head."""
        return getattr(self.head, "last_auxiliary_metrics", {})

    def _apply_les_fusion(self, batch):
        """Fuse graph-level LES long-range energy back into atom features."""
        positions = batch.pos
        batch_idx = batch.batch
        num_graphs = self._num_graphs(batch)
        if not hasattr(batch, "cell") or batch.cell is None:
            cell = torch.eye(3, device=positions.device).unsqueeze(0).repeat(
                num_graphs, 1, 1
            )
        elif batch.cell.dim() == 4 and batch.cell.shape[1] == 1:
            cell = batch.cell.squeeze(1)
        elif batch.cell.dim() == 2:
            cell = batch.cell.unsqueeze(0).repeat(num_graphs, 1, 1)
        elif batch.cell.shape[0] == 1:
            cell = batch.cell.repeat(num_graphs, 1, 1)
        else:
            cell = batch.cell

        les_output = self.les(
            positions=positions,
            cell=cell,
            desc=batch.x,
            batch=batch_idx,
            compute_energy=True,
            compute_bec=False,
        )
        energy_per_node = les_output["E_lr"][batch_idx].unsqueeze(-1)
        batch.x = batch.x + self.les_fusion(energy_per_node)
        return batch

class Encoder(torch.nn.Module):
    """
    Encoder module for the LGCNet model.
    This module encodes node and edge features for input into the LGCNet model, incorporating optional temperature information and rotational invariance.
    Args:
        dim_in (int): Dimension of the input features after embedding.
        dim_rbf (int): Dimension of the radial basis function used for edge attributes.
        radius (float, optional): Cutoff radius for neighbor interactions. Defaults to 5.0.
        invariant (bool, optional): If True, the encoder enforces rotational invariance by excluding directional information from edge attributes. Defaults to False.
        temperature (bool, optional): If True, includes temperature data in the node embeddings. Defaults to True.
    Attributes:
        dim_in (int): Dimension of the input features.
        invariant (bool): Indicates if rotational invariance is enforced.
        temperature (bool): Indicates if temperature information is included.
        embedding (nn.Embedding): Embedding layer mapping atomic numbers to feature vectors.
        temperature_proj_atom (pyg_nn.Linear): Linear layer projecting temperature to embedding dimensions (used if temperature is True).
        bias (nn.Parameter): Bias term added to embeddings (used if temperature is False).
        activation (nn.Module): Activation function (SiLU).
        encoder_atom (nn.Sequential): Sequential network encoding node features.
        encoder_edge (nn.Sequential): Sequential network encoding edge features.
        rbf (ExpNormalSmearing): Radial basis function for encoding distances.
    """
    
    def __init__(
        self,
        dim_in: int,
        dim_rbf: int,
        radius: float = 5.0,
        invariant: bool = False, 
        temperature: bool = True,
        atom_types: bool = True,
    ):
        super(Encoder, self).__init__()
        self.dim_in = dim_in
        self.invariant = invariant
        self.temperature = temperature
        self.atom_types = atom_types
        if self.atom_types:
            self.embedding = nn.Embedding(119, self.dim_in*2)
            torch.nn.init.xavier_uniform_(self.embedding.weight.data)
        elif not self.temperature:
            self.embedding = nn.Embedding(1, self.dim_in)

        if self.temperature:
            self.temperature_proj_atom = pyg_nn.Linear(1, self.dim_in*2, bias=True)
        elif self.atom_types:
            self.bias = nn.Parameter(torch.zeros(self.dim_in*2))
        self.activation = nn.SiLU(inplace=True)
        
        if self.temperature or self.atom_types:
            self.encoder_atom = nn.Sequential(self.activation,
                                        pyg_nn.Linear(self.dim_in*2, self.dim_in),
                                        self.activation)
        if self.invariant:
            dim_edge = dim_rbf
        else:
            dim_edge = dim_rbf + 3
        
        self.encoder_edge = nn.Sequential(pyg_nn.Linear(dim_edge, self.dim_in*2),
                                        self.activation,
                                        pyg_nn.Linear(self.dim_in*2, self.dim_in),
                                        self.activation)

        self.rbf = ExpNormalSmearing(0.0,radius,dim_rbf,False)
        
        

    def forward(self, batch):
        batch.atomic_numbers = batch.x.view(-1).long()

        if self.temperature and self.atom_types:
            x = self.embedding(batch.x) + self.temperature_proj_atom(batch.temperature.unsqueeze(-1))[batch.batch]
        elif not self.temperature and self.atom_types:
            x = self.embedding(batch.x) + self.bias
        elif self.temperature and not self.atom_types:
            x = self.temperature_proj_atom(batch.temperature.unsqueeze(-1))[batch.batch]
        else:
            batch.x = self.embedding.weight.repeat(batch.x.shape[0],1)
        
        if self.temperature or self.atom_types:
            batch.x = self.encoder_atom(x)

        radial_features = self.rbf(batch.cart_dist)
        if self.invariant:
            batch.edge_attr = self.encoder_edge(radial_features)
        else:
            batch.edge_attr = self.encoder_edge(
                torch.cat([radial_features, batch.cart_dir], dim=-1)
            )
        return batch

class LocalMessagePassing(pyg_nn.conv.MessagePassing):
    """
    Local geometric message passing adapted from the CartNet implementation.
    Parameters:
        dim_in (int): Dimension of the input node features.
        use_envelope (bool, optional): If True, applies an envelope function to the distances. Defaults to True.
    Attributes:
        dim_in (int): Dimension of the input node features.
        activation (nn.Module): Activation function (SiLU) used in the layer.
        MLP_aggr (nn.Sequential): MLP used for aggregating messages.
        MLP_gate (nn.Sequential): MLP used for computing gating coefficients.
        norm (nn.BatchNorm1d): Batch normalization applied to the gating coefficients.
        norm2 (nn.BatchNorm1d): Batch normalization applied to the aggregated messages.
        use_envelope (bool): Indicates if the envelope function is used.
        envelope (CosineCutoff): Envelope function applied to the distances.
    """
    
    def __init__(self, 
        dim_in: int, 
        use_envelope: bool = True,
    ):
        super().__init__()
        self.dim_in = dim_in
        self.activation = nn.SiLU(inplace=True) 
        self.MLP_aggr = nn.Sequential(
            pyg_nn.Linear(dim_in*3, dim_in, bias=True),
            self.activation,
            pyg_nn.Linear(dim_in, dim_in, bias=True),
        )
        self.MLP_gate = nn.Sequential(
            pyg_nn.Linear(dim_in*3, dim_in, bias=True),
            self.activation,
            pyg_nn.Linear(dim_in, dim_in, bias=True),
        )
        
        self.norm = nn.BatchNorm1d(dim_in)
        self.norm2 = nn.BatchNorm1d(dim_in)
        self.use_envelope = use_envelope
        self.envelope = CosineCutoff(0, cfg.radius)
        

    def forward(self, batch):

        x, e, edge_index, dist = batch.x, batch.edge_attr, batch.edge_index, batch.cart_dist
        """
        x               : [n_nodes, dim_in]
        e               : [n_edges, dim_in]
        edge_index      : [2, n_edges]
        dist            : [n_edges]
        batch           : [n_nodes]
        """
        
        x_in = x
        e_in = e

        x, e = self.propagate(edge_index,
                                Xx=x, Ee=e,
                                He=dist,
                            )
 
        batch.x = self.activation(x) + x_in
        
        batch.edge_attr = e_in + e 

        return batch


    def message(self, Xx_i, Ee, Xx_j, He):
        """
        x_i           : [n_edges, dim_in]
        x_j           : [n_edges, dim_in]
        e             : [n_edges, dim_in]
        """

        e_ij = self.MLP_gate(torch.cat([Xx_i, Xx_j, Ee], dim=-1))
        e_ij = F.sigmoid(self.norm(e_ij))
        
        if self.use_envelope:
            sigma_ij = self.envelope(He).unsqueeze(-1)*e_ij
        else:
            sigma_ij = e_ij
        
        self.e = sigma_ij
        return sigma_ij

    def aggregate(self, sigma_ij, index, Xx_i, Xx_j, Ee, Xx):
        """
        sigma_ij        : [n_edges, dim_in]  ; is the output from message() function
        index           : [n_edges]
        x_j           : [n_edges, dim_in]
        """
        dim_size = Xx.shape[0]  

        sender = self.MLP_aggr(torch.cat([Xx_i, Xx_j, Ee], dim=-1))
        

        out = scatter(sigma_ij*sender, index, 0, None, dim_size,
                                   reduce='sum')

        return out

    def update(self, aggr_out):
        """
        aggr_out        : [n_nodes, dim_in] ; is the output from aggregate() function after the aggregation
        x             : [n_nodes, dim_in]
        """
        x = self.norm2(aggr_out)
       
        e_out = self.e
        del self.e

        return x, e_out

class Scalar_head(torch.nn.Module):
    """
    A head to predict scalar values.
    Args:
        dim_in (int): The dimension of the input features.
    """
    
    def __init__(self,
        dim_in
    ):
        super(Scalar_head, self).__init__()

        self.MLP = nn.Sequential(pyg_nn.Linear(dim_in, dim_in//2), 
                                nn.SiLU(inplace=True), 
                                pyg_nn.Linear(dim_in//2, 1))

    @staticmethod
    def _num_graphs(batch):
        dim_size = getattr(batch, "num_graphs", None)
        if dim_size is None and hasattr(batch, "ptr"):
            dim_size = batch.ptr.numel() - 1
        if dim_size is None:
            dim_size = int(batch.batch.max().item() + 1)
        return int(dim_size)

    @classmethod
    def _mean_pool(cls, values, batch):
        return scatter(
            values,
            batch.batch,
            dim=0,
            reduce="mean",
            dim_size=cls._num_graphs(batch),
        )

    def raw_prediction(self, batch):
        atom_prediction = self.MLP(batch.x)
        return self._mean_pool(atom_prediction, batch).squeeze(-1)

    def forward(self, batch):
        return self.raw_prediction(batch), batch.y


class CompositionOnlyHead(torch.nn.Module):
    """Geometry-independent composition baseline built from element fractions."""

    def __init__(self, dim_in):
        super().__init__()
        self.element_embedding = nn.Embedding(119, dim_in)
        nn.init.xavier_uniform_(self.element_embedding.weight)
        self.composition_mlp = nn.Sequential(
            pyg_nn.Linear(dim_in, dim_in // 2),
            nn.SiLU(inplace=True),
            pyg_nn.Linear(dim_in // 2, 1),
        )

    def composition_prediction(self, batch):
        atomic_numbers = batch.atomic_numbers.view(-1).long().clamp(min=0, max=118)
        element_features = self.element_embedding(atomic_numbers)
        composition_features = Scalar_head._mean_pool(element_features, batch)
        return self.composition_mlp(composition_features).squeeze(-1)

    def forward(self, batch):
        return self.composition_prediction(batch), batch.y


class CompositionResidualHead(CompositionOnlyHead):
    """Composition baseline plus a mean-pooled LGCNet structure residual."""

    def __init__(self, dim_in):
        super().__init__(dim_in)
        self.residual_mlp = nn.Sequential(
            pyg_nn.Linear(dim_in, dim_in // 2),
            nn.SiLU(inplace=True),
            pyg_nn.Linear(dim_in // 2, 1),
        )
        self.residual_scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, batch):
        composition_prediction = self.composition_prediction(batch)
        atom_residual = self.residual_mlp(batch.x)
        structure_residual = Scalar_head._mean_pool(atom_residual, batch).squeeze(-1)
        prediction = composition_prediction + self.residual_scale * structure_residual
        return prediction, batch.y


class FormationSignAuxResidualHead(CompositionResidualHead):
    """Composition residual regression with an auxiliary formation-sign task."""

    def __init__(self, dim_in, positive_threshold=0.0, sign_aux_weight=0.05):
        super().__init__(dim_in)
        self.positive_threshold = float(positive_threshold)
        self.sign_aux_weight = float(sign_aux_weight)
        self.sign_classifier = nn.Sequential(
            pyg_nn.Linear(dim_in, dim_in // 2),
            nn.SiLU(inplace=True),
            pyg_nn.Linear(dim_in // 2, 1),
        )
        self.last_auxiliary_loss = None
        self.last_auxiliary_metrics = {}

    def forward(self, batch):
        prediction, true = super().forward(batch)
        true = true.view(-1)

        graph_features = Scalar_head._mean_pool(batch.x, batch)
        positive_logit = self.sign_classifier(graph_features).squeeze(-1)
        positive_label = (true > self.positive_threshold).float()
        sign_loss = F.binary_cross_entropy_with_logits(
            positive_logit,
            positive_label,
        )
        self.last_auxiliary_loss = self.sign_aux_weight * sign_loss

        with torch.no_grad():
            predicted_positive = positive_logit >= 0.0
            self.last_auxiliary_metrics = {
                "formation_sign_bce": sign_loss.detach(),
                "formation_sign_accuracy": (
                    predicted_positive == positive_label.bool()
                ).float().mean().detach(),
                "formation_positive_fraction": positive_label.mean().detach(),
                "formation_predicted_positive_fraction": (
                    predicted_positive.float().mean().detach()
                ),
            }
        return prediction, true


class GraphMeanMLPHead(torch.nn.Module):
    """Mean-pool final node embeddings first, then regress with a graph MLP."""

    def __init__(self, dim_in):
        super().__init__()
        self.MLP = nn.Sequential(
            pyg_nn.Linear(dim_in, dim_in // 2),
            nn.SiLU(inplace=True),
            pyg_nn.Linear(dim_in // 2, 1),
        )

    def raw_prediction(self, batch):
        graph_features = Scalar_head._mean_pool(batch.x, batch)
        return self.MLP(graph_features).squeeze(-1)

    def forward(self, batch):
        return self.raw_prediction(batch), batch.y


class TwoStageBandgapHead(torch.nn.Module):
    """Metal/nonmetal gate plus positive-gap regression for band-gap targets."""

    def __init__(
        self,
        dim_in,
        metal_threshold=1e-8,
        classification_weight=0.1,
        nonmetal_regression_weight=0.1,
    ):
        super().__init__()
        self.metal_threshold = float(metal_threshold)
        self.classification_weight = float(classification_weight)
        self.nonmetal_regression_weight = float(nonmetal_regression_weight)
        self.classifier = nn.Sequential(
            pyg_nn.Linear(dim_in, dim_in // 2),
            nn.SiLU(inplace=True),
            pyg_nn.Linear(dim_in // 2, 1),
        )
        self.regressor = nn.Sequential(
            pyg_nn.Linear(dim_in, dim_in // 2),
            nn.SiLU(inplace=True),
            pyg_nn.Linear(dim_in // 2, 1),
        )
        self.last_auxiliary_loss = None
        self.last_auxiliary_metrics = {}

    def forward(self, batch):
        graph_features = Scalar_head._mean_pool(batch.x, batch)
        nonmetal_logit = self.classifier(graph_features).squeeze(-1)
        positive_gap = F.softplus(self.regressor(graph_features).squeeze(-1))
        nonmetal_probability = torch.sigmoid(nonmetal_logit)
        prediction = nonmetal_probability * positive_gap

        true = batch.y.view(-1)
        nonmetal_label = (true > self.metal_threshold).float()
        classification_loss = F.binary_cross_entropy_with_logits(
            nonmetal_logit,
            nonmetal_label,
        )
        nonmetal_mask = nonmetal_label > 0.5
        if nonmetal_mask.any():
            positive_regression_loss = F.l1_loss(
                positive_gap[nonmetal_mask],
                true[nonmetal_mask],
            )
        else:
            positive_regression_loss = positive_gap.new_zeros(())
        self.last_auxiliary_loss = (
            self.classification_weight * classification_loss
            + self.nonmetal_regression_weight * positive_regression_loss
        )
        with torch.no_grad():
            predicted_nonmetal = nonmetal_probability >= 0.5
            self.last_auxiliary_metrics = {
                "nonmetal_bce": classification_loss.detach(),
                "nonmetal_accuracy": (
                    predicted_nonmetal == nonmetal_label.bool()
                ).float().mean().detach(),
                "positive_gap_l1": positive_regression_loss.detach(),
                "nonmetal_fraction": nonmetal_label.mean().detach(),
            }
        return prediction, true


def build_property_head(
    dim_in,
    target="",
    head_type="legacy",
    bandgap_metal_threshold=1e-8,
    bandgap_aux_classification_weight=0.1,
    bandgap_nonmetal_regression_weight=0.1,
    formation_positive_threshold=0.0,
    formation_sign_aux_weight=0.05,
):
    """Construct the retained heads plus explicit band-gap challengers."""
    del target
    if head_type == "legacy":
        return Scalar_head(dim_in)
    if head_type == "composition_residual":
        return CompositionResidualHead(dim_in)
    if head_type == "formation_sign_aux":
        return FormationSignAuxResidualHead(
            dim_in,
            positive_threshold=formation_positive_threshold,
            sign_aux_weight=formation_sign_aux_weight,
        )
    if head_type == "graph_mean_mlp":
        return GraphMeanMLPHead(dim_in)
    if head_type == "bandgap_two_stage":
        return TwoStageBandgapHead(
            dim_in,
            metal_threshold=bandgap_metal_threshold,
            classification_weight=bandgap_aux_classification_weight,
            nonmetal_regression_weight=bandgap_nonmetal_regression_weight,
        )
    raise ValueError(
        "property_head must be legacy, composition_residual, formation_sign_aux, "
        "graph_mean_mlp, or bandgap_two_stage"
    )
