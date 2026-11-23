import torch
import torch.nn as nn
from torch_geometric.utils import softmax
from torch_scatter import scatter

from models.utils import ExpNormalSmearing


class GlobalBridgeBlock(nn.Module):
    """
    Global virtual-node communication block for LGCNet.

    Atoms write to learnable per-graph virtual slots through attention. The
    virtual slots can optionally communicate with each other, then broadcast a
    residual update back to atom features.
    """

    def __init__(
        self,
        node_dim: int,
        num_virtual_nodes: int = 4,
        virtual_dim: int = 256,
        num_heads: int = 4,
        basis_dim: int = 16,
        dropout: float = 0.1,
        mix_slots: bool = False,
        broadcast_self: bool = False,
    ):
        super().__init__()

        if num_virtual_nodes < 1:
            raise ValueError("num_virtual_nodes must be greater than 0")
        if virtual_dim % num_heads != 0:
            raise ValueError("virtual_dim must be divisible by num_heads")
        if node_dim % num_heads != 0:
            raise ValueError("node_dim must be divisible by num_heads")

        self.node_dim = node_dim
        self.num_virtual_nodes = num_virtual_nodes
        self.virtual_dim = virtual_dim
        self.num_heads = num_heads
        self.mix_slots = mix_slots
        self.broadcast_self = broadcast_self
        self.virtual_head_dim = virtual_dim // num_heads
        self.node_head_dim = node_dim // num_heads

        self.virtual_embedding = nn.Embedding(num_virtual_nodes, virtual_dim)
        self.virtual_rbf = ExpNormalSmearing(0.0, 1.0, basis_dim, False)

        self.agg_q = nn.Linear(virtual_dim, virtual_dim, bias=False)
        self.agg_k = nn.Linear(node_dim, virtual_dim, bias=False)
        self.agg_v = nn.Linear(node_dim, virtual_dim, bias=False)
        self.agg_e = nn.Linear(basis_dim, virtual_dim, bias=False)
        self.agg_attention = nn.Parameter(
            torch.empty(1, num_heads, self.virtual_head_dim)
        )
        self.agg_norm = nn.LayerNorm(virtual_dim)

        if self.mix_slots:
            mixer_layer = nn.TransformerEncoderLayer(
                d_model=virtual_dim,
                nhead=num_heads,
                dim_feedforward=virtual_dim * 2,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.slot_mixer = nn.TransformerEncoder(mixer_layer, num_layers=1)
        else:
            self.slot_mixer = None

        self.broadcast_q = nn.Linear(node_dim, node_dim, bias=False)
        self.broadcast_k = nn.Linear(virtual_dim, node_dim, bias=False)
        self.broadcast_v = nn.Linear(virtual_dim, node_dim, bias=False)
        self.broadcast_e = nn.Linear(basis_dim, node_dim, bias=False)
        self.broadcast_attention = nn.Parameter(
            torch.empty(1, num_heads, self.node_head_dim)
        )
        self.broadcast_out = nn.Sequential(
            nn.LayerNorm(node_dim),
            nn.SiLU(inplace=True),
            nn.Linear(node_dim, node_dim, bias=False),
        )

        if self.broadcast_self:
            self.self_k = nn.Linear(node_dim, node_dim, bias=False)
            self.self_v = nn.Linear(node_dim, node_dim, bias=False)
            self.self_edge_embedding = nn.Parameter(torch.zeros(1, basis_dim))
        else:
            self.self_k = None
            self.self_v = None
            self.self_edge_embedding = None

        self.activation = nn.LeakyReLU()
        self.dropout = nn.Dropout(dropout)
        self.residual_scale = nn.Parameter(torch.tensor(0.1))

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.virtual_embedding.weight)
        self._reset_linear(self.agg_q)
        self._reset_linear(self.agg_k)
        self._reset_linear(self.agg_v)
        self._reset_linear(self.agg_e)
        self._reset_linear(self.broadcast_q)
        self._reset_linear(self.broadcast_k)
        self._reset_linear(self.broadcast_v)
        self._reset_linear(self.broadcast_e)
        self._reset_linear(self.broadcast_out[-1])
        if self.self_k is not None:
            self._reset_linear(self.self_k)
            self._reset_linear(self.self_v)
            nn.init.zeros_(self.self_edge_embedding)
        nn.init.xavier_uniform_(self.agg_attention)
        nn.init.xavier_uniform_(self.broadcast_attention)

    @staticmethod
    def _reset_linear(layer):
        nn.init.xavier_uniform_(layer.weight)
        if layer.bias is not None:
            nn.init.zeros_(layer.bias)

    def forward(self, batch):
        if batch.x.numel() == 0:
            return batch

        batch_idx = batch.batch
        num_graphs = int(batch_idx.max().item() + 1)

        atom_to_virtual, virtual_to_atom, edge_attr = self._build_virtual_edges(
            batch, num_graphs
        )
        virtual_x = self._init_virtual_nodes(batch.x.device, num_graphs)

        virtual_x = virtual_x + self._aggregate_atoms(
            batch.x, virtual_x, atom_to_virtual, edge_attr
        )
        virtual_x = self._mix_virtual_slots(virtual_x, num_graphs)
        update = self._broadcast_virtuals(
            virtual_x, batch.x, virtual_to_atom, edge_attr
        )

        batch.x = batch.x + self.residual_scale * self.dropout(update)
        return batch

    def _init_virtual_nodes(self, device, num_graphs):
        virtual_ids = torch.arange(self.num_virtual_nodes, device=device)
        virtual_x = self.virtual_embedding(virtual_ids)
        virtual_x = virtual_x.unsqueeze(1).repeat(1, num_graphs, 1)
        return virtual_x.reshape(self.num_virtual_nodes * num_graphs, -1)

    def _mix_virtual_slots(self, virtual_x, num_graphs):
        if self.slot_mixer is None:
            return virtual_x

        virtual_x = virtual_x.view(self.num_virtual_nodes, num_graphs, self.virtual_dim)
        virtual_x = virtual_x.transpose(0, 1)
        virtual_x = self.slot_mixer(virtual_x)
        virtual_x = virtual_x.transpose(0, 1).reshape(
            self.num_virtual_nodes * num_graphs, self.virtual_dim
        )
        return virtual_x

    def _build_virtual_edges(self, batch, num_graphs):
        batch_idx = batch.batch
        device = batch.x.device
        num_atoms = batch.x.shape[0]

        weights = self._normalized_center_distance(batch, num_graphs)
        edge_attr = self.virtual_rbf(weights)
        edge_attr = edge_attr.repeat(self.num_virtual_nodes, 1)

        atom_index = torch.arange(num_atoms, device=device)
        atom_index = atom_index.repeat(self.num_virtual_nodes)

        level_offset = torch.arange(self.num_virtual_nodes, device=device) * num_graphs
        virtual_index = batch_idx.repeat(self.num_virtual_nodes)
        virtual_index = virtual_index.view(self.num_virtual_nodes, num_atoms)
        virtual_index = virtual_index + level_offset.unsqueeze(1)
        virtual_index = virtual_index.reshape(-1)

        atom_to_virtual = torch.stack((atom_index, virtual_index), dim=0)
        virtual_to_atom = torch.stack((virtual_index, atom_index), dim=0)

        return atom_to_virtual, virtual_to_atom, edge_attr

    @staticmethod
    def _normalized_center_distance(batch, num_graphs):
        center = scatter(batch.pos, batch.batch, dim=0, reduce="mean", dim_size=num_graphs)
        distance = (batch.pos - center[batch.batch]).norm(p=2, dim=-1)
        max_distance = scatter(
            distance, batch.batch, dim=0, reduce="max", dim_size=num_graphs
        )
        max_distance = max_distance[batch.batch].clamp_min(1.0e-6)
        return (distance / max_distance).clamp(max=1.0 - 1.0e-6)

    def _aggregate_atoms(self, atom_x, virtual_x, edge_index, edge_attr):
        src, dst = edge_index

        q = self.agg_q(virtual_x)[dst]
        k = self.agg_k(atom_x)[src]
        v = self.agg_v(atom_x)[src]
        e = self.agg_e(edge_attr)

        logits = self.activation(q + k + e)
        logits = logits.view(-1, self.num_heads, self.virtual_head_dim)
        logits = (logits * self.agg_attention).sum(dim=-1)

        weights = softmax(logits, dst, num_nodes=virtual_x.shape[0]).unsqueeze(-1)
        v = v.view(-1, self.num_heads, self.virtual_head_dim)
        message = (weights * v).reshape(-1, self.virtual_dim)

        update = scatter(
            message, dst, dim=0, reduce="sum", dim_size=virtual_x.shape[0]
        )
        return self.agg_norm(update)

    def _broadcast_virtuals(self, virtual_x, atom_x, edge_index, edge_attr):
        src, dst = edge_index

        q = self.broadcast_q(atom_x)[dst]
        k = self.broadcast_k(virtual_x)[src]
        v = self.broadcast_v(virtual_x)[src]
        e = self.broadcast_e(edge_attr)

        if self.broadcast_self:
            atom_index = torch.arange(atom_x.shape[0], device=atom_x.device)
            q_self = self.broadcast_q(atom_x)
            k_self = self.self_k(atom_x)
            v_self = self.self_v(atom_x)
            e_self = self.broadcast_e(
                self.self_edge_embedding.expand(atom_x.shape[0], -1)
            )

            q = torch.cat((q, q_self), dim=0)
            k = torch.cat((k, k_self), dim=0)
            v = torch.cat((v, v_self), dim=0)
            e = torch.cat((e, e_self), dim=0)
            dst = torch.cat((dst, atom_index), dim=0)

        logits = self.activation(q + k + e)
        logits = logits.view(-1, self.num_heads, self.node_head_dim)
        logits = (logits * self.broadcast_attention).sum(dim=-1)

        weights = softmax(logits, dst, num_nodes=atom_x.shape[0]).unsqueeze(-1)
        v = v.view(-1, self.num_heads, self.node_head_dim)
        message = (weights * v).reshape(-1, self.node_dim)

        update = scatter(
            message, dst, dim=0, reduce="sum", dim_size=atom_x.shape[0]
        )
        return self.broadcast_out(update)