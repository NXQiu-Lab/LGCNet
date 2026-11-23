"""
Original implementation from
https://github.com/divelab/AIRS/blob/main/OpenMat/ComFormer

modified to add temperature

"""


import torch
from torch import nn
from models.comformer_conv import ComformerConv, ComformerConv_edge, ComformerConvEqui
from models.local_backbone import Cholesky_head, Scalar_head
from models.utils import RBFExpansion
import torch_geometric.nn as pyg_nn
import torch.nn.functional as F
from models.attention import Attention


def bond_cosine(r1, r2):
    bond_cosine = torch.sum(r1 * r2, dim=-1) / (
        torch.norm(r1, dim=-1) * torch.norm(r2, dim=-1)
    )
    bond_cosine = torch.clamp(bond_cosine, -1, 1)
    return bond_cosine




class eComformer(nn.Module): 
    """att pyg implementation."""

    def __init__(self, dim_in, head):
        """Set up att modules."""
        super().__init__()
        self.dim_in = dim_in
        self.embedding = nn.Embedding(119,self.dim_in)
        self.embedding_feat = nn.Embedding(119,self.dim_in)
        self.rbf = nn.Sequential(
            RBFExpansion(
                vmin=-4.0,
                vmax=0.0,
                bins=self.dim_in,
            ),
            nn.Linear(self.dim_in, self.dim_in),
            nn.Softplus(),
        )
        self.rbf_super = nn.Sequential(
            RBFExpansion(
                vmin=-4.0,
                vmax=0.0,
                bins=self.dim_in,
            ),
            nn.Linear(self.dim_in, self.dim_in),
            nn.Softplus(),
        )

        self.rbf_feat = nn.Sequential(
            RBFExpansion(
                vmin=-4.0,
                vmax=0.0,
                bins=self.dim_in,
            ),
            nn.Linear(self.dim_in, self.dim_in),
            nn.Softplus(),
        )

        self.att_layers = nn.ModuleList(
            [
                ComformerConv(in_channels=self.dim_in, out_channels=self.dim_in, heads=1, edge_dim=self.dim_in)
                for _ in range(3)
            ]
        )

        self.att_layers_super = nn.ModuleList(
            [
                ComformerConv(in_channels=self.dim_in, out_channels=self.dim_in, heads=1, edge_dim=self.dim_in)
                for _ in range(3)
            ]
        )

        self.att_layers_fuse = nn.ModuleList(
            [
                ComformerConv(in_channels=self.dim_in, out_channels=self.dim_in, heads=1, edge_dim=self.dim_in, use_edge=False)
                for _ in range(3)
            ]
        )

        self.att_layers_feat = nn.ModuleList(
            [
                ComformerConv(in_channels=self.dim_in, out_channels=self.dim_in, heads=1, edge_dim=self.dim_in)
                for _ in range(3)
            ]
        )

        self.alpha_node = nn.ParameterList(
            [
                nn.Parameter(torch.ones(3), requires_grad=True)
                for _ in range(3)
            ]
        )
        self.alpha_super = nn.ParameterList(
            [
                nn.Parameter(torch.zeros(1), requires_grad=True)
                for _ in range(3)
            ]
        )

        self.equi_update = ComformerConvEqui(in_channels=self.dim_in, out_channels=self.dim_in, edge_dim=self.dim_in, use_second_order_repr=True)

        self.attention = Attention(self.dim_in, self.dim_in, 1)

        
        self.head = Scalar_head(dim_in)

    def forward(self, data) -> torch.Tensor:
        node_features = self.embedding(data.x)
        n_nodes = node_features.shape[0]
        edge_feat = -0.75 / data.cart_dist.squeeze(-1)
        edge_feat_super = -0.75 / data.offset_cell_dist.squeeze(-1)
        num_edge = edge_feat.shape[0]
        edge_features = self.rbf(edge_feat)
        edge_features_super = self.rbf_super(edge_feat_super)


        device = data.x.device
        natoms = data.x.size(0)
        max_batch = int(data.batch.max().item() + 1)
        data.superatom_index = torch.repeat_interleave(torch.arange(len(data.num_superedged), device=device), data.num_superedged).unsqueeze(0).repeat(2,1)

        # Compute SuperNode embeddings
        x_super = self.embedding_feat(data.x)  # shape: [N, d_feat]
        supernode_features = self.attention(x_super, data.update_superatom_index, data.batch).squeeze(1)
        atom_indices = torch.arange(natoms, device=device)
        # Each atom’s corresponding supernode index is given by:
        supernode_indices_per_atom = natoms + data.batch  # shape: [N]
        # Build edges from each atom to its supernode (and vice versa) without a loop.
        edge_index = torch.cat([
            torch.stack([atom_indices, supernode_indices_per_atom], dim=0),
            torch.stack([supernode_indices_per_atom, atom_indices], dim=0)
        ], dim=1)
        data.fuse_index = edge_index



        inv_cell = torch.inverse(data.cell)
        frac_pos = torch.einsum('ij,ikj->ik', data.pos, inv_cell[data.batch].transpose(1,2))
        for i, (att_layer, att_layer_super, att_layer_fuse, att_layer_feat, alpha, alpha_super) in enumerate(zip(self.att_layers, self.att_layers_super, self.att_layers_fuse, self.att_layers_feat, self.alpha_node, self.alpha_super)):
            nodes = att_layer(node_features.clone(), data.edge_index, edge_features)
            nodes_super = att_layer_super(supernode_features, data.superatom_index, edge_features_super)
            nodes_fuse = torch.cat([node_features, supernode_features], dim=0)
            nodes_fuse = att_layer_fuse(nodes_fuse, data.fuse_index, None)
            feat_index = pyg_nn.radius_graph(node_features.clone(), r=1, batch=data.batch, loop=False)
            fract_vector = frac_pos[feat_index[1]] - frac_pos[feat_index[0]]
            fract_vector = fract_vector - torch.round(fract_vector)
            cart_vector = torch.einsum('ij,ikj->ik', fract_vector, data.cell[data.batch[feat_index[0]]].transpose(1,2))
            cart_dist = torch.norm(cart_vector, p=2, dim=-1)
            feat_edge_feat = -0.75 / cart_dist
            feat_edge_features = self.rbf_feat(feat_edge_feat)
            nodes_feat = att_layer_feat(node_features.clone(), feat_index, feat_edge_features)
            alpha = F.softmax(alpha, dim=0)
            alpha_super = F.sigmoid(alpha_super)
            node_features = alpha[0] * nodes + alpha[1] * nodes_fuse[:data.x.shape[0]] + alpha[2] * nodes_feat
            supernode_features = alpha_super * nodes_fuse[data.x.shape[0]:] + (1-alpha_super) * nodes_super
            if i == 0:
                node_features = self.equi_update(data, node_features, data.edge_index, edge_features)


        data.x = node_features

        return self.head(data)




class iComformer(nn.Module): # iComFormer
    """att pyg implementation."""

    def __init__(self, dim_in, head):
        """Set up att modules."""
        super().__init__()
        self.dim_in = dim_in
        self.embedding = nn.Embedding(119,self.dim_in)
        self.embedding_feat = nn.Embedding(119,self.dim_in)
        self.rbf = nn.Sequential(
            RBFExpansion(
                vmin=-4.0,
                vmax=0.0,
                bins=self.dim_in,
            ),
            nn.Linear(self.dim_in, self.dim_in),
            nn.Softplus(),
        )
        self.rbf_super = nn.Sequential(
            RBFExpansion(
                vmin=-4.0,
                vmax=0.0,
                bins=self.dim_in,
            ),
            nn.Linear(self.dim_in, self.dim_in),
            nn.Softplus(),
        )

        self.rbf_feat = nn.Sequential(
            RBFExpansion(
                vmin=-4.0,
                vmax=0.0,
                bins=self.dim_in,
            ),
            nn.Linear(self.dim_in, self.dim_in),
            nn.Softplus(),
        )

        self.rbf_angle = nn.Sequential(
            RBFExpansion(
                vmin=-1.0,
                vmax=1.0,
                bins=self.dim_in,
            ),
            nn.Linear(self.dim_in, self.dim_in),
            nn.Softplus(),
        )

        self.rbf_angle_super = nn.Sequential(
            RBFExpansion(
                vmin=-1.0,
                vmax=1.0,
                bins=self.dim_in,
            ),
            nn.Linear(self.dim_in, self.dim_in),
            nn.Softplus(),
        )

        

        self.att_layers = nn.ModuleList(
            [
                ComformerConv(in_channels=self.dim_in, out_channels=self.dim_in, heads=1, edge_dim=self.dim_in)
                for _ in range(4)
            ]
        )

        self.att_layers_super = nn.ModuleList(
            [
                ComformerConv(in_channels=self.dim_in, out_channels=self.dim_in, heads=1, edge_dim=self.dim_in)
                for _ in range(3)
            ]
        )

        self.att_layers_fuse = nn.ModuleList(
            [
                ComformerConv(in_channels=self.dim_in, out_channels=self.dim_in, heads=1, edge_dim=self.dim_in, use_edge=False)
                for _ in range(3)
            ]
        )

        self.att_layers_feat = nn.ModuleList(
            [
                ComformerConv(in_channels=self.dim_in, out_channels=self.dim_in, heads=1, edge_dim=self.dim_in)
                for _ in range(3)
            ]
        )

        self.alpha_node = nn.ParameterList(
            [
                nn.Parameter(torch.ones(3), requires_grad=True)
                for _ in range(3)
            ]
        )
        self.alpha_super = nn.ParameterList(
            [
                nn.Parameter(torch.zeros(1), requires_grad=True)
                for _ in range(3)
            ]
        )

        self.edge_update_layer = ComformerConv_edge(in_channels=self.dim_in, out_channels=self.dim_in, heads=1, edge_dim=self.dim_in)
        self.edge_update_layer_super = ComformerConv_edge(in_channels=self.dim_in, out_channels=self.dim_in, heads=1, edge_dim=self.dim_in)
        self.super_edge_update_layer = ComformerConv_edge(in_channels=self.dim_in, out_channels=self.dim_in, heads=1, edge_dim=self.dim_in)
        
        self.attention = Attention(self.dim_in, self.dim_in, 1)
        
        self.head = Scalar_head(dim_in)

    def forward(self, data) -> torch.Tensor:
        device = data.x.device
        natoms = data.x.size(0)
        max_batch = int(data.batch.max().item() + 1)
        data.superatom_index = torch.repeat_interleave(torch.arange(len(data.num_superedged), device=device), data.num_superedged).unsqueeze(0).repeat(2,1)

        node_features = self.embedding(data.x) 
        edge_feat = -0.75 / data.cart_dist # [num_edges]
        edge_nei_len = -0.75 / torch.norm(data.cell, dim=-1) # [num_batch, 3]
        edge_nei_len = edge_nei_len[data.batch[data.edge_index[0]]] # [num_edges, 3]
        edge_nei_angle = bond_cosine(data.cell[data.batch[data.edge_index[0]]], data.cart_dir.unsqueeze(1).repeat(1, 3, 1)) # [num_edges, 3, 3] -> [num_edges, 3]
        
        num_edge = edge_feat.shape[0]
        edge_features = self.rbf(edge_feat).squeeze(1)
        edge_nei_len = self.rbf(edge_nei_len.reshape(-1)).reshape(num_edge, 3, -1)
        edge_nei_angle = self.rbf_angle(edge_nei_angle.reshape(-1)).reshape(num_edge, 3, -1)

        node_features = self.att_layers[0](node_features, data.edge_index, edge_features) 
        edge_features = self.edge_update_layer(edge_features, edge_nei_len, edge_nei_angle)

        num_edge = data.offset_cell_dist.shape[0]
        edge_feat_super = -0.75 / data.offset_cell_dist.squeeze(-1)
        edge_nei_len_super = -0.75 / torch.norm(data.cell, dim=-1) # [num_batch, 3]
        edge_nei_len_super = edge_nei_len_super[data.superatom_index[0]] # [num_edges, 3]
        edge_features_super = self.rbf_super(edge_feat_super).squeeze(1)
        
        super_edge_nei_angle = bond_cosine(data.cell[data.superatom_index[0]], data.offset_cell_dir.unsqueeze(1).repeat(1, 3, 1)) # [num_edges, 3, 3] -> [num_edges, 3]
        edge_nei_len_super = self.rbf_super(edge_nei_len_super.reshape(-1)).reshape(num_edge, 3, -1)
        edge_nei_angle_super = self.rbf_angle_super(super_edge_nei_angle.reshape(-1)).reshape(num_edge, 3, -1)
        edge_features_super = self.edge_update_layer_super(edge_features_super, edge_nei_len_super, edge_nei_angle_super)

        

        # Compute SuperNode embeddings
        x_super = self.embedding_feat(data.x)  # shape: [N, d_feat]
        supernode_features = self.attention(x_super, data.update_superatom_index, data.batch).squeeze(1)
        atom_indices = torch.arange(natoms, device=device)
        # Each atom’s corresponding supernode index is given by:
        supernode_indices_per_atom = natoms + data.batch  # shape: [N]
        # Build edges from each atom to its supernode (and vice versa) without a loop.
        edge_index = torch.cat([
            torch.stack([atom_indices, supernode_indices_per_atom], dim=0),
            torch.stack([supernode_indices_per_atom, atom_indices], dim=0)
        ], dim=1)
        data.fuse_index = edge_index

        inv_cell = torch.inverse(data.cell)
        frac_pos = torch.einsum('ij,ikj->ik', data.pos, inv_cell[data.batch].transpose(1,2))
        for i, (att_layer, att_layer_super, att_layer_fuse, att_layer_feat, alpha, alpha_super) in enumerate(zip(self.att_layers[1:], self.att_layers_super, self.att_layers_fuse, self.att_layers_feat, self.alpha_node, self.alpha_super)):
            nodes = att_layer(node_features.clone(), data.edge_index, edge_features)
            nodes_super = att_layer_super(supernode_features, data.superatom_index, edge_features_super)
            nodes_fuse = torch.cat([node_features, supernode_features], dim=0)
            nodes_fuse = att_layer_fuse(nodes_fuse, data.fuse_index, None)
            feat_index = pyg_nn.radius_graph(node_features.clone(), r=1, batch=data.batch, loop=False)
            fract_vector = frac_pos[feat_index[1]] - frac_pos[feat_index[0]]
            fract_vector = fract_vector - torch.round(fract_vector)
            cart_vector = torch.einsum('ij,ikj->ik', fract_vector, data.cell[data.batch[feat_index[0]]].transpose(1,2))
            cart_dist = torch.norm(cart_vector, p=2, dim=-1)
            feat_edge_feat = -0.75 / cart_dist
            feat_edge_features = self.rbf_feat(feat_edge_feat)
            nodes_feat = att_layer_feat(node_features.clone(), feat_index, feat_edge_features)
            alpha = F.softmax(alpha, dim=0)
            alpha_super = F.sigmoid(alpha_super)
            node_features = alpha[0] * nodes + alpha[1] * nodes_fuse[:data.x.shape[0]] + alpha[2] * nodes_feat
            supernode_features = alpha_super * nodes_fuse[data.x.shape[0]:] + (1-alpha_super) * nodes_super
            


        data.x = node_features
        return self.head(data)



