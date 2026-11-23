
import torch
import torch_geometric.nn as pyg_nn
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.graphgym.config import cfg
from torch_scatter import scatter
from models.utils import ExpNormalSmearing, CosineCutoff
from models.attention import Attention

from torch_scatter import scatter

class Prism(torch.nn.Module):
    def __init__(self, 
        dim_in: int, 
        dim_rbf: int, 
        num_layers: int,
        radius: float = 5.0,
        invariant: bool = False,
        use_envelope: bool = True,):
        super().__init__()

        self.activation = nn.SiLU(inplace=True)
        self.encoder = Encoder(dim_in, dim_rbf=dim_rbf, radius=radius, invariant=invariant)
        self.dim_in = dim_in

        layers = []
        layer_super = []
        enc_edge = []
        layer_feat = []
        layer_fuse = []
        alpha_node = []
        alpha_super = []
        dim_edge = dim_rbf + 3
        self.radius_feat = cfg.radius_feat
        for i in range(num_layers):
            layers.append(CartNet_layer(
                dim_in=dim_in,
                use_envelope=use_envelope,
                radius = cfg.radius,
            ))
            layer_super.append(CartNet_layer(
                dim_in=dim_in,
                use_envelope=True,
                radius=cfg.radius_cell
            ))
            layer_fuse.append(CartNet_layer(
                dim_in=dim_in,
                use_envelope=False,
                edge=False,
                radius=15.0
            ))
            layer_feat.append(CartNet_layer(
                dim_in=dim_in,
                use_envelope=True,
                edge=True,
                radius=self.radius_feat
            ))
            
            alpha_node.append(nn.Parameter(torch.ones(3)))
            alpha_super.append(nn.Parameter(torch.zeros(1)))
            enc_edge.append(nn.Sequential(pyg_nn.Linear(dim_edge, dim_in),
                                        nn.SiLU(inplace=True),
                                        pyg_nn.Linear(dim_in, dim_in),
                                        nn.SiLU(inplace=True)))
         
           
                                            
                                    
        self.rbf = ExpNormalSmearing(0.0,cfg.rbf_feat,dim_rbf,False)
        self.layers = torch.nn.Sequential(*layers)
        self.layer_super = torch.nn.Sequential(*layer_super)
        self.layer_fuse = torch.nn.Sequential(*layer_fuse)
        self.alpha_node = torch.nn.ParameterList(alpha_node)
        self.alpha_super = torch.nn.ParameterList(alpha_super)
        self.layer_feat = torch.nn.Sequential(*layer_feat)
        self.enc_edge = torch.nn.Sequential(*enc_edge)

        self.head = Scalar_head(dim_in)
        
    def forward(self, batch):
        batch = self.encoder(batch)

        inv_cell = torch.inverse(batch.cell)
        frac_pos = torch.einsum('ij,ikj->ik', batch.pos, inv_cell[batch.batch].transpose(1,2))
        for i, (layer, layer_super, layer_fuse, alpha, alpha_super, layer_feat, edge_enc) in enumerate(zip(self.layers, self.layer_super, self.layer_fuse, self.alpha_node, self.alpha_super, self.layer_feat, self.enc_edge)):
            
            x, batch.edge_attr = layer(batch.x.clone(), batch.edge_attr, batch.edge_index, batch.cart_dist)
            x_super, batch.edge_attr_super = layer_super(batch.x_super.clone(), batch.edge_attr_super, batch.superatom_index, batch.offset_cell_dist)
            x_fuse = torch.cat([batch.x, batch.x_super], dim=0)
            x_fuse = layer_fuse(x_fuse, None, batch.fuse_index, batch.cart_dist)
            feat_index = pyg_nn.radius_graph(batch.x.clone(), r=self.radius_feat, batch=batch.batch, loop=False)
            fract_vector = frac_pos[feat_index[1]] - frac_pos[feat_index[0]]
            fract_vector = fract_vector - torch.round(fract_vector)
            cart_vector = torch.einsum('ij,ikj->ik', fract_vector, batch.cell[batch.batch[feat_index[0]]].transpose(1,2))
            cart_dist = torch.norm(cart_vector, p=2, dim=-1)
            cart_dir = torch.nn.functional.normalize(cart_vector, p=2, dim=-1)
            edge_feat = edge_enc(torch.cat([cart_dir, self.rbf(cart_dist)], dim=-1))
            feat_dist = torch.norm( batch.x[feat_index[0]] - batch.x[feat_index[1]], dim=-1)
            x_feat, _ = layer_feat(batch.x.clone(), edge_feat, feat_index, feat_dist)
            alpha = F.softmax(alpha, dim=0)
            alpha_super = F.sigmoid(alpha_super)
            batch.x = alpha[0]*x_fuse[:batch.x.shape[0]] + alpha[1]*x + alpha[2]*x_feat 
            batch.x_super = alpha_super*x_fuse[batch.x.shape[0]:] + (1-alpha_super)*x_super
            del _
        
        pred, true = self.head(batch)
        return pred, true

    
class Encoder(torch.nn.Module):
    def __init__(
        self,
        dim_in: int,
        dim_rbf: int,
        radius: float = 5.0,
        invariant: bool = False, 
    ):
        super(Encoder, self).__init__()
        self.dim_in = dim_in
        self.invariant = invariant
        self.embedding_feat = nn.Embedding(119, self.dim_in)
        self.embedding = nn.Embedding(119, self.dim_in*2)
        torch.nn.init.xavier_uniform_(self.embedding.weight.data)
        self.bias = torch.nn.Parameter(torch.zeros(self.dim_in*2))
        self.activation = nn.SiLU(inplace=True)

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
        self.encoder_selfloops_super = nn.Sequential(pyg_nn.Linear(dim_edge, self.dim_in*2),
                                        self.activation,
                                        pyg_nn.Linear(self.dim_in*2, self.dim_in),
                                        self.activation)

        self.rbf = ExpNormalSmearing(0.0,radius,dim_rbf,False)
        self.rbf_cell = ExpNormalSmearing(0.0,cfg.radius_cell,dim_rbf,False)
        self.attention = Attention(self.dim_in, self.dim_in, 1)

        

    def forward(self, batch):

        device = batch.x.device
        natoms = batch.x.size(0)
        max_batch = int(batch.batch.max().item() + 1)
        batch.superatom_index = torch.repeat_interleave(torch.arange(len(batch.num_superedged), device=device), batch.num_superedged).unsqueeze(0).repeat(2,1)

        # Compute SuperNode embeddings
        x_super = self.embedding_feat(batch.x)  # shape: [N, d_feat]
        batch.x_super = self.attention(x_super, batch.update_superatom_index, batch.batch).squeeze(1)
        
        atom_indices = torch.arange(natoms, device=device)
        # Each atom’s corresponding supernode index is given by:
        supernode_indices_per_atom = natoms + batch.batch  # shape: [N]
        # Build edges from each atom to its supernode (and vice versa) without a loop.
        edge_index = torch.cat([
            torch.stack([atom_indices, supernode_indices_per_atom], dim=0),
            torch.stack([supernode_indices_per_atom, atom_indices], dim=0)
        ], dim=1)
        batch.fuse_index = edge_index
        


        x = self.embedding(batch.x) + self.bias
        batch.x = self.encoder_atom(x)

        if cfg.invariant:
            batch.edge_attr = self.encoder_edge(self.rbf(batch.cart_dist))
        else:
            batch.edge_attr = self.encoder_edge(torch.cat([self.rbf(batch.cart_dist), batch.cart_dir], dim=-1))
            batch.edge_attr_super = self.encoder_selfloops_super(torch.cat([self.rbf_cell(batch.offset_cell_dist.squeeze(-1)), batch.offset_cell_dir], dim=-1))

        return batch

class CartNet_layer(pyg_nn.conv.MessagePassing):
    def __init__(self, 
        dim_in: int, 
        use_envelope: bool = True,
        edge = True,
        radius = 5.0,
    ):
        super().__init__()
        self.dim_in = dim_in
        self.activation = nn.SiLU(inplace=True) 
        self.edge = edge
        if edge:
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

            
        else:
            self.MLP_aggr = nn.Sequential(
                pyg_nn.Linear(dim_in*2, dim_in, bias=True),
                self.activation,
                pyg_nn.Linear(dim_in, dim_in, bias=True),
            )
            self.MLP_gate = nn.Sequential(
                pyg_nn.Linear(dim_in*2, dim_in, bias=True),
                self.activation,
                pyg_nn.Linear(dim_in, dim_in, bias=True),
            )
        
        self.norm = nn.BatchNorm1d(dim_in)
        self.norm2 = nn.BatchNorm1d(dim_in)
        self.use_envelope = use_envelope
        self.envelope = CosineCutoff(0, radius)
        

    def forward(self, x, e, edge_index, dist):

        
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
 
        x = self.activation(x) + x_in
        if self.edge:
            edge_attr = e + e_in
            return x, edge_attr
        else:
            return x


    def message(self, Xx_i, Ee, Xx_j, He):
        """
        x_i           : [n_edges, dim_in]
        x_j           : [n_edges, dim_in]
        e             : [n_edges, dim_in]
        """
        if self.edge:
            e_ij = self.MLP_gate(torch.cat([Xx_i, Xx_j, Ee], dim=-1))
        else:
            e_ij = self.MLP_gate(torch.cat([Xx_i, Xx_j], dim=-1))
        e_ij = F.sigmoid(self.norm(e_ij))
        
        if self.use_envelope:
            sigma_ij = self.envelope(He).unsqueeze(-1)*e_ij
        else:
            sigma_ij = e_ij
        
        self.e = e_ij
        return sigma_ij

    def aggregate(self, sigma_ij, index, Xx_i, Xx_j, Ee, Xx):
        """
        sigma_ij        : [n_edges, dim_in]  ; is the output from message() function
        index           : [n_edges]
        x_j           : [n_edges, dim_in]
        """
        dim_size = Xx.shape[0]  

        if self.edge:
            sender = self.MLP_aggr(torch.cat([Xx_i, Xx_j, Ee], dim=-1))
        else:
            sender = self.MLP_aggr(torch.cat([Xx_i, Xx_j], dim=-1))
        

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
        if cfg.dropout > 0:
            self.dropout = nn.Dropout(cfg.dropout)
        else:
            self.dropout = None
        self.MLP = nn.Sequential(pyg_nn.Linear(dim_in, dim_in//2), 
                                nn.SiLU(inplace=True), 
                                pyg_nn.Linear(dim_in//2, 1))


    def forward(self, batch):
        dim_size = int(batch.batch.max().item() + 1)
        if self.dropout is not None:
            batch.x = self.dropout(batch.x)
        batch.x = self.MLP(batch.x)
        batch.x = scatter(batch.x, batch.batch, dim=0, reduce="mean", dim_size=dim_size).squeeze(-1)
        return batch.x, batch.y

