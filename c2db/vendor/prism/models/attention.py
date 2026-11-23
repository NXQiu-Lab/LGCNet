import math
import typing
from typing import Optional, Tuple, Union

import torch
import torch.nn.functional as F
from torch import Tensor

from torch_geometric.nn.conv import MessagePassing
from torch_geometric.nn.dense.linear import Linear
from torch_geometric.typing import (
    Adj,
    NoneType,
    OptTensor,
    PairTensor,
    SparseTensor,
)
from torch_geometric.utils import softmax

from torch_scatter import scatter



class Attention(MessagePassing):


    def __init__(
        self,
        in_channels: Union[int, Tuple[int, int]],
        out_channels: int,
        heads: int = 1,
    ):
        super().__init__(node_dim=0)

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.heads = heads

        self.lin_key = Linear(in_channels, heads * out_channels)
        self.lin_query = Linear(in_channels, heads * out_channels)
        self.lin_value = Linear(in_channels, heads * out_channels)
            

        self.reset_parameters()

    def reset_parameters(self):
        super().reset_parameters()
        self.lin_key.reset_parameters()
        self.lin_query.reset_parameters()
        self.lin_value.reset_parameters()



    def forward( 
        self,
        x: Union[Tensor, PairTensor],
        edge_index: Adj,
        batch: Tensor,
    ) -> Tensor:

        H, C = self.heads, self.out_channels

        query = self.lin_query(x).view(-1, H, C)
        key = self.lin_key(x).view(-1, H, C)
        value = self.lin_value(x).view(-1, H, C)

        self.batch = batch
        out = self.propagate(edge_index, query=query, key=key, value=value, edge_attr=None,)
        del self.batch
        

        return out

    def message(self, query_i: Tensor, key_j: Tensor, value_j: Tensor,
                 index: Tensor, ptr: OptTensor,
                size_i: Optional[int]) -> Tensor:


        alpha = (query_i * key_j).sum(dim=-1) / math.sqrt(self.out_channels)
        alpha = softmax(alpha, index, ptr, size_i)
        self._alpha = alpha
        out = value_j
        

        out = out * alpha.view(-1, self.heads, 1)
        return out
    
    def aggregate(self, out: Tensor, index: Tensor) -> Tensor:
        dim_size = self.batch.max().item() + 1
        out = scatter(out, self.batch[index], dim=0, dim_size=dim_size, reduce='add')
        return out

