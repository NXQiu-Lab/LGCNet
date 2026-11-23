from torch_geometric.data import InMemoryDataset
from tqdm.auto import tqdm
from jarvis.core.specie import get_node_attributes
from jarvis.core.atoms import Atoms
from torch_geometric.data import Data, Batch
from dataset.utils import radius_graph_pbc, optmize_lattice
from pymatgen.analysis.graphs import StructureGraph
from pymatgen.core.structure import Structure
from pymatgen.core.lattice import Lattice
from pymatgen.analysis.local_env import CrystalNN, JmolNN
import networkx as nx
import torch
import roma




class Figshare_Dataset(InMemoryDataset):
    def __init__(self, root, data, targets, transform=None, pre_transform=None, name="jarvis", radius=5.0, max_neigh=-1, augment=False, n_hops=-1):
        
        self.data = data
        self.targets = targets
        self.name = name
        self.radius = radius
        self.max_neigh = max_neigh if max_neigh > 0 else None
        self.augment = augment
        self.n_hops = n_hops
        super(Figshare_Dataset, self).__init__(root, transform, pre_transform)
        self.data, self.slices = torch.load(self.processed_paths[0])
        # torch.set_num_threads(1)

    @property
    def raw_file_names(self):
        return []

    @property
    def processed_file_names(self):
        return self.name + ".pt"

    def download(self):
        pass
    

    def get(self, idx):
        data = super().get(idx)
        data.inv_cell = torch.inverse(data.cell)
        
        if self.augment:
            data = self.augment_data(data)

        return data

    def augment_data(self, data):
        R = roma.utils.random_rotmat(size=1, device=data.x.device).squeeze(0)    
        data.cart_dir = data.cart_dir @ R
        data.offset_cell_dir = data.offset_cell_dir @ R
        data.cell = data.cell @ R
        data.pos = data.pos @ R

        return data

    def process(self):
        data_list = []
        for i, (ddat, target) in tqdm(enumerate(zip(self.data, self.targets)),total=len(self.data)):
            structure = Atoms.from_dict(ddat["atoms"])
            atomic_numbers = torch.tensor([get_node_attributes(s, atom_features="atomic_number") for s in structure.elements]).squeeze(-1)
            target = torch.tensor(target)
            data = Data(x=atomic_numbers, y=target)
            data.pos = torch.tensor(structure.cart_coords, dtype=torch.float32)
            data.cell = torch.tensor(structure.lattice.matrix, dtype=torch.float32)
            data.pbc = torch.tensor([[True, True, True]])
            data.natoms = torch.tensor([data.x.shape[0]])
            data.cell = data.cell.unsqueeze(0)

            #Compute PBC
            batch = Batch.from_data_list([data])
            edge_index, _, _, cart_vector = radius_graph_pbc(batch, self.radius, self.max_neigh)
            
            data.cart_dist = torch.norm(cart_vector, p=2, dim=-1)
            data.cart_dir = torch.nn.functional.normalize(cart_vector, p=2, dim=-1)
            

            data.edge_index = edge_index

            # Create fully connected graph where every atom is connected to every other atom
            n = data.num_nodes
            row = torch.arange(n).repeat_interleave(n)
            col = torch.arange(n).repeat(n)
            data.fuse_index = torch.stack([row, col])

            # Remove self-loops
            mask = row.flatten() != col.flatten()
            data.fuse_index = data.fuse_index[:, mask]
            
            n = data.num_nodes
            all_indices = torch.arange(n)
            row, col = torch.meshgrid(all_indices, all_indices)
            data.update_superatom_index = torch.stack([row.flatten(), col.flatten()])

            
            # Calculate middle point as mean of atomic positions
            super_data = Data(pos=torch.mean(data.pos, dim=0, keepdim=True))
            super_data.cell = data.cell
            super_data.natoms = torch.tensor([1])
            super_data.pbc = torch.tensor([[True, True, True]])
            super_data.x = torch.tensor([0])
            super_batch = Batch.from_data_list([super_data])
            _, _, _, cart_vector = radius_graph_pbc(super_batch, 15, None)


            data.offset_cell_dir = torch.nn.functional.normalize(cart_vector, dim=-1)
            data.offset_cell_dist = torch.norm(cart_vector, dim=-1)
            data.num_superedged = data.offset_cell_dir.shape[0]
            delattr(data, "pbc")
            data_list.append(data)

        data, slices = self.collate(data_list)
        torch.save((data, slices), self.processed_paths[0])