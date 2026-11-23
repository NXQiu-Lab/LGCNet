from torch_geometric.data import InMemoryDataset
from tqdm.auto import tqdm
from jarvis.core.specie import get_node_attributes
from jarvis.core.atoms import Atoms
from torch_geometric.data import Data, Batch
from dataset.utils import radius_graph_pbc, optmize_lattice
from types import SimpleNamespace
from functools import reduce
import torch
import roma
import math
import re
import shlex


def _parse_cif_float(value):
    value = str(value).strip().strip("'\"")
    if value in {".", "?"}:
        raise ValueError("Missing CIF numeric value")
    value = re.sub(r"\([^)]*\)$", "", value)
    return float(value)


def _element_symbol(value):
    match = re.match(r"([A-Z][a-z]?)", str(value).strip())
    if not match:
        raise ValueError(f"Cannot parse element symbol from CIF token: {value}")
    return match.group(1)


def _lattice_matrix(a, b, c, alpha, beta, gamma):
    alpha = math.radians(alpha)
    beta = math.radians(beta)
    gamma = math.radians(gamma)
    cos_alpha = math.cos(alpha)
    cos_beta = math.cos(beta)
    cos_gamma = math.cos(gamma)
    sin_gamma = math.sin(gamma)

    matrix = [
        [a, 0.0, 0.0],
        [b * cos_gamma, b * sin_gamma, 0.0],
    ]
    cx = c * cos_beta
    cy = c * (cos_alpha - cos_beta * cos_gamma) / sin_gamma
    cz = math.sqrt(max(c * c - cx * cx - cy * cy, 0.0))
    matrix.append([cx, cy, cz])
    return matrix


def _cart_coords(frac_coords, matrix):
    return [
        [
            fx * matrix[0][0] + fy * matrix[1][0] + fz * matrix[2][0],
            fx * matrix[0][1] + fy * matrix[1][1] + fz * matrix[2][1],
            fx * matrix[0][2] + fy * matrix[1][2] + fz * matrix[2][2],
        ]
        for fx, fy, fz in frac_coords
    ]


def _structure_from_cif_string(cif_string):
    lines = cif_string.splitlines()
    cell = {}
    cell_fields = {
        "_cell_length_a",
        "_cell_length_b",
        "_cell_length_c",
        "_cell_angle_alpha",
        "_cell_angle_beta",
        "_cell_angle_gamma",
    }
    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(maxsplit=1)
        if len(parts) == 2 and parts[0] in cell_fields:
            cell[parts[0]] = _parse_cif_float(parts[1])

    missing_cell = sorted(cell_fields.difference(cell))
    if missing_cell:
        raise ValueError(f"CIF string is missing cell fields: {missing_cell}")

    elements = []
    frac_coords = []
    i = 0
    while i < len(lines):
        if lines[i].strip().lower() != "loop_":
            i += 1
            continue

        headers = []
        j = i + 1
        while j < len(lines) and lines[j].strip().startswith("_"):
            headers.append(lines[j].strip().split()[0])
            j += 1

        coordinate_fields = {
            "_atom_site_fract_x",
            "_atom_site_fract_y",
            "_atom_site_fract_z",
        }
        symbol_field = (
            "_atom_site_type_symbol"
            if "_atom_site_type_symbol" in headers
            else "_atom_site_label"
        )
        if not coordinate_fields.issubset(headers) or symbol_field not in headers:
            i = j
            continue

        symbol_idx = headers.index(symbol_field)
        fx_idx = headers.index("_atom_site_fract_x")
        fy_idx = headers.index("_atom_site_fract_y")
        fz_idx = headers.index("_atom_site_fract_z")
        occ_idx = (
            headers.index("_atom_site_occupancy")
            if "_atom_site_occupancy" in headers
            else None
        )
        while j < len(lines):
            row = lines[j].strip()
            if (
                not row
                or row.lower() == "loop_"
                or row.startswith("_")
                or row.startswith("data_")
            ):
                break
            parts = shlex.split(row)
            if len(parts) >= len(headers):
                occupancy = 1.0
                if occ_idx is not None:
                    try:
                        occupancy = _parse_cif_float(parts[occ_idx])
                    except ValueError:
                        occupancy = 1.0
                if occupancy > 0:
                    elements.append(_element_symbol(parts[symbol_idx]))
                    frac_coords.append(
                        (
                            _parse_cif_float(parts[fx_idx]),
                            _parse_cif_float(parts[fy_idx]),
                            _parse_cif_float(parts[fz_idx]),
                        )
                    )
            j += 1
        break

    if not elements:
        raise ValueError("CIF string does not contain atom fractional coordinates")

    matrix = _lattice_matrix(
        cell["_cell_length_a"],
        cell["_cell_length_b"],
        cell["_cell_length_c"],
        cell["_cell_angle_alpha"],
        cell["_cell_angle_beta"],
        cell["_cell_angle_gamma"],
    )
    return SimpleNamespace(
        elements=elements,
        cart_coords=_cart_coords(frac_coords, matrix),
        lattice=SimpleNamespace(matrix=matrix),
    )


def _structure_from_entry(entry):
    if "atoms" in entry:
        return Atoms.from_dict(entry["atoms"])
    if "structure" in entry:
        return _structure_from_cif_string(entry["structure"])
    raise KeyError("Dataset entry must contain either 'atoms' or 'structure'")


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


def _formula_tokens_from_atomic_numbers(atomic_numbers, max_formula_tokens=100, reduce_formula=False):
    atomic_numbers = atomic_numbers.long().clamp(min=1, max=118)
    width = max_formula_tokens + 1
    token_ids = torch.zeros(width, dtype=torch.long)
    padding_mask = torch.ones(width, dtype=torch.bool)
    token_ids[0] = 119
    padding_mask[0] = False

    if atomic_numbers.numel() == 0:
        return token_ids, padding_mask

    if reduce_formula:
        elements, counts = torch.unique(
            atomic_numbers,
            sorted=True,
            return_counts=True,
        )
        count_list = [int(count) for count in counts.tolist()]
        divisor = reduce(math.gcd, count_list)
        reduced_counts = [count // divisor for count in count_list]
        if len(reduced_counts) > max_formula_tokens:
            elements = elements[:max_formula_tokens]
            reduced_counts = [1] * max_formula_tokens
        else:
            reduced_counts = _allocate_reduced_counts(
                reduced_counts,
                max_formula_tokens,
            )
        repeated = [
            elements[index].repeat(reduced_counts[index])
            for index in range(len(reduced_counts))
            if reduced_counts[index] > 0
        ]
        atoms = torch.cat(repeated, dim=0) if repeated else elements[:0]
    else:
        atoms = torch.sort(atomic_numbers).values[:max_formula_tokens]

    token_count = min(atoms.numel(), max_formula_tokens)
    if token_count > 0:
        token_ids[1 : token_count + 1] = atoms[:token_count]
        padding_mask[1 : token_count + 1] = False
    return token_ids, padding_mask


class Figshare_Dataset(InMemoryDataset):
    def __init__(
        self,
        root,
        data,
        targets,
        transform=None,
        pre_transform=None,
        name="jarvis",
        radius=5.0,
        max_neigh=-1,
        augment=False,
        temperature_key=None,
        temperature_mean=None,
        temperature_std=None,
        standardize_temperature=True,
    ):
        
        self.data = data
        self.targets = targets
        self.name = name
        self.radius = radius
        self.max_neigh = max_neigh if max_neigh > 0 else None
        self.augment = augment
        self.temperature_key = temperature_key
        self.temperature_mean = temperature_mean
        self.temperature_std = temperature_std
        self.standardize_temperature = standardize_temperature
        if self.temperature_key is not None and self.standardize_temperature:
            if self.temperature_mean is None or self.temperature_std is None:
                raise ValueError(
                    "Temperature mean/std are required when standardization is enabled"
                )
            if self.temperature_std <= 0:
                raise ValueError("Temperature std must be positive")
        super(Figshare_Dataset, self).__init__(root, transform, pre_transform)
        self.data, self.slices = torch.load(self.processed_paths[0])

    @property
    def raw_file_names(self):
        return []

    @property
    def processed_file_names(self):
        if self.temperature_key is not None:
            safe_key = re.sub(r"[^A-Za-z0-9_.-]+", "_", self.temperature_key)
            mode = "standardized" if self.standardize_temperature else "raw"
            return (
                self.name
                + "_formula_tokens_v2_temp_"
                + safe_key
                + "_"
                + mode
                + ".pt"
            )
        return self.name + "_formula_tokens_v1.pt"

    def download(self):
        pass
    

    def get(self, idx):
        data = super().get(idx)
        
        if self.augment:
            data = self.augment_data(data)
        
        return data

    def augment_data(self, data):
        R = roma.utils.random_rotmat(size=1, device=data.x.device).squeeze(0)    
        data.cart_dir = data.cart_dir @ R
        data.cell = data.cell @ R

        return data

    def process(self):
        data_list = []
        for i, (ddat, target) in tqdm(enumerate(zip(self.data, self.targets)),total=len(self.data)):
            structure = _structure_from_entry(ddat)
            atomic_numbers = torch.tensor([get_node_attributes(s, atom_features="atomic_number") for s in structure.elements]).squeeze(-1)
            target = torch.tensor(target)
            data = Data(x=atomic_numbers, y=target)
            if self.temperature_key is not None:
                temperature_og = float(ddat[self.temperature_key])
                temperature = temperature_og
                if self.standardize_temperature:
                    temperature = (
                        temperature_og - self.temperature_mean
                    ) / self.temperature_std
                # Match DatasetADP: one graph owns a length-one temperature
                # tensor, and retain the unscaled value for auditing.
                data.temperature_og = torch.tensor(
                    [temperature_og],
                    dtype=torch.float32,
                )
                data.temperature = torch.tensor(
                    [temperature],
                    dtype=torch.float32,
                )
            formula_token_ids, formula_padding_mask = _formula_tokens_from_atomic_numbers(
                atomic_numbers,
                reduce_formula=False,
            )
            reduced_token_ids, reduced_padding_mask = _formula_tokens_from_atomic_numbers(
                atomic_numbers,
                reduce_formula=True,
            )
            data.formula_token_ids = formula_token_ids.unsqueeze(0)
            data.formula_padding_mask = formula_padding_mask.unsqueeze(0)
            data.reduced_formula_token_ids = reduced_token_ids.unsqueeze(0)
            data.reduced_formula_padding_mask = reduced_padding_mask.unsqueeze(0)
            data.pos = torch.tensor(structure.cart_coords, dtype=torch.float32)
            data.cell = torch.tensor(structure.lattice.matrix, dtype=torch.float32)
            data.pbc = torch.tensor([[True, True, True]])
            data.natoms = torch.tensor([data.x.shape[0]])
            data.cell = data.cell.unsqueeze(0)

            #Compute PBC
            batch = Batch.from_data_list([data])
            edge_index, edge_shift, _, cart_vector = radius_graph_pbc(batch, self.radius, self.max_neigh)
            
            data.cart_dist = torch.norm(cart_vector, p=2, dim=-1)
            data.cart_dir = torch.nn.functional.normalize(cart_vector, p=2, dim=-1)
            

            data.edge_index = edge_index
            data.edge_shift = edge_shift
            delattr(data, "pbc")
            data_list.append(data)

        data, slices = self.collate(data_list)
        torch.save((data, slices), self.processed_paths[0])
