import csv
import json
import math
import os
import random
import re
import warnings
from collections import OrderedDict
from itertools import product
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class GaussianDistance:
    def __init__(self, dmin: float, dmax: float, step: float, var=None):
        if dmin >= dmax or dmax - dmin <= step:
            raise ValueError("invalid Gaussian distance range")
        self.filter = np.arange(dmin, dmax + step, step)
        self.var = var or step

    def expand(self, distances):
        distances = np.asarray(distances)
        return np.exp(-((distances[..., np.newaxis] - self.filter) ** 2) / self.var**2)


class AtomCustomJSONInitializer:
    def __init__(self, atom_init_file):
        with open(atom_init_file, "r", encoding="utf-8") as handle:
            raw = json.load(handle)
        self._embedding = {
            int(key): np.asarray(value, dtype=np.float32)
            for key, value in raw.items()
        }
        if not self._embedding:
            raise ValueError("atom_init.json is empty")
        dimensions = {value.shape for value in self._embedding.values()}
        if len(dimensions) != 1:
            raise ValueError("all atom embeddings must have the same shape")

    def get_atom_fea(self, atomic_number):
        try:
            return self._embedding[int(atomic_number)]
        except KeyError as error:
            raise KeyError(
                f"atomic number {atomic_number} is missing from atom_init.json"
            ) from error

    @property
    def feature_length(self):
        return int(next(iter(self._embedding.values())).shape[0])


class CIFData(Dataset):
    """CGCNN CIF dataset with positions and atomic numbers required by LGC.

    The root directory must contain ``id_prop.csv``, ``atom_init.json`` and
    one ``<id>.cif`` per row. ``id_prop.csv`` accepts either two columns
    without a header or a header followed by ``id,target`` rows.
    """

    def __init__(
        self,
        root_dir,
        max_num_nbr: int = 12,
        radius: float = 8.0,
        dmin: float = 0.0,
        step: float = 0.2,
        cache_size: int = 4096,
    ):
        self.root_dir = Path(root_dir).resolve()
        if not self.root_dir.is_dir():
            raise FileNotFoundError(f"dataset directory not found: {self.root_dir}")
        id_prop = self.root_dir / "id_prop.csv"
        atom_init = self.root_dir / "atom_init.json"
        if not id_prop.is_file() or not atom_init.is_file():
            raise FileNotFoundError(
                "dataset requires id_prop.csv and atom_init.json"
            )
        self.id_prop_data = self._read_id_prop(id_prop)
        self.ari = AtomCustomJSONInitializer(atom_init)
        self.max_num_nbr = int(max_num_nbr)
        self.radius = float(radius)
        self.gdf = GaussianDistance(dmin=dmin, dmax=radius, step=step)
        self.cache_size = int(cache_size)
        self._cache = OrderedDict()
        self._warned_small_neighborhood = False
        try:
            from pymatgen.core import Structure
        except ImportError as error:
            raise ImportError(
                "pymatgen is required to read CIF files; install requirements.txt"
            ) from error
        self._structure_class = Structure

    @staticmethod
    def _read_id_prop(path):
        rows = []
        with open(path, "r", encoding="utf-8-sig", newline="") as handle:
            for row_number, row in enumerate(csv.reader(handle), start=1):
                if not row or all(not value.strip() for value in row):
                    continue
                if len(row) < 2:
                    raise ValueError(f"{path}:{row_number} needs id and target")
                try:
                    target = float(row[1])
                except ValueError:
                    if not rows and row_number == 1:
                        continue
                    raise ValueError(
                        f"{path}:{row_number} target is not numeric: {row[1]}"
                    )
                rows.append((row[0].strip(), target))
        if not rows:
            raise ValueError(f"no samples found in {path}")
        return rows

    def __len__(self):
        return len(self.id_prop_data)

    @property
    def atom_feature_length(self):
        return self.ari.feature_length

    @property
    def neighbor_feature_length(self):
        return len(self.gdf.filter)

    @property
    def targets(self):
        return [target for _, target in self.id_prop_data]

    @property
    def ids(self):
        return [sample_id for sample_id, _ in self.id_prop_data]

    @staticmethod
    def _neighbor_index_and_distance(neighbor):
        index = getattr(neighbor, "index", None)
        distance = getattr(neighbor, "nn_distance", None)
        if index is None:
            index = neighbor[2]
        if distance is None:
            distance = neighbor[1]
        return int(index), float(distance)

    def __getitem__(self, index):
        if index in self._cache:
            value = self._cache.pop(index)
            self._cache[index] = value
            return value

        sample_id, target = self.id_prop_data[index]
        cif_path = self.root_dir / f"{sample_id}.cif"
        if not cif_path.is_file():
            raise FileNotFoundError(cif_path)
        crystal = self._structure_class.from_file(str(cif_path))
        atom_features = np.vstack(
            [self.ari.get_atom_fea(site.specie.number) for site in crystal]
        )
        atomic_numbers = np.asarray(
            [site.specie.number for site in crystal], dtype=np.int64
        )
        positions = np.asarray(crystal.cart_coords, dtype=np.float32)

        all_neighbors = crystal.get_all_neighbors(
            self.radius, include_index=True
        )
        neighbor_indices = []
        neighbor_distances = []
        for atom_index, neighbors in enumerate(all_neighbors):
            parsed = sorted(
                (self._neighbor_index_and_distance(nbr) for nbr in neighbors),
                key=lambda value: value[1],
            )
            if len(parsed) < self.max_num_nbr:
                if not self._warned_small_neighborhood:
                    warnings.warn(
                        "some atoms have fewer neighbors than max_num_nbr; "
                        "padding with self indices and radius+1 distances",
                        RuntimeWarning,
                    )
                    self._warned_small_neighborhood = True
                parsed.extend(
                    [(atom_index, self.radius + 1.0)]
                    * (self.max_num_nbr - len(parsed))
                )
            parsed = parsed[: self.max_num_nbr]
            neighbor_indices.append([value[0] for value in parsed])
            neighbor_distances.append([value[1] for value in parsed])

        neighbor_indices = np.asarray(neighbor_indices, dtype=np.int64)
        neighbor_features = self.gdf.expand(
            np.asarray(neighbor_distances, dtype=np.float32)
        ).astype(np.float32)
        value = (
            (
                torch.tensor(atom_features, dtype=torch.float32),
                torch.tensor(neighbor_features, dtype=torch.float32),
                torch.tensor(neighbor_indices, dtype=torch.long),
                torch.tensor(positions, dtype=torch.float32),
                torch.tensor(atomic_numbers, dtype=torch.long),
            ),
            torch.tensor([target], dtype=torch.float32),
            sample_id,
        )
        if self.cache_size > 0:
            self._cache[index] = value
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return value


def _is_finite_scalar(value):
    if value is None:
        return False
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _periodic_neighbor_data(
    lattice,
    coordinates,
    cartesian,
    radius,
    max_num_neighbors,
):
    """Return fixed-width PBC neighbor indices and distances.

    Lattice vectors are rows and Cartesian coordinates satisfy ``r = f @ A``.
    Image bounds are derived from reciprocal plane spacings, so skewed cells
    are covered without relying on a fixed replication count.
    """
    lattice = np.asarray(lattice, dtype=np.float64)
    coordinates = np.asarray(coordinates, dtype=np.float64)
    if lattice.shape != (3, 3) or coordinates.ndim != 2 or coordinates.shape[1] != 3:
        raise ValueError("invalid JARVIS lattice/coordinate shape")
    a, b, c = lattice[0]
    d, e, f = lattice[1]
    g, h, i = lattice[2]
    determinant = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    if abs(determinant) < 1.0e-12:
        raise ValueError("singular lattice matrix")
    inverse_lattice = np.asarray(
        [
            [e * i - f * h, c * h - b * i, b * f - c * e],
            [f * g - d * i, a * i - c * g, c * d - a * f],
            [d * h - e * g, b * g - a * h, a * e - b * d],
        ],
        dtype=np.float64,
    ) / determinant

    def transform(rows, matrix):
        output = np.empty_like(rows, dtype=np.float64)
        output[:, 0] = (
            rows[:, 0] * matrix[0, 0]
            + rows[:, 1] * matrix[1, 0]
            + rows[:, 2] * matrix[2, 0]
        )
        output[:, 1] = (
            rows[:, 0] * matrix[0, 1]
            + rows[:, 1] * matrix[1, 1]
            + rows[:, 2] * matrix[2, 1]
        )
        output[:, 2] = (
            rows[:, 0] * matrix[0, 2]
            + rows[:, 1] * matrix[1, 2]
            + rows[:, 2] * matrix[2, 2]
        )
        return output

    fractional = transform(coordinates, inverse_lattice) if cartesian else coordinates.copy()
    fractional = fractional - np.floor(fractional)
    positions = transform(fractional, lattice).astype(np.float32)
    reciprocal_column_norms = np.sqrt((inverse_lattice * inverse_lattice).sum(axis=0))
    repeat_limits = np.ceil(radius * reciprocal_column_norms).astype(int) + 1
    shifts = np.asarray(
        list(
            product(
                range(-repeat_limits[0], repeat_limits[0] + 1),
                range(-repeat_limits[1], repeat_limits[1] + 1),
                range(-repeat_limits[2], repeat_limits[2] + 1),
            )
        ),
        dtype=np.float64,
    )
    atom_ids = np.tile(np.arange(len(fractional), dtype=np.int64), len(shifts))
    neighbor_indices = []
    neighbor_distances = []
    for center_index in range(len(fractional)):
        differences = (
            fractional[None, :, :] + shifts[:, None, :] - fractional[center_index]
        ).reshape(-1, 3)
        cartesian_differences = transform(differences, lattice)
        distances = np.sqrt(
            (cartesian_differences * cartesian_differences).sum(axis=1)
        )
        valid = (distances > 1.0e-8) & (distances <= radius)
        valid_indices = atom_ids[valid]
        valid_distances = distances[valid]
        order = np.argsort(valid_distances, kind="stable")[:max_num_neighbors]
        selected_indices = valid_indices[order].tolist()
        selected_distances = valid_distances[order].tolist()
        if len(selected_indices) < max_num_neighbors:
            missing = max_num_neighbors - len(selected_indices)
            selected_indices.extend([center_index] * missing)
            selected_distances.extend([radius + 1.0] * missing)
        neighbor_indices.append(selected_indices)
        neighbor_distances.append(selected_distances)
    return (
        positions,
        np.asarray(neighbor_indices, dtype=np.int64),
        np.asarray(neighbor_distances, dtype=np.float32),
    )


class JarvisJSONData(Dataset):
    """JARVIS JSON dataset with a property-independent graph disk cache."""

    def __init__(
        self,
        json_path,
        target,
        max_num_nbr: int = 25,
        radius: float = 5.0,
        dmin: float = 0.0,
        step: float = 5.0 / 63.0,
        cache_dir=None,
        memory_cache_size: int = 128,
    ):
        self.json_path = Path(json_path).resolve()
        if not self.json_path.is_file():
            raise FileNotFoundError(self.json_path)
        with open(self.json_path, "r", encoding="utf-8") as handle:
            raw_entries = json.load(handle)
        filtered_entries = [
            (raw_index, entry)
            for raw_index, entry in enumerate(raw_entries)
            if target in entry
            and _is_finite_scalar(entry[target])
            and isinstance(entry.get("atoms"), dict)
        ]
        self._raw_indices = [raw_index for raw_index, _ in filtered_entries]
        self.entries = [entry for _, entry in filtered_entries]
        if not self.entries:
            raise ValueError(f"no valid JARVIS rows for target {target!r}")
        self.target = target
        self.max_num_nbr = int(max_num_nbr)
        self.radius = float(radius)
        self.gdf = GaussianDistance(dmin=dmin, dmax=radius, step=step)
        self.memory_cache_size = max(0, int(memory_cache_size))
        self._memory_cache = OrderedDict()
        signature = (
            f"v2compact_r{radius:.8g}_n{max_num_nbr}_d{dmin:.8g}_s{step:.12g}"
        ).replace(".", "p")
        base_cache = (
            Path(cache_dir).resolve()
            if cache_dir
            else self.json_path.parent / ".cgcnn_lgc_cache"
        )
        self.graph_cache_dir = base_cache / signature
        self.graph_cache_dir.mkdir(parents=True, exist_ok=True)
        base_ids = [
            str(entry.get("jid") or entry.get("id") or f"row-{index}")
            for index, entry in enumerate(self.entries)
        ]
        id_counts = {}
        for sample_id in base_ids:
            id_counts[sample_id] = id_counts.get(sample_id, 0) + 1
        self._ids = [
            (
                f"{sample_id}__row{raw_index}"
                if id_counts[sample_id] > 1
                else sample_id
            )
            for sample_id, raw_index in zip(base_ids, self._raw_indices)
        ]

    def __len__(self):
        return len(self.entries)

    @property
    def atom_feature_length(self):
        return 92

    @property
    def neighbor_feature_length(self):
        return len(self.gdf.filter)

    @property
    def targets(self):
        return [float(entry[self.target]) for entry in self.entries]

    @property
    def ids(self):
        return self._ids

    def group_key(self, index, strategy):
        elements = self.entries[index]["atoms"]["elements"]
        counts = {}
        for symbol in elements:
            counts[symbol] = counts.get(symbol, 0) + 1
        if strategy == "reduced_formula_group":
            divisor = math.gcd(*counts.values())
            return tuple(
                sorted((symbol, count // divisor) for symbol, count in counts.items())
            )
        if strategy == "chemical_system":
            return tuple(sorted(counts))
        raise ValueError(f"unsupported group strategy: {strategy}")

    def _cache_path(self, index):
        safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", self._ids[index])
        return self.graph_cache_dir / f"{safe_id}.pt"

    def _load_or_build_graph(self, index):
        if index in self._memory_cache:
            value = self._memory_cache.pop(index)
            self._memory_cache[index] = value
            return value
        cache_path = self._cache_path(index)
        if cache_path.is_file():
            value = torch.load(cache_path, map_location="cpu", weights_only=True)
        else:
            value = self._build_graph(self.entries[index])
            temporary = cache_path.with_suffix(
                f".tmp-{os.getpid()}-{random.randrange(1 << 30)}"
            )
            torch.save(value, temporary)
            os.replace(temporary, cache_path)
        if self.memory_cache_size:
            self._memory_cache[index] = value
            while len(self._memory_cache) > self.memory_cache_size:
                self._memory_cache.popitem(last=False)
        return value

    def _build_graph(self, entry):
        try:
            from jarvis.core.specie import get_node_attributes
        except ImportError as error:
            raise ImportError(
                "jarvis-tools is required for JARVIS CGCNN atom features"
            ) from error
        atoms = entry["atoms"]
        elements = atoms["elements"]
        atomic_numbers = []
        atom_features = []
        for symbol in elements:
            atomic_number = get_node_attributes(
                symbol, atom_features="atomic_number"
            )
            if isinstance(atomic_number, (list, tuple, np.ndarray)):
                atomic_number = atomic_number[0]
            atomic_numbers.append(int(atomic_number))
            atom_features.append(
                get_node_attributes(symbol, atom_features="cgcnn")
            )
        positions, neighbor_indices, neighbor_distances = _periodic_neighbor_data(
            atoms["lattice_mat"],
            atoms["coords"],
            bool(atoms.get("cartesian", True)),
            self.radius,
            self.max_num_nbr,
        )
        atom_features = np.asarray(atom_features, dtype=np.float32)
        if atom_features.shape[1] != self.atom_feature_length:
            raise ValueError(
                f"expected 92 CGCNN atom features, got {atom_features.shape[1]}"
            )
        return (
            torch.tensor(atom_features, dtype=torch.float32),
            # Store scalar distances rather than 64 expanded Gaussian values.
            # Expansion is vectorized on the GPU in CrystalGraphConvNet.
            torch.tensor(neighbor_distances, dtype=torch.float32),
            torch.tensor(neighbor_indices, dtype=torch.long),
            torch.tensor(positions, dtype=torch.float32),
            torch.tensor(atomic_numbers, dtype=torch.long),
        )

    def __getitem__(self, index):
        graph = self._load_or_build_graph(index)
        target = torch.tensor(
            [float(self.entries[index][self.target])], dtype=torch.float32
        )
        return graph, target, self._ids[index]


def _formula_tokens_cpu(atomic_numbers, max_tokens=100, reduce_formula=False):
    numbers = sorted(int(number) for number in atomic_numbers.tolist())
    if reduce_formula and numbers:
        counts = {}
        for number in numbers:
            counts[number] = counts.get(number, 0) + 1
        divisor = math.gcd(*counts.values())
        reduced_counts = [counts[number] // divisor for number in sorted(counts)]
        elements = sorted(counts)
        if sum(reduced_counts) > max_tokens:
            if len(elements) >= max_tokens:
                elements = elements[:max_tokens]
                reduced_counts = [1] * len(elements)
            else:
                remaining = max_tokens - len(elements)
                total = float(sum(reduced_counts))
                exact = [count * remaining / total for count in reduced_counts]
                allocated = [1 + int(value) for value in exact]
                leftover = max_tokens - sum(allocated)
                order = sorted(
                    range(len(exact)),
                    key=lambda index: exact[index] - int(exact[index]),
                    reverse=True,
                )
                for index in order[:leftover]:
                    allocated[index] += 1
                reduced_counts = allocated
        numbers = [
            number
            for number, count in zip(elements, reduced_counts)
            for _ in range(count)
        ]
    numbers = numbers[:max_tokens]
    token_ids = torch.zeros(max_tokens + 1, dtype=torch.long)
    padding_mask = torch.ones(max_tokens + 1, dtype=torch.bool)
    token_ids[0] = 119
    padding_mask[0] = False
    if numbers:
        token_ids[1 : len(numbers) + 1] = torch.tensor(numbers)
        padding_mask[1 : len(numbers) + 1] = False
    return token_ids, padding_mask


def collate_pool(dataset_list):
    batch_atom_fea = []
    batch_nbr_fea = []
    batch_nbr_fea_idx = []
    batch_atom_pos = []
    batch_atomic_numbers = []
    crystal_atom_idx = []
    batch_targets = []
    batch_ids = []
    full_token_ids = []
    full_padding_masks = []
    reduced_token_ids = []
    reduced_padding_masks = []
    base_idx = 0
    for graph, target, sample_id in dataset_list:
        atom_fea, nbr_fea, nbr_fea_idx, atom_pos, atomic_numbers = graph
        num_atoms = atom_fea.shape[0]
        batch_atom_fea.append(atom_fea)
        batch_nbr_fea.append(nbr_fea)
        batch_nbr_fea_idx.append(nbr_fea_idx + base_idx)
        batch_atom_pos.append(atom_pos)
        batch_atomic_numbers.append(atomic_numbers)
        full_ids, full_mask = _formula_tokens_cpu(
            atomic_numbers, reduce_formula=False
        )
        reduced_ids, reduced_mask = _formula_tokens_cpu(
            atomic_numbers, reduce_formula=True
        )
        full_token_ids.append(full_ids)
        full_padding_masks.append(full_mask)
        reduced_token_ids.append(reduced_ids)
        reduced_padding_masks.append(reduced_mask)
        crystal_atom_idx.append(torch.arange(num_atoms, dtype=torch.long) + base_idx)
        batch_targets.append(target)
        batch_ids.append(sample_id)
        base_idx += num_atoms
    return (
        torch.cat(batch_atom_fea),
        torch.cat(batch_nbr_fea),
        torch.cat(batch_nbr_fea_idx),
        crystal_atom_idx,
        torch.cat(batch_atom_pos),
        torch.cat(batch_atomic_numbers),
        torch.stack(full_token_ids),
        torch.stack(full_padding_masks),
        torch.stack(reduced_token_ids),
        torch.stack(reduced_padding_masks),
    ), torch.cat(batch_targets), batch_ids
