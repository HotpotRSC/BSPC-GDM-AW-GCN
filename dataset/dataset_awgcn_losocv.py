import hashlib
import json
import os
from itertools import product
import numpy as np
import torch
from torch_geometric.data import Data
from dataset.utils import natural_sort_key


class AGPatientDataset:
    def __init__(self, args, patient_idx):
        self.database_name = args.database_name
        self.database_path = args.database_path

        self.connectivity_type = args.connectivity_type
        self.window_length = args.window_length
        self.window_stride = args.window_stride
        self.augment = args.augment
        self.augment_path = getattr(args, 'augment_path', None) or args.database_path
        self.interictal_blocks = {}

        self.patient_idx = patient_idx
        self.patient_path = os.path.join(self.database_path, self.patient_idx)

        self.patient_seizures = self.load_patient_seizures_list()
        self.patient_dataset = self.build_dataset()

    def load_patient_seizures_list(self):
        patient_seizures_list = []
        for seizure_idx in os.listdir(str(self.patient_path)):
            if seizure_idx.startswith('seizure') and os.path.exists(os.path.join(str(self.patient_path), seizure_idx, 'preictal')):
                patient_seizures_list.append(seizure_idx)
        patient_seizures_list = sorted(patient_seizures_list, key=natural_sort_key)
        return patient_seizures_list

    def build_dataset(self):
        patient_data = {}
        patient_conn = {}

        for seizure_idx in self.patient_seizures:
            patient_data[seizure_idx] = []
            patient_conn[seizure_idx] = []

            seizure_path = os.path.join(str(self.patient_path), seizure_idx)

            preictal_data_path = os.path.join(seizure_path, 'preictal', f'preictal_chunks_{self.window_length}s_{self.window_stride[1]}s.npy')
            interictal_data_path = os.path.join(seizure_path, 'interictal', f'interictal_chunks_{self.window_length}s_{self.window_stride[0]}s.npy')

            preictal_conn_path = preictal_data_path.replace('.npy', f'_{self.connectivity_type}_connectivity.npy')
            interictal_conn_path = interictal_data_path.replace('.npy', f'_{self.connectivity_type}_connectivity.npy')

            patient_data[seizure_idx].append(interictal_data_path)
            patient_data[seizure_idx].append(preictal_data_path)

            patient_conn[seizure_idx].append(interictal_conn_path)
            patient_conn[seizure_idx].append(preictal_conn_path)

        return patient_data, patient_conn

    def get_interictal_blocks(self, seizure_idx):
        # Interictal windows were shuffled before splitting. Match shared 30 s blocks across folds.
        if seizure_idx not in self.interictal_blocks:
            path = self.patient_dataset[0][seizure_idx][0]
            data = np.load(path, mmap_mode='r')
            blocks = []
            for chunk in data:
                first, second = np.hsplit(chunk, 2)
                blocks.append((hashlib.sha256(first.tobytes()).digest(), hashlib.sha256(second.tobytes()).digest()))
            self.interictal_blocks[seizure_idx] = blocks
        return self.interictal_blocks[seizure_idx]


class AGSeizureDataset:
    def __init__(self, patient_dataset, seizures_list, load_augment=False, held_out=None):
        self.patient_data, self.patient_conn = patient_dataset.patient_dataset
        self.seizures_list = seizures_list
        self.dataset_path = []
        self.dataset_nums = []
        self.indices = []
        self.files = {}
        self.excluded = 0

        excluded_blocks = set()
        if held_out is not None:
            train_seizures = patient_dataset.patient_seizures.copy()
            train_seizures.remove(held_out)
            if train_seizures != seizures_list:
                raise ValueError(f'Invalid training seizures for held-out {held_out}.')
            if patient_dataset.window_length == 2 * patient_dataset.window_stride[0]:
                excluded_blocks = {block for pair in patient_dataset.get_interictal_blocks(held_out) for block in pair}

        for seizure_idx in seizures_list:
            for idx, (data_path, conn_path) in enumerate(zip(self.patient_data[seizure_idx], self.patient_conn[seizure_idx])):
                indices = None
                if idx == 0 and excluded_blocks:
                    blocks = patient_dataset.get_interictal_blocks(seizure_idx)
                    indices = [i for i, pair in enumerate(blocks) if excluded_blocks.isdisjoint(pair)]
                    self.excluded += len(blocks) - len(indices)
                self.add_file(data_path, conn_path, indices)

        if load_augment and patient_dataset.augment is not None:
            if held_out is None:
                raise ValueError('Specify the held-out seizure to load fold-specific augmentation.')
            path = os.path.join(patient_dataset.augment_path, patient_dataset.patient_idx, 'losocv', held_out,
                                'preictal', f'preictal_chunks_{patient_dataset.augment}')
            with open(path + '.json', encoding='utf-8') as f:
                metadata = json.load(f)
            if (metadata['patient'] != patient_dataset.patient_idx or metadata['held_out'] != held_out
                    or metadata['train_seizures'] != seizures_list):
                raise ValueError(f'Augmented data do not match {held_out}.')
            self.add_file(path + '.npy', path + f'_{patient_dataset.connectivity_type}_connectivity.npy')

    def add_file(self, data_path, conn_path, indices=None):
        data = np.load(data_path, mmap_mode='r')
        conn = np.load(conn_path, mmap_mode='r')
        if data.ndim != 3 or conn.shape != (len(data), data.shape[1] ** 2):
            raise ValueError(f'Incompatible EEG and graph shapes: {data.shape}, {conn.shape} in {data_path}')
        self.dataset_path.append((data_path, conn_path))
        self.dataset_nums.append(len(data) if indices is None else len(indices))
        self.indices.append(indices)

    def compute_index(self, index):
        for file_index, count in enumerate(self.dataset_nums):
            if index < count:
                indices = self.indices[file_index]
                return file_index, index if indices is None else indices[index]
            index -= count
        raise IndexError(index)

    def __len__(self):
        return sum(self.dataset_nums)

    def __getitem__(self, index):
        file_index, data_index = self.compute_index(index)
        data_path, conn_path = self.dataset_path[file_index]

        if file_index not in self.files:
            self.files[file_index] = (np.load(data_path, mmap_mode='r'), np.load(conn_path, mmap_mode='r'))
        data, conn = self.files[file_index]
        graph_nodes = data[data_index]
        graph_edges = conn[data_index]
        edges_index = [[a, b] for a, b in product(range(graph_nodes.shape[0]), range(graph_nodes.shape[0]))]
        graph_label = 1 if os.path.basename(os.path.dirname(data_path)) == 'preictal' else 0

        graph_nodes = torch.tensor(graph_nodes, dtype=torch.float32)
        graph_edges = torch.tensor(graph_edges, dtype=torch.float32)
        edges_index = torch.tensor(edges_index, dtype=torch.int64).t().contiguous()
        graph_label = torch.tensor(graph_label, dtype=torch.int64)

        graph_data = Data(x=graph_nodes, y=graph_label, edge_index=edges_index, edge_attr=graph_edges)
        return graph_data, graph_label