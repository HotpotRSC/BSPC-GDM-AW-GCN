import os
import numpy as np
import torch
from dataset.utils import natural_sort_key


def list_seizures(database, patient):
    patient_path = os.path.join(database, patient)
    seizures = [name for name in os.listdir(patient_path) if name.startswith('seizure-')
                and os.path.isdir(os.path.join(patient_path, name, 'preictal'))]
    if len(seizures) < 2:
        raise ValueError(f'LOSO requires at least two seizures for {patient}.')
    return sorted(seizures, key=natural_sort_key)


class GDMDataset:
    def __init__(self, database, patient, seizure_idx, sfreq=256, n_chs=18, n_times=60, stride=10):
        self.sfreq = sfreq
        self.n_chs = n_chs
        self.n_times = n_times
        self.patient = patient
        self.seizure_idx = seizure_idx
        self.train_seizures = list_seizures(database, patient)
        self.train_seizures.remove(seizure_idx)

        self.data_paths = []
        self.data_nums = []
        self.data = {}
        for seizure in self.train_seizures:
            path = os.path.join(database, patient, seizure, 'preictal', f'preictal_chunks_{n_times}s_{stride}s.npy')
            data = np.load(path, mmap_mode='r')
            if data.shape[1:] != (n_chs, n_times * sfreq) or not len(data):
                raise ValueError(f'Unexpected EEG shape {data.shape} in {path}')
            self.data_paths.append(path)
            self.data_nums.append(len(data))

    def __len__(self):
        return sum(self.data_nums)

    def __getitem__(self, idx):
        for path, count in zip(self.data_paths, self.data_nums):
            if idx < count:
                if path not in self.data:
                    self.data[path] = np.load(path, mmap_mode='r')
                data = self.data[path][idx].reshape(self.n_chs, self.n_times, self.sfreq)
                return torch.tensor(data, dtype=torch.float32)
            idx -= count
        raise IndexError(idx)
