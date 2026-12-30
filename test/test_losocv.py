import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from dataset.dataset_awgcn_losocv import AGPatientDataset, AGSeizureDataset
from dataset.dataset_gdm_losocv import GDMDataset
from model.model_awgcn import AttentionBlock, FocalLoss
from train.utils import compute_event_metrics


class TestLOSO(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.args = SimpleNamespace(database_path=tmp.name, database_name='chbmit', window_length=60,
                                    window_stride=[30, 10], connectivity_type='allwithnoise0.00', augment='gdm')
        self.seizures = ['seizure-1', 'seizure-2', 'seizure-3']
        for idx, seizure in enumerate(self.seizures):
            path = self.root / 'chb02' / seizure
            self.save_data(path / 'preictal', 'preictal_chunks_60s_10s', [[idx, idx]])
            self.save_data(path / 'interictal', 'interictal_chunks_60s_30s', [[idx, idx + 1], [10 + idx, 20 + idx]])

    def save_data(self, path, name, values):
        path.mkdir(parents=True, exist_ok=True)
        data = np.repeat(np.array(values, dtype=np.float32)[:, None, :], 30, axis=2)
        np.save(path / (name + '.npy'), data)
        np.save(path / (name + '_allwithnoise0.00_connectivity.npy'), np.ones((len(values), 1)))

    def test_fold_isolation(self):
        patient = AGPatientDataset(self.args, 'chb02')
        for held_out in self.seizures:
            train = [s for s in self.seizures if s != held_out]
            path = self.root / 'chb02' / 'losocv' / held_out / 'preictal'
            self.save_data(path, 'preictal_chunks_gdm', [[99, 99]])
            metadata = dict(patient='chb02', held_out=held_out, train_seizures=train)
            manifest = path / 'preictal_chunks_gdm.json'
            manifest.write_text(json.dumps(metadata))
            gdm = GDMDataset(self.root, 'chb02', held_out, sfreq=1, n_chs=1)
            self.assertEqual(gdm.train_seizures, train)
            self.assertEqual([int(x[0, 0, 0]) for x in gdm], [self.seizures.index(s) for s in train])

            dataset = AGSeizureDataset(patient, train, load_augment=True, held_out=held_out)
            self.assertEqual(dataset.excluded, 2 if held_out == 'seizure-2' else 1)
            self.assertEqual(len(dataset), 7 - dataset.excluded)
            graph, label = dataset[len(dataset) - 1]
            self.assertEqual(label.item(), 1)
            self.assertEqual(graph.x[0, 0].item(), 99)
            test = AGSeizureDataset(patient, [held_out])
            self.assertEqual(len(test), 3)
            self.assertEqual([label.item() for _, label in test], [0, 0, 1])
            metadata['train_seizures'] = self.seizures
            manifest.write_text(json.dumps(metadata))
            with self.assertRaises(ValueError):
                AGSeizureDataset(patient, train, load_augment=True, held_out=held_out)

    def test_attention(self):
        q, k, v = torch.randn(3, 2, 8, 4, 3)
        scores = torch.einsum('bchw,bcij->bhwij', q, k) / 8 ** 0.5
        weights = scores.flatten(3).softmax(-1).reshape_as(scores)
        reference = torch.einsum('bhwij,bcij->bchw', weights, v)
        torch.testing.assert_close(AttentionBlock.qkv(q, k, v), reference)

    def test_probabilities(self):
        logits = torch.tensor([[1000., -1000.], [0., 0.]])
        self.assertTrue(torch.isfinite(FocalLoss()(logits, torch.tensor([1, 0]))))
        args = SimpleNamespace(window_stride=[30, 10], window_length=60, smooth_size=1,
                               cooldown=0, persistence=30, threshold=0.6)
        metrics = compute_event_metrics(args, [0, 1, 1, 1], [[0.35, 0.65]] * 4)
        self.assertEqual((metrics['alarm_fp'], metrics['alarm_tp']), (1, 1))
