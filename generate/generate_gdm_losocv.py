import argparse
import json
import math
import os
import sys
from types import SimpleNamespace
import numpy as np
import torch
from mne_connectivity import spectral_connectivity_epochs
from sklearn.preprocessing import MinMaxScaler
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if not __package__:
    sys.path.insert(0, ROOT)

from dataset.dataset_gdm_losocv import list_seizures
from model.model_gdm import DiffusionModel, UNet
from train.utils import get_beta_schedule, set_all_seeds, ModelWrapper


def generate(args, patient_idx, seizure_idx):
    checkpoint_path = os.path.join(args.checkpoints_save_path, args.database_name, patient_idx, seizure_idx, 'gdm.pt')
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    train_seizures = list_seizures(args.database, patient_idx)
    train_seizures.remove(seizure_idx)
    if (checkpoint['patient'] != patient_idx or checkpoint['held_out'] != seizure_idx
            or checkpoint['train_seizures'] != train_seizures):
        raise ValueError(f'GDM checkpoint does not match {patient_idx}-{seizure_idx}.')

    config = SimpleNamespace(**checkpoint['args'])
    betas = get_beta_schedule(beta_schedule=config.beta_schedule, beta_start=config.beta_start,
                              beta_end=config.beta_end, timesteps=config.timesteps)
    diffusion_model = DiffusionModel(betas, model_var_type=config.var_type, distribution_p=checkpoint['distribution_p'])
    channels = config.in_channels * config.block_size ** 2
    unet_model = UNet(in_channels=channels, hid_channels=config.hid_channels, out_channels=channels,
                      ch_multipliers=config.ch_multipliers, num_res_blocks=config.num_res_blocks,
                      apply_attn=config.apply_attn, drop_rate=config.drop_rate)
    if config.block_size > 1:
        unet_model = ModelWrapper(unet_model, torch.nn.PixelUnshuffle(config.block_size),
                                 torch.nn.PixelShuffle(config.block_size))
    unet_model.load_state_dict(checkpoint['model'])
    if 'ema' in checkpoint:
        unet_model.load_state_dict(checkpoint['ema']['shadow'])
    unet_model = unet_model.to(args.device)
    unet_model.eval()
    print(f'Loaded {checkpoint_path}, trained on {train_seizures}, p={checkpoint["distribution_p"]}.')

    patient_generate_data = []
    scaler = MinMaxScaler(feature_range=(0, 1))
    batch_num = math.ceil(args.augment_num / args.batch_size)
    for batch in tqdm(range(batch_num), desc=f'Generate-{patient_idx}-{seizure_idx}', colour='green', file=sys.stdout):
        batch_size = min(args.batch_size, args.augment_num - batch * args.batch_size)
        data_shape = (batch_size, config.n_chs, config.window_length, config.sfreq)
        samples = diffusion_model.p_sample(unet_model, shape=data_shape, device=args.device).cpu().numpy()
        samples = samples.reshape(batch_size, config.n_chs, -1)
        patient_generate_data.extend(scaler.fit_transform(sample) for sample in samples)

    data = np.asarray(patient_generate_data, dtype=np.float32)
    if not config.connectivity_type.lower().startswith('allwithnoise'):
        raise ValueError(f'Unsupported connectivity type: {config.connectivity_type}')
    noise = float(config.connectivity_type[len('allwithnoise'):])
    # Build graph features for the new batch only.
    spectrum = spectral_connectivity_epochs(data, sfreq=config.sfreq, method='coh', fmin=1., fmax=40.,
                                            faverage=True, verbose=False)
    lower = np.tril(spectrum.get_data(output='dense')[:, :, 0], k=-1)
    conn = np.tile((lower + lower.T).reshape(1, -1), (len(data), 1))
    if noise:
        conn += noise * np.random.rand(*conn.shape)
    if not np.isfinite(data).all() or not np.isfinite(conn).all():
        raise ValueError('Generated EEG or connectivity contains non-finite values.')

    output_path = os.path.join(args.output_path, patient_idx, 'losocv', seizure_idx, 'preictal')
    os.makedirs(output_path, exist_ok=True)
    path = os.path.join(output_path, f'preictal_chunks_{args.augment}')
    np.save(path + '.npy', data)
    np.save(path + f'_{config.connectivity_type}_connectivity.npy', conn)
    with open(path + '.json', 'w', encoding='utf-8') as f:
        json.dump(dict(patient=patient_idx, held_out=seizure_idx, train_seizures=train_seizures,
                       epochs=checkpoint['epochs'], distribution_p=checkpoint['distribution_p'],
                       timesteps=config.timesteps, count=len(data)), f, indent=2)
    print(f'Saved {data.shape} EEG and {conn.shape} connectivity at {output_path}.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--database_name', type=str, default='chbmit')
    parser.add_argument('--database', type=str, default=os.path.join(ROOT, 'database/chb-mit-scale-eeg-database'))
    parser.add_argument('--checkpoints_save_path', type=str, default=os.path.join(ROOT, 'checkpoint_losocv/gdm'))
    parser.add_argument('--output_path', type=str, default=None)
    parser.add_argument('--random_seed', type=int, default=123456)
    parser.add_argument('--device', type=str, default='cuda:0' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--patient_idx', type=str, default='chb02')
    parser.add_argument('--seizure_idx', type=str, default=None)
    parser.add_argument('--augment', type=str, default='gdm')
    parser.add_argument('--augment_num', type=int, default=2)
    parser.add_argument('--batch_size', type=int, default=4)
    args = parser.parse_args()
    if args.augment_num < 1 or args.batch_size < 1:
        parser.error('augment_num and batch_size must be positive.')
    args.output_path = args.output_path or args.database
    seizures = list_seizures(args.database, args.patient_idx)
    for seizure_idx in seizures if args.seizure_idx is None else [args.seizure_idx]:
        set_all_seeds(args.random_seed + seizures.index(seizure_idx))
        generate(args, args.patient_idx, seizure_idx)
