import argparse
import copy
import os
import sys
from datetime import datetime
from types import SimpleNamespace
import torch
import torch_geometric
from torch.optim.lr_scheduler import OneCycleLR
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if not __package__:
    sys.path.insert(0, ROOT)

from dataset.dataset_awgcn_losocv import AGPatientDataset, AGSeizureDataset
from model.model_awgcn import UNet, AdaptiveGCN, FocalLoss
from train.utils import find_checkpoint, load_config, set_all_seeds, compute_chunk_metrics


def train(args, patient_idx, seizure_idx, train_dataloader, log=None, timestamp=None):
    set_all_seeds(seed=args.seed)

    unet = UNet(in_channels=args.in_channels,
                hid_channels=args.hid_channels,
                out_channels=args.in_channels,
                ch_multipliers=args.ch_multipliers,
                num_res_blocks=args.num_res_blocks,
                apply_attn=args.apply_attn,
                drop_rate=args.drop_rate)
    model = AdaptiveGCN(window_size=args.window_length,
                        n_chs=args.n_chs,
                        sfreq=args.sfreq,
                        gcn_channels=args.gcn_channels,
                        backbone=unet)
    model = model.to(args.device)

    loss_fn = FocalLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = args.epochs * len(train_dataloader)
    scheduler = OneCycleLR(max_lr=args.max_lr,
                           optimizer=optimizer,
                           pct_start=args.pct_start if args.pct_start * total_steps != 1 else 0.5 / total_steps,
                           div_factor=args.div_factor,
                           three_phase=args.three_phase,
                           anneal_strategy=args.anneal_strategy,
                           final_div_factor=args.final_div_factor,
                           total_steps=total_steps)

    start_epoch = 0

    if args.resume:
        checkpoint_path = find_checkpoint(args, patient_idx, seizure_idx)
        checkpoint = torch.load(checkpoint_path, map_location=args.device, weights_only=True) if checkpoint_path else None
        if checkpoint is not None:
            if checkpoint['train_seizures'] != train_dataloader.dataset.seizures_list or checkpoint['augment'] != args.augment:
                raise ValueError('Checkpoint does not match the training fold or augmentation.')
            start_epoch = checkpoint['epoch']
            model.load_state_dict(checkpoint['model'])
            optimizer.load_state_dict(checkpoint['optimizer'])
            if scheduler.total_steps == checkpoint['scheduler']['total_steps']:
                scheduler.load_state_dict(checkpoint['scheduler'])
            else:
                scheduler.last_epoch = start_epoch * len(train_dataloader)
                for group, lr in zip(optimizer.param_groups, scheduler.get_lr()):
                    group['lr'] = lr
            print(f'Successfully load checkpoint to resume {patient_idx}-{seizure_idx}.')

        else:
            print(f'No checkpoint found.')

    for epoch in range(start_epoch, args.epochs):
        model.train()
        loss_train = 0
        labels_true, labels_pred, labels_prob = [], [], []

        for data, label in tqdm(train_dataloader, desc=f'Train-{patient_idx}-{seizure_idx}-{epoch + 1:03d}', colour='green', file=sys.stdout):
            optimizer.zero_grad()

            data = data.to(args.device)
            label = label.to(args.device)

            with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=args.bf16):
                logits = model(input=data, method=args.graph_weights_type, return_logits=True)[0]
            logits = logits.float()
            prob = logits.softmax(dim=1)
            pred = prob.argmax(dim=1)

            loss = loss_fn(logits, label)
            loss_train += loss.item()

            loss.backward()
            optimizer.step()
            scheduler.step()

            labels_true.extend(label.detach().cpu().numpy())
            labels_pred.extend(pred.detach().cpu().numpy())
            labels_prob.extend(prob.detach().cpu().numpy())

        chunk_metrics_train = compute_chunk_metrics(labels_true, labels_pred, labels_prob)
        state_train = (f'Train-{patient_idx}-{seizure_idx}-{epoch + 1:03d} performance:\n'
                       f'  Total Metrics | Total Loss: {loss_train:.4f} | Mean Loss: {loss_train / len(train_dataloader):.4f} | Model Score: {chunk_metrics_train["f1-score"]:.4f} \n'
                       f'  Chunk Metrics | AUC: {chunk_metrics_train["auc"]:.4f} | Accuracy: {chunk_metrics_train["accuracy"]:.4f} | Specificity: {chunk_metrics_train["specificity"]:.4f} | Sensitivity: {chunk_metrics_train["sensitivity"]:.4f}\n')
        print(state_train)
        log.write(state_train + '\n')

        if not (epoch + 1) % args.save_freq or epoch + 1 == args.epochs:
            # Save at fixed epochs. The held-out seizure is evaluated only by the test script.
            checkpoints_path = os.path.join(args.model_path, args.model_name, args.database_name, patient_idx)
            os.makedirs(checkpoints_path, exist_ok=True)
            checkpoint_path = os.path.join(checkpoints_path, f'{patient_idx}-{seizure_idx}-{timestamp}.pt')
            checkpoint = {'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                          'scheduler': scheduler.state_dict(), 'epoch': epoch + 1,
                          'train_seizures': train_dataloader.dataset.seizures_list,
                          'held_out': seizure_idx, 'augment': args.augment, 'patient': patient_idx}
            torch.save(checkpoint, checkpoint_path)
            print(f'Checkpoint saved at {os.path.abspath(checkpoint_path)}\n')
            log.write(f'Checkpoint saved at {os.path.abspath(checkpoint_path)}\n')

    print(f'Patient-{patient_idx}-{seizure_idx} training finished.')
    log.write(f'Patient-{patient_idx}-{seizure_idx} training finished.')


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--database_name', type=str, default='chbmit')
    parser.add_argument("--database_path", type=str, default=os.path.join(ROOT, 'database/chb-mit-scale-eeg-database'))
    parser.add_argument('--database_config', type=str, default=os.path.join(ROOT, 'config/database_chbmit.json'))

    parser.add_argument("--model_name", type=str, default="awgcn")
    parser.add_argument("--model_logs", type=str, default=os.path.join(ROOT, 'log'))
    parser.add_argument("--model_path", type=str, default=os.path.join(ROOT, 'checkpoint_losocv'))
    parser.add_argument("--model_config", type=str, default=os.path.join(ROOT, 'config/params_awgcn.json'))

    parser.add_argument("--seed", type=int, default=123456)
    parser.add_argument("--augment", type=str, default=None)
    parser.add_argument("--augment_path", type=str, default=None)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")

    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--seizure_idx", type=str, default=None, help="Held-out seizure, e.g. seizure-1")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument("--save_freq", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=4)

    parser.add_argument("--patient_idx", type=str, default=None)
    parser.add_argument("--patients_list", type=str, nargs="+", default=["chb02"])
    train_args = parser.parse_args()
    if train_args.bf16 and (not train_args.device.startswith("cuda") or not torch.cuda.is_bf16_supported()):
        parser.error("--bf16 requires a CUDA device with BF16 support.")

    model_name = train_args.model_name
    model_config = load_config(train_args.model_config)
    model_config = SimpleNamespace(**model_config)

    database_name = train_args.database_name
    database_config = load_config(train_args.database_config)
    database_config = SimpleNamespace(**database_config)

    print(f"Model name: {model_name}\n"
          f"Database name: {train_args.database_name}, augmented by {train_args.augment}")

    args = SimpleNamespace(**vars(train_args), **vars(model_config), **vars(database_config))

    model_log_path = os.path.join(args.model_logs, args.model_name, args.database_name, "train")
    os.makedirs(model_log_path, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    model_log_path = os.path.join(str(model_log_path), f"log_{args.model_name}_{args.database_name}_{timestamp}.txt")
    model_log = open(model_log_path, 'w', encoding='utf-8')

    model_log.write("Arguments:\n")
    for key, value in vars(args).items():
        model_log.write(f"  {key}: {value}\n")
    model_log.write("\n")

    patients_list = args.patients_list if args.patient_idx is None else [args.patient_idx]
    for patient_idx in patients_list:
        print(f"Training patient: {patient_idx}")
        patient_dataset = AGPatientDataset(args, patient_idx)
        patient_seizures = patient_dataset.patient_seizures

        if len(patient_seizures) < 2:
            raise ValueError(f'LOSO requires at least two seizures for {patient_idx}.')
        for seizure_idx in patient_seizures if args.seizure_idx is None else [args.seizure_idx]:
            train_seizures = copy.copy(patient_seizures)
            train_seizures.remove(seizure_idx)
            train_dataset = AGSeizureDataset(patient_dataset, train_seizures, load_augment=True, held_out=seizure_idx)
            state = (f'Held out: {seizure_idx}, training: {train_seizures}, windows per file: {train_dataset.dataset_nums}, '
                     f'excluded overlapping windows: {train_dataset.excluded}\n')
            print(state)
            model_log.write(state)
            train_dataloader = torch_geometric.loader.DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=args.device.startswith("cuda"))

            train(args, patient_idx, seizure_idx, train_dataloader, model_log, timestamp)

    model_log.close()
