import argparse
import os
import sys
import tempfile
import torch
from torch import nn
from torch.optim import Adam, lr_scheduler
from torch.utils.data import DataLoader, DistributedSampler
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if not __package__:
    sys.path.insert(0, ROOT)

from model.utils import generalized_gaussian_noise
from train.utils import load_config, generalized_gaussion_log_likelihood, RunningStatistics, EMA, set_all_seeds, get_beta_schedule, ModelWrapper
from dataset.dataset_gdm_losocv import GDMDataset, list_seizures
from model.model_gdm import DiffusionModel, UNet
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.multiprocessing as mp


def train(rank=0, args=None, dataset=None, temp_dir=''):
    device = torch.device(args.device)
    distributed = args.distributed

    def logger(msg, **kwargs):
        if not distributed or dist.get_rank() == 0:
            print(msg, **kwargs)

    seed = args.seed
    set_all_seeds(seed)

    timesteps = args.timesteps
    betas = get_beta_schedule(beta_schedule=args.beta_schedule,
                              beta_start=args.beta_start,
                              beta_end=args.beta_end,
                              timesteps=timesteps)

    block_size = args.block_size
    in_channels = args.in_channels * block_size ** 2
    out_channels = args.in_channels * block_size ** 2
    unet_model = UNet(in_channels=in_channels,
                      hid_channels=args.hid_channels,
                      out_channels=out_channels,
                      ch_multipliers=args.ch_multipliers,
                      num_res_blocks=args.num_res_blocks,
                      apply_attn=args.apply_attn,
                      drop_rate=args.drop_rate)

    if block_size > 1:
        pre_transform = torch.nn.PixelUnshuffle(block_size)  # space-to-depth
        post_transform = torch.nn.PixelShuffle(block_size)  # depth-to-space
        unet_model = ModelWrapper(unet_model, pre_transform, post_transform)

    if distributed:
        # check whether torch.distributed is available
        # CUDA devices are required to run with NCCL backend
        assert dist.is_available() and torch.cuda.is_available()

        if args.rigid_launch:
            # launched by torch.multiprocessing.spawn
            # share information and initialize the distributed package via shared file-system (FileStore)
            # adapted from https://github.com/NVlabs/stylegan2-ada-pytorch
            # currently, this only supports single-node training
            assert temp_dir, "Temporary directory cannot be empty!"
            init_method = f"file://{os.path.join(os.path.abspath(temp_dir), '.torch_distributed_init')}"
            dist.init_process_group("nccl", init_method=init_method, rank=rank, world_size=args.num_gpus)
            local_rank = rank
            os.environ["WORLD_SIZE"] = str(args.num_gpus)
            os.environ["LOCAL_RANK"] = str(rank)
        else:
            # launched by either torch.distributed.elastic (single-node) or Slurm srun command (multi-node)
            # elastic launch with C10d rendezvous backend by default uses TCPStore
            # initialize with environment variables for maximum customizability
            world_size = int(os.environ.get("WORLD_SIZE", os.environ.get("SLURM_NTASKS", "1")))
            rank = int(os.environ.get("RANK", os.environ.get("SLURM_PROCID", "0")))
            dist.init_process_group("nccl", init_method="env://", world_size=world_size, rank=rank)
            # global process id across all node(s)
            local_world_size = (int(os.environ.get("LOCAL_WORLD_SIZE", "0")) or
                                int(os.environ.get("SLURM_GPUS_ON_NODE", "0")) or
                                torch.cuda.device_count())
            # local device id on a single node
            local_rank = int(os.environ.get("LOCAL_RANK", "0")) or rank % local_world_size
            args.num_gpus = world_size or local_world_size
            os.environ["WORLD_SIZE"] = os.environ.get("WORLD_SIZE", str(world_size))

        logger(f"Using distributed training with {args.num_gpus} GPU(s).")
        torch.cuda.set_device(local_rank)
        unet_model.cuda()
        unet_model = DDP(unet_model, device_ids=[local_rank, ])
        device = torch.device(f"cuda:{local_rank}")

    else:
        rank = local_rank = 0
        unet_model = unet_model.to(device)

    is_leader = rank == 0
    dataset_name = args.dataset_name

    sampler = DistributedSampler(dataset, shuffle=True, seed=seed) if distributed else None

    batch_size = args.batch_size // args.num_accum
    if distributed:
        batch_size = batch_size // int(os.environ.get("WORLD_SIZE", "1"))
    if batch_size < 1:
        raise ValueError('batch_size must be at least num_accum times the number of workers in the process group.')
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=(sampler is None), sampler=sampler,
                            num_workers=args.num_workers, pin_memory=device.type == "cuda", drop_last=False)

    logger(f"Dataset: {dataset_name}")
    logger(f"Held out: {dataset.seizure_idx}, training: {dataset.train_seizures}, windows: {len(dataset)}")

    distribution_p = args.distribution_p
    if args.auto_set_p:
        distribution_p = float(DiffusionModel.initialize_p(DataLoader(dataset, batch_size=batch_size),
                                                          generalized_gaussion_log_likelihood))
    diffusion_model = DiffusionModel(betas, model_var_type=args.var_type, distribution_p=distribution_p)
    logger(f"Setting p is {distribution_p:.2f}")

    checkpoints_save_dir = os.path.join(args.save_path, dataset_name, args.patient_name, dataset.seizure_idx)
    checkpoint_save_path = os.path.join(checkpoints_save_dir, 'gdm.pt')
    checkpoints_save_freq = args.save_freq

    if is_leader:
        os.makedirs(checkpoints_save_dir, exist_ok=True)

    logger(f"Checkpoint will be saved to {os.path.abspath(checkpoints_save_dir)}, every {checkpoints_save_freq} epoch(s)")

    epochs = args.epochs
    num_accum = args.num_accum
    grad_norm = args.grad_norm
    use_ema = args.use_ema
    ema_decay = args.ema_decay
    resume = args.resume
    world_size = int(os.environ.get("WORLD_SIZE", "1"))

    start_epoch = 0

    stats = RunningStatistics(loss=None)
    generator = torch.Generator(device).manual_seed(8191 + rank)
    optimizer = Adam(unet_model.parameters(), lr=args.lr, betas=(args.beta1, args.beta2))
    scheduler = lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda t: min((t + 1) / args.warmup, 1.0)) if args.warmup > 0 else None

    if use_ema:
        if isinstance(unet_model, DDP):
            ema = EMA(unet_model.module, decay=ema_decay)
        else:
            ema = EMA(unet_model, decay=ema_decay)

    trainess = {"model": unet_model.module if distributed else unet_model, "optimizer": optimizer}
    if use_ema:
        trainess["ema"] = ema
    if scheduler is not None:
        trainess["scheduler"] = scheduler
    if resume:
        checkpoint = torch.load(checkpoint_save_path, map_location=device, weights_only=True)
        if (checkpoint['patient'] != dataset.patient or checkpoint['held_out'] != dataset.seizure_idx
                or checkpoint['train_seizures'] != dataset.train_seizures):
            raise ValueError('GDM checkpoint does not match this fold.')
        for key, module in trainess.items():
            module.load_state_dict(checkpoint[key])
        start_epoch = checkpoint["epochs"]
        logger(f"Load checkpoint from {os.path.abspath(checkpoint_save_path)}")

    if device.type == "cuda" and torch.backends.cudnn.is_available():
        torch.backends.cudnn.benchmark = False

    logger(f"Training starts and Diffusion model p is {diffusion_model.p:.2f}...", flush=True)

    for epoch in range(start_epoch, epochs):
        stats.reset()
        unet_model.train()
        results = dict()

        if isinstance(sampler, DistributedSampler):
            sampler.set_epoch(epoch)

        with tqdm(dataloader, desc=f"{epoch + 1:03d}/{epochs:03d} epochs", disable=not is_leader, file=sys.stdout, colour='green') as tm:
            for idx, x in enumerate(tm):
                if isinstance(x, list) or isinstance(x, tuple):
                    x = x[0]
                x_start = x.to(device)
                noise = generalized_gaussian_noise(x_start, p=distribution_p, device=device)
                t = torch.empty((x.shape[0],), dtype=torch.int64, device=device).random_(to=timesteps, generator=generator)

                loss = diffusion_model.train_losses_mse(unet_model, x_start, t, noise)
                assert loss.shape == (x.shape[0],)
                loss = loss.mean()
                group_size = min(num_accum, len(dataloader) - idx // num_accum * num_accum)
                loss.div(group_size).backward()

                if (idx + 1) % num_accum == 0 or idx + 1 == len(dataloader):
                    nn.utils.clip_grad_norm_(unet_model.parameters(), max_norm=grad_norm)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    if scheduler is not None:
                        scheduler.step()

                    if use_ema and hasattr(ema, "update"):
                        ema.update()

                loss = loss.detach()
                if distributed:
                    dist.reduce(loss, dst=0, op=dist.ReduceOp.SUM)
                    loss.div_(world_size)
                stats.update(x.shape[0], loss=loss.item() * x.shape[0])
                tm.set_postfix(stats.extract())
                results.update(stats.extract())

        if not (epoch + 1) % checkpoints_save_freq or epoch + 1 == epochs:
            if is_leader:
                checkpoint = {key: module.state_dict() for key, module in trainess.items()}
                checkpoint.update(epochs=epoch + 1, results=results, patient=dataset.patient,
                                  held_out=dataset.seizure_idx, train_seizures=dataset.train_seizures,
                                  distribution_p=distribution_p, args=vars(args))
                torch.save(checkpoint, checkpoint_save_path)
                logger(f'Checkpoint saved at {checkpoint_save_path}, loss: {results["loss"]:.6f}')
        if distributed:
            dist.barrier()
    if distributed:
        dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--dataset_name', type=str, default='chbmit')
    parser.add_argument('--database', type=str, default=os.path.join(ROOT, 'database/chb-mit-scale-eeg-database'))
    parser.add_argument('--patient_name', '--patient_idx', type=str, default='chb02')
    parser.add_argument('--seizure_idx', type=str, default=None, help='Held-out seizure, e.g. seizure-1')
    parser.add_argument('--database_config', type=str, default=os.path.join(ROOT, 'config/database_chbmit.json'))
    parser.add_argument('--model_config', type=str, default=os.path.join(ROOT, 'config/params_gdm.json'))
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--distributed', action='store_true')
    parser.add_argument('--rigid_launch', action='store_true')
    parser.add_argument('--num_gpus', type=int, default=1)
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--epochs', type=int, default=1000)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--use_ema', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--device', type=str, default='cuda:0' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--num_accum', type=int, default=1)
    parser.add_argument('--block_size', type=int, default=1)
    parser.add_argument('--save_path', type=str, default=os.path.join(ROOT, 'checkpoint_losocv/gdm'))
    parser.add_argument('--save_freq', type=int, default=10)
    config_args, _ = parser.parse_known_args()
    parser.add_argument('-h', '--help', action='help')
    params = load_config(config_args.model_config)
    params['beta1'], params['beta2'] = params.pop('betas')
    for key, value in params.items():
        if isinstance(value, bool):
            parser.add_argument('--' + key, action=argparse.BooleanOptionalAction, default=value)
        elif isinstance(value, list):
            parser.add_argument('--' + key, nargs='+', type=int, default=value)
        else:
            parser.add_argument('--' + key, type=type(value), default=value)
    parser.set_defaults(**load_config(config_args.database_config))
    args = parser.parse_args()
    if args.epochs < 1 or args.save_freq < 1:
        parser.error('epochs and save_freq must be positive.')
    if args.in_channels != args.n_chs or args.timesteps < 2 or args.distribution_p <= 0:
        parser.error('Check in_channels, timesteps and distribution_p.')
    if args.num_accum < 1 or args.batch_size < args.num_accum or args.batch_size % args.num_accum:
        parser.error('batch_size must be a positive multiple of num_accum.')

    seizures = list_seizures(args.database, args.patient_name)
    for seizure_idx in seizures if args.seizure_idx is None else [args.seizure_idx]:
        dataset = GDMDataset(args.database, args.patient_name, seizure_idx, sfreq=args.sfreq,
                             n_chs=args.n_chs, n_times=args.window_length, stride=args.window_stride[1])
        if args.distributed and args.rigid_launch:
            with tempfile.TemporaryDirectory() as temp_dir:
                mp.spawn(train, args=(args, dataset, temp_dir), nprocs=args.num_gpus)
        else:
            train(args=args, dataset=dataset)
