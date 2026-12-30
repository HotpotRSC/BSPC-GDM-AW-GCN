import json
import os
import random
import re
import weakref

import numpy as np
import torch
from sklearn.metrics import roc_curve, auc
from torch import nn
from scipy.special import gamma


def smooth_probability(prob, window_size):
    prob = np.asarray(prob)
    window_size = min(window_size, len(prob))
    if window_size <= 1:
        return prob

    window_size = window_size - 1 if window_size % 2 == 0 else window_size
    mid = np.convolve(prob, np.ones(window_size, dtype=int), 'valid') / window_size

    denominator = np.arange(1, window_size, 2)
    start = np.cumsum(prob[:window_size - 1])[::2] / denominator

    stop = (np.cumsum(prob[:-window_size:-1])[::2] / denominator)[::-1]

    prob_smooth = np.concatenate((start, mid, stop))
    return prob_smooth


def load_config(config_file):
    with open(config_file, 'r') as f:
        config = json.load(f)
    return config


def find_checkpoint(args, patient_idx, seizure_idx):
    path = os.path.join(args.model_path, args.model_name, args.database_name, patient_idx)
    if not os.path.isdir(path):
        return None
    paths = [os.path.join(path, name) for name in os.listdir(path)
             if name.startswith(f'{patient_idx}-{seizure_idx}-') and name.endswith('.pt')]
    return max(paths, key=os.path.getmtime, default=None)


def set_all_seeds(seed=1234):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_chunk_metrics(labels_true, labels_pred, labels_prob=None):
    tp, tn, fp, fn = 0, 0, 0, 0
    for true, pred in zip(labels_true, labels_pred):
        if true == 1 and pred == 1:
            tp += 1  # 真正例
        elif true == 0 and pred == 0:
            tn += 1  # 真反例
        elif true == 0 and pred == 1:
            fp += 1  # 假正例
        elif true == 1 and pred == 0:
            fn += 1  # 假反例

    accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) != 0 else 0
    sensitivity = tp / (tp + fn) if (tp + fn) != 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) != 0 else 0
    f1_score = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0

    metrics = {"accuracy": accuracy, "sensitivity": sensitivity, "specificity": specificity, "f1-score": f1_score, "tp": tp, "tn": tn, "fp": fp, "fn": fn}

    if labels_prob is not None:
        fpr, tpr, thresholds = roc_curve(np.array(labels_true), np.array(labels_prob)[:, 1])
        auc_score = auc(fpr, tpr)
        metrics["auc"] = auc_score

    return metrics


def compute_event_metrics(args, labels_true, labels_prob):
    preictal_counts = len(np.where(np.array(labels_true) == 1)[0])
    interictal_counts = len(np.where(np.array(labels_true) == 0)[0])

    preictal_length = ((preictal_counts - 1) * args.window_stride[1] + args.window_length)
    interictal_length = ((interictal_counts - 1) * args.window_stride[0] + args.window_length)

    labels_prob = np.asarray(labels_prob)[:, 1]
    labels_prob_smooth = np.concatenate((smooth_probability(labels_prob[:interictal_counts], args.smooth_size),
                                         smooth_probability(labels_prob[interictal_counts:], args.smooth_size)))

    time_counter = 0
    alarm_counter = 0

    alarm_true_time = []
    alarm_false_time = []

    cooldown_time = args.cooldown * 60
    last_alarm_time = -cooldown_time  # 保证开始时可以报警

    for idx in range(len(labels_prob_smooth)):

        # 更新时间
        stride = args.window_stride[labels_true[idx]]
        if idx == 0 or labels_true[idx] != labels_true[idx - 1]:
            time_counter += args.window_length
            alarm_counter = 0
        else:
            time_counter += stride

        # 如果还在报警冷却期，跳过报警检测
        if time_counter - last_alarm_time < cooldown_time:
            continue

        # 持续报警计数
        if labels_prob_smooth[idx] > args.threshold:
            alarm_counter += stride
        else:
            alarm_counter = 0

        # 达到持续时间要求
        if alarm_counter >= args.persistence:

            interval = interictal_length + preictal_length - time_counter

            if labels_true[idx] == 1:
                alarm_true_time.append(interval)

            else:
                alarm_false_time.append(interval)

            # 记录此次报警时间
            last_alarm_time = time_counter

            # 重置持续计数
            alarm_counter = 0

    alarm_fpr = len(alarm_false_time) / (interictal_length / 3600)

    metrics = {"alarm_fp": len(alarm_false_time), "alarm_tp": len(alarm_true_time), "alarm_fpr": alarm_fpr, "alarm_true_time": alarm_true_time, "alarm_false_time": alarm_false_time}
    return metrics


def _warmup_beta(beta_start, beta_end, timesteps, warmup_frac, dtype):
    betas = beta_end * torch.ones(timesteps, dtype=dtype)
    warmup_time = int(timesteps * warmup_frac)
    betas[:warmup_time] = torch.linspace(beta_start, beta_end, warmup_time, dtype=dtype)
    return betas


def get_beta_schedule(beta_schedule, beta_start, beta_end, timesteps, dtype=torch.float64):
    if beta_schedule == 'quad':
        betas = torch.linspace(beta_start ** 0.5, beta_end ** 0.5, timesteps, dtype=dtype) ** 2
    elif beta_schedule == 'linear':
        betas = torch.linspace(beta_start, beta_end, timesteps, dtype=dtype)
    elif beta_schedule == 'warmup10':
        betas = _warmup_beta(beta_start, beta_end, timesteps, 0.1, dtype=dtype)
    elif beta_schedule == 'warmup50':
        betas = _warmup_beta(beta_start, beta_end, timesteps, 0.5, dtype=dtype)
    elif beta_schedule == 'const':
        betas = beta_end * torch.ones(timesteps, dtype=dtype)
    elif beta_schedule == 'jsd':  # 1/T, 1/(T-1), 1/(T-2), ..., 1
        betas = 1. / torch.linspace(timesteps, 1, timesteps, dtype=dtype)
    else:
        raise NotImplementedError(beta_schedule)
    assert betas.shape == (timesteps, )
    return betas


def natural_sort_key(text):
    return [int(c) if c.isdigit() else c.lower() for c in re.split('([0-9]+)', text)]


def generalized_gaussion_log_likelihood(p, data, mu, sigma):
    n = data.shape[0]
    term1 = -n * np.log(2 * sigma * p ** (1 / p) * gamma(1 + 1 / p))
    term2 = -np.sum(np.abs(data - mu) ** p / (p * sigma ** p), axis=0)
    result = np.sum(term1 + term2)
    return result


class ModelWrapper(nn.Module):
    def __init__(self, model, pre_transform=None, post_transform=None):
        super().__init__()
        self._model = model
        self.pre_transform = pre_transform
        self.post_transform = post_transform

    def forward(self, x, *args, **kwargs):
        if self.pre_transform is not None:
            x = self.pre_transform(x)
        out = self._model(x, *args, **kwargs)
        if self.post_transform is not None:
            out = self.post_transform(out)
        return out


class RunningStatistics:
    def __init__(self, **kwargs):
        self.count = 0
        self.stats = []
        for k, v in kwargs.items():
            self.stats.append((k, v or 0))
        self.stats = dict(self.stats)

    def reset(self):
        self.count = 0
        for k in self.stats:
            self.stats[k] = 0

    def update(self, n, **kwargs):
        self.count += n
        for k, v in kwargs.items():
            self.stats[k] = self.stats.get(k, 0) + v

    def extract(self):
        avg_stats = []
        for k, v in self.stats.items():
            avg_stats.append((k, v / self.count))
        return dict(avg_stats)

    def __repr__(self):
        out_str = "Count(s): {}\n"
        out_str += "Statistics:\n"
        for k in self.stats:
            out_str += f"\t{k} = {{{k}}}\n"  # double curly-bracket to escape
        return out_str.format(self.count, **self.stats)


class EMA:
    """
    exponential moving average
    inspired by:
    [1] https://github.com/fadel/pytorch_ema
    [2] https://github.com/tensorflow/tensorflow/blob/v2.9.1/tensorflow/python/training/moving_averages.py#L281-L685
    """

    def __init__(self, model, decay=0.9999):
        shadow = []
        refs = []
        for k, v in model.named_parameters():
            if v.requires_grad:
                shadow.append((k, v.detach().clone()))
                refs.append((k, weakref.ref(v)))
        self.shadow = dict(shadow)
        self._refs = dict(refs)
        self.decay = decay
        self.num_updates = -1
        self.backup = None

    def update(self):
        self.num_updates += 1
        decay = min(self.decay, (1 + self.num_updates) / (10 + self.num_updates))
        for k, _ref in self._refs.items():
            assert _ref() is not None, "referenced object no longer exists!"
            self.shadow[k] += (1 - decay) * (_ref().data - self.shadow[k])

    def apply(self):
        self.backup = dict([
            (k, _ref().detach().clone()) for k, _ref in self._refs.items()])
        for k, _ref in self._refs.items():
            _ref().data.copy_(self.shadow[k])

    def restore(self):
        for k, _ref in self._refs.items():
            _ref().data.copy_(self.backup[k])
        self.backup = None

    def __enter__(self):
        self.apply()

    def __exit__(self, *exc):
        self.restore()

    def state_dict(self):
        return {
            "decay": self.decay,
            "shadow": self.shadow,
            "num_updates": self.num_updates
        }

    @property
    def extra_states(self):
        return {"decay", "num_updates"}

    def load_state_dict(self, state_dict, strict=True):
        _dict_keys = set(self.__dict__["shadow"]).union(self.extra_states)
        dict_keys = set(state_dict["shadow"]).union(self.extra_states)
        incompatible_keys = set.symmetric_difference(_dict_keys, dict_keys) \
            if strict else set.difference(_dict_keys, dict_keys)
        if incompatible_keys:
            raise RuntimeError(
                "Key mismatch!\n"
                f"Missing key(s): {', '.join(set.difference(_dict_keys, dict_keys))}."
                f"Unexpected key(s): {', '.join(set.difference(dict_keys, _dict_keys))}"
            )
        self.__dict__.update(state_dict)
