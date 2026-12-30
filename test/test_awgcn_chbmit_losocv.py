import argparse
import os
import sys
from datetime import datetime
from types import SimpleNamespace
import torch
import torch_geometric
from tqdm import tqdm
from scipy.stats import binom
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if not __package__:
    sys.path.insert(0, ROOT)

from dataset.dataset_awgcn_losocv import AGPatientDataset, AGSeizureDataset
from model.model_awgcn import AdaptiveGCN, UNet
from train.utils import find_checkpoint, load_config, set_all_seeds, compute_chunk_metrics, compute_event_metrics


def evaluate(args, patient_idx, seizure_idx, dataloader):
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

    checkpoint_path = find_checkpoint(args, patient_idx, seizure_idx)
    if checkpoint_path is None:
        raise FileNotFoundError(f'No checkpoint for {patient_idx}-{seizure_idx} in {args.model_path}')
    print(f'Load checkpoint from {checkpoint_path}...')
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    if checkpoint.get('held_out') != seizure_idx or checkpoint.get('patient') != patient_idx or seizure_idx in checkpoint['train_seizures']:
        raise ValueError(f'Checkpoint does not match {patient_idx}-{seizure_idx}.')
    print(f"Training seizures: {checkpoint['train_seizures']}, augmentation: {checkpoint['augment']}, epoch: {checkpoint['epoch']}")
    model.load_state_dict(checkpoint['model'])
    print(f'Successfully load checkpoint to test {patient_idx}-{seizure_idx}.')

    model.eval()
    with torch.no_grad():
        labels_true, labels_pred, labels_prob = [], [], []

        for data, label in tqdm(dataloader, desc=f'{patient_idx}-{seizure_idx}', colour='yellow', file=sys.stdout):
            data = data.to(args.device)
            label = label.to(args.device)

            prob = model(input=data, method=args.graph_weights_type)[0]
            pred = prob.argmax(dim=1)

            labels_true.extend(label.detach().cpu().numpy())
            labels_pred.extend(pred.detach().cpu().numpy())
            labels_prob.extend(prob.detach().cpu().numpy())

        chunk_metrics = compute_chunk_metrics(labels_true, labels_pred, labels_prob)
        event_metrics = compute_event_metrics(args, labels_true, labels_prob)

        # 判断该发作是否被正确预测
        # 如果 TP > 0，说明该发作被成功预测
        seizure_predicted = 1 if event_metrics["alarm_tp"] > 0 else 0

        state = (f'{patient_idx}-{seizure_idx} performance | Real test windows: {len(labels_true)} | '
                 f'Training augmentation: {checkpoint["augment"]} | Epoch: {checkpoint["epoch"]}\n'
                 f'  Chunk Metrics | AUC: {chunk_metrics["auc"]:.4f} | Accuracy: {chunk_metrics["accuracy"]:.4f} | Specificity: {chunk_metrics["specificity"]:.4f} | Sensitivity: {chunk_metrics["sensitivity"]:.4f}\n'
                 f'  Event Metrics | FP: {event_metrics["alarm_fp"]} | FPR: {event_metrics["alarm_fpr"]:.4f}/h | TP: {event_metrics["alarm_tp"]:.4f} | Predicted: {seizure_predicted}\n')
        print(state)

    return state, chunk_metrics, event_metrics, seizure_predicted


def compute_binomial_p_value(m, M, fpr, sop_minutes=60):
    """
    使用二项分布计算随机情况下至少预测成功 m 个发作的概率。

    m: 正确预测的发作数
    M: 患者总发作数
    fpr: FPR，单位为 false alarms/hour
    sop_minutes: Seizure Occurrence Period，单位为分钟
    """

    if M <= 0:
        return np.nan, np.nan

    if m < 0 or m > M:
        raise ValueError(f"Invalid m={m}, M={M}. Expected 0 <= m <= M.")

    # SOP 从分钟转换为小时
    sop_hours = sop_minutes / 60.0

    # P ≈ 1 - exp(-FPR × SOP)
    # FPR 的单位为 false alarms/hour
    random_prediction_prob = 1.0 - np.exp(-fpr * sop_hours)

    # 数值保护
    random_prediction_prob = np.clip(random_prediction_prob, 0.0, 1.0)

    # X ~ Binomial(M, P)
    # p-value = P(X >= m)
    if m <= 0:
        p_value = 1.0
    else:
        p_value = binom.sf(m - 1, M, random_prediction_prob)

    return p_value, random_prediction_prob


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
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")

    parser.add_argument("--cooldown", type=int, default=10)
    parser.add_argument("--smooth_size", type=int, default=10)
    parser.add_argument("--persistence", type=int, default=30)
    parser.add_argument("--threshold", type=float, default=0.6)

    parser.add_argument("--sop", type=int, default=60)
    parser.add_argument("--significance_level", type=float, default=0.001)

    parser.add_argument("--patient_idx", type=str, default=None)
    parser.add_argument("--patients_list", type=str, nargs="+", default=["chb02"])
    test_args = parser.parse_args()

    model_name = test_args.model_name
    model_config = load_config(test_args.model_config)
    model_config = SimpleNamespace(**model_config)

    database_name = test_args.database_name
    database_config = load_config(test_args.database_config)
    database_config = SimpleNamespace(**database_config)

    print(f"Model name: {model_name}\n"
          f"Database name: {test_args.database_name}")

    args = SimpleNamespace(**vars(test_args), **vars(model_config), **vars(database_config))

    model_log_path = os.path.join(args.model_logs, args.model_name, args.database_name, 'test')
    os.makedirs(model_log_path, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    model_log_path = os.path.join(str(model_log_path), f"log_{args.model_name}_{args.database_name}_{timestamp}.txt")
    model_log = open(model_log_path, 'w', encoding='utf-8')

    if args.database_name == 'chbmit' and args.connectivity_type.lower().startswith('allwithnoise'):
        notice = ("Pipeline check only. Class-specific connectivity can reveal test labels. "
                  "Shuffled interictal windows do not preserve alarm timing.")
        print(notice)
        model_log.write(notice + "\n\n")

    model_log.write("Arguments:\n")
    for key, value in vars(args).items():
        model_log.write(f"  {key}: {value}\n")
    model_log.write("\n")

    # ============================================================
    # Patient-level metrics
    # ============================================================
    patients_auc = {}
    patients_acc = {}
    patients_spe = {}
    patients_sen = {}

    patients_FPR = {}
    patients_SEN = {}

    # ============================================================
    # Statistical significance results
    # ============================================================
    patients_p_value = {}
    patients_random_prob = {}
    patients_significant = {}

    # ============================================================
    # Seizure-level metrics
    # ============================================================
    seizures_auc_all = {}
    seizures_acc_all = {}
    seizures_spe_all = {}
    seizures_sen_all = {}
    seizures_fpr_all = {}
    seizures_predicted_all = {}
    patients_seizure_counts = {}

    patients_list = args.patients_list if args.patient_idx is None else [args.patient_idx]

    # ============================================================
    # Patient loop
    # ============================================================
    for patient_idx in patients_list:
        print(f"Testing patient: {patient_idx}")

        patient_dataset = AGPatientDataset(args, patient_idx)
        patient_seizures = patient_dataset.patient_seizures
        if len(patient_seizures) < 2:
            raise ValueError(f'LOSO requires at least two seizures for {patient_idx}.')

        # M = total number of seizures
        patients_seizure_counts[patient_idx] = len(patient_seizures)

        seizures_auc = {}
        seizures_acc = {}
        seizures_sen = {}
        seizures_spe = {}
        seizures_fpr = {}
        seizures_predicted = {}

        # ========================================================
        # Seizure loop
        # ========================================================
        for seizure_idx in patient_seizures:
            print(f'The data of {patient_idx}-{seizure_idx} are taken as testing set.')

            test_seizures = [seizure_idx]
            test_dataset = AGSeizureDataset(patient_dataset, test_seizures, load_augment=False)
            test_dataloader = torch_geometric.loader.DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=args.device.startswith("cuda"))

            seizure_state, chunk_metrics, event_metrics, seizure_predicted = evaluate(args, patient_idx, seizure_idx, test_dataloader)
            model_log.write(seizure_state)

            seizures_auc[seizure_idx] = chunk_metrics["auc"]
            seizures_acc[seizure_idx] = chunk_metrics["accuracy"]
            seizures_sen[seizure_idx] = chunk_metrics["sensitivity"]
            seizures_spe[seizure_idx] = chunk_metrics["specificity"]
            seizures_fpr[seizure_idx] = event_metrics["alarm_fpr"]
            seizures_predicted[seizure_idx] = seizure_predicted

        # ========================================================
        # Store seizure-level metrics
        # ========================================================
        seizures_auc_all[patient_idx] = list(seizures_auc.values())
        seizures_acc_all[patient_idx] = list(seizures_acc.values())
        seizures_spe_all[patient_idx] = list(seizures_spe.values())
        seizures_sen_all[patient_idx] = list(seizures_sen.values())
        seizures_fpr_all[patient_idx] = list(seizures_fpr.values())
        seizures_predicted_all[patient_idx] = list(seizures_predicted.values())

        # ========================================================
        # Calculate patient-level statistics
        # ========================================================
        seizures_auc_values = list(seizures_auc.values())
        seizures_acc_values = list(seizures_acc.values())
        seizures_spe_values = list(seizures_spe.values())
        seizures_sen_values = list(seizures_sen.values())
        seizures_fpr_values = list(seizures_fpr.values())
        seizures_predicted_values = list(seizures_predicted.values())

        patient_auc_mean = np.mean(seizures_auc_values)
        patient_auc_std = np.std(seizures_auc_values)

        patient_acc_mean = np.mean(seizures_acc_values)
        patient_acc_std = np.std(seizures_acc_values)

        patient_spe_mean = np.mean(seizures_spe_values)
        patient_spe_std = np.std(seizures_spe_values)

        patient_sen_mean = np.mean(seizures_sen_values)
        patient_sen_std = np.std(seizures_sen_values)

        patient_FPR_mean = np.mean(seizures_fpr_values)
        patient_FPR_std = np.std(seizures_fpr_values)

        # ========================================================
        # Event-level SEN
        # m = correctly predicted seizures
        # M = total seizures
        # ========================================================
        m = int(np.sum(seizures_predicted_values))
        M = len(seizures_predicted_values)

        if M > 0:
            patient_SEN = m / M
        else:
            patient_SEN = np.nan

        # ========================================================
        # Statistical significance test
        # ========================================================
        # FPR: false alarms/hour
        # SOP: 60 minutes = 1 hour
        # P = 1 - exp(-FPR × SOP)
        # X ~ Binomial(M, P)
        # p = P(X >= m)
        # ========================================================
        patient_p_value, random_prediction_prob = compute_binomial_p_value(m=m, M=M, fpr=patient_FPR_mean, sop_minutes=args.sop)
        patient_significant = patient_p_value < args.significance_level

        patients_p_value[patient_idx] = patient_p_value
        patients_random_prob[patient_idx] = random_prediction_prob
        patients_significant[patient_idx] = patient_significant

        # ========================================================
        # Patient-level output
        # ========================================================
        patient_state = (f'Total patient-{patient_idx} performance:\n'
                         f'  Chunk Metrics | Mean AUC: {patient_auc_mean:.4f} ± {patient_auc_std:.4f} | Mean Accuracy: {patient_acc_mean:.4f} ± {patient_acc_std:.4f} | Mean Specificity: {patient_spe_mean:.4f} ± {patient_spe_std:.4f} | Sensitivity: {patient_sen_mean:.4f} ± {patient_sen_std:.4f}\n'
                         f'  Event Metrics | Mean FPR: {patient_FPR_mean:.4f} ± {patient_FPR_std:.4f}/h | Mean SEN: {patient_SEN:.4f} ({m}/{M})\n'
                         f'  Significance Test | p-value: {patient_p_value:.4f} | Significant (p < {args.significance_level}): {patient_significant}\n')

        print(patient_state)
        model_log.write(patient_state + "\n")

        patients_auc[patient_idx] = patient_auc_mean
        patients_acc[patient_idx] = patient_acc_mean
        patients_sen[patient_idx] = patient_sen_mean
        patients_spe[patient_idx] = patient_spe_mean
        patients_FPR[patient_idx] = patient_FPR_mean
        patients_SEN[patient_idx] = patient_SEN

    # ============================================================
    # Overall performance
    # ============================================================
    patients_auc_values = list(patients_auc.values())
    patients_acc_values = list(patients_acc.values())
    patients_sen_values = list(patients_sen.values())
    patients_spe_values = list(patients_spe.values())

    patients_auc_mean = np.mean(patients_auc_values)
    patients_auc_std = np.std(patients_auc_values)

    patients_acc_mean = np.mean(patients_acc_values)
    patients_acc_std = np.std(patients_acc_values)

    patients_sen_mean = np.mean(patients_sen_values)
    patients_sen_std = np.std(patients_sen_values)

    patients_spe_mean = np.mean(patients_spe_values)
    patients_spe_std = np.std(patients_spe_values)

    patients_FPR_values = list(patients_FPR.values())
    patients_SEN_values = list(patients_SEN.values())

    patients_FPR_mean = np.mean(patients_FPR_values)
    patients_FPR_std = np.std(patients_FPR_values)

    patients_SEN_mean = np.mean(patients_SEN_values)
    patients_SEN_std = np.std(patients_SEN_values)

    # ============================================================
    # Overall significance statistics
    # ============================================================
    total_patients = len(patients_p_value)
    sig_patients = sum(p < args.significance_level for p in patients_p_value.values())
    sig_ratio = sig_patients / total_patients if total_patients > 0 else 0.0

    patients_state = (f"The total number of patients is {len(patients_auc)}\n"
                      f"Chunks Level | Mean AUC: {patients_auc_mean:.4f} ± {patients_auc_std:.4f} | Mean Accuracy: {patients_acc_mean:.4f} ± {patients_acc_std:.4f} | Mean Specificity: {patients_spe_mean:.4f} ± {patients_spe_std:.4f} | Mean Sensitivity: {patients_sen_mean:.4f} ± {patients_sen_std:.4f}\n"
                      f"Events Level | Mean FPR: {patients_FPR_mean:.4f} ± {patients_FPR_std:.4f}/h | Mean SEN: {patients_SEN_mean:.4f} ± {patients_SEN_std:.4f}\n"
                      f"Significance Test | Significance Level: {args.significance_level} | Patients with p < {args.significance_level}: {sig_patients}/{total_patients} ({sig_ratio * 100:.1f}%)\n")

    print(patients_state)
    model_log.write(patients_state)

    # ============================================================
    # Detailed significance test results
    # ============================================================
    model_log.write("\n" + "=" * 90 + "\n")
    model_log.write("BINOMIAL DISTRIBUTION SIGNIFICANCE TEST\n")
    model_log.write("=" * 90 + "\n")
    model_log.write("H0: Model performance is no better than random prediction\n")
    model_log.write("H1: Model performance is better than random prediction\n")
    model_log.write("p-value = P(X >= m), X ~ Binomial(M, P)\n")
    model_log.write("P = 1 - exp(-FPR × SOP)\n")
    model_log.write(f"SOP = {args.sop} minutes = {args.sop / 60.0:.2f} hours\n")
    model_log.write("FPR is measured in false alarms/hour\n")
    model_log.write(f"Significance level = {args.significance_level}\n")
    model_log.write("=" * 90 + "\n")

    model_log.write("Patient | M | m | SEN | FPR (/h) | Random P | p-value | Significant\n")
    model_log.write("-" * 90 + "\n")

    for patient_idx in patients_list:
        M = patients_seizure_counts[patient_idx]
        predicted_list = seizures_predicted_all[patient_idx]
        m = int(np.sum(predicted_list))
        sen = patients_SEN[patient_idx]
        fpr = patients_FPR[patient_idx]
        random_prob = patients_random_prob[patient_idx]
        p_value = patients_p_value[patient_idx]
        significant = patients_significant[patient_idx]

        model_log.write(f"{patient_idx} | {M} | {m} | {sen:.4f} | {fpr:.6f} | {random_prob:.6e} | {p_value:.6e} | {significant}\n")

    # ============================================================
    # Overall significance result
    # ============================================================
    model_log.write("\n" + "-" * 90 + "\n")
    model_log.write("OVERALL SIGNIFICANCE RESULTS:\n")
    model_log.write(f"  Total patients: {total_patients}\n")
    model_log.write(f"  Patients with p < {args.significance_level}: {sig_patients}/{total_patients} ({sig_ratio * 100:.1f}%)\n")
    model_log.write(f"  SOP: {args.sop} minutes ({args.sop / 60.0:.2f} hours)\n")
    model_log.write("  FPR unit: false alarms/hour\n")
    model_log.write("  Random prediction probability: P = 1 - exp(-FPR × SOP)\n")
    model_log.write("  Patient-level p-value: p = P(X >= m), X ~ Binomial(M, P)\n")

    # ============================================================
    # Conclusion
    # ============================================================
    model_log.write("\n" + "=" * 90 + "\n")
    model_log.write("CONCLUSION:\n")

    if total_patients > 0 and sig_patients == total_patients:
        model_log.write(f"All patients show statistically significant superiority over random prediction at the {args.significance_level} significance level.\n")
    elif sig_patients > 0:
        model_log.write(f"{sig_patients}/{total_patients} patients show statistically significant superiority over random prediction at the {args.significance_level} significance level.\n")
    else:
        model_log.write(f"No patients show statistically significant superiority over random prediction at the {args.significance_level} significance level.\n")

    # ============================================================
    # Interpretation
    # ============================================================
    model_log.write("\n" + "=" * 90 + "\n")
    model_log.write("INTERPRETATION:\n")
    model_log.write(f"  SOP (Seizure Occurrence Period) = {args.sop} minutes ({args.sop / 60.0:.2f} hours)\n")
    model_log.write("  FPR is the false alarm rate measured in false alarms per hour.\n")
    model_log.write("  P = 1 - exp(-FPR × SOP) represents the probability of at least one random alarm occurring within one SOP.\n")
    model_log.write("  For each patient, M is the total number of seizures and m is the number of successfully predicted seizures.\n")
    model_log.write("  The binomial test calculates the probability of randomly predicting at least m out of M seizures.\n")
    model_log.write("  A p-value smaller than the predefined significance level indicates that the model performs significantly better than random prediction.\n")

    model_log.close()
