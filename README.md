 <div align="center">

# 🧠 GDM & AW-GCN

### Epileptic Seizure Prediction via Adaptive Weighting Graph Convolutional Network with Generalized Diffusion-Based Data Augmentation

**Yiqin Fang · Qiulei Dong**

*Biomedical Signal Processing and Control*, Volume 134, Article 112143, 2027

[![Paper](https://img.shields.io/badge/Paper-ScienceDirect-orange?style=for-the-badge)](https://doi.org/10.1016/j.bspc.2026.112143)
[![Code](https://img.shields.io/badge/Code-PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://github.com/HotpotRSC/BSPC-GDM-AW-GCN)
[![CHB-MIT](https://img.shields.io/badge/Dataset-CHB--MIT-2879BC?style=for-the-badge)](https://physionet.org/content/chbmit/1.0.0/)
[![Kaggle](https://img.shields.io/badge/Dataset-Kaggle-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)](https://www.kaggle.com/competitions/seizure-prediction/data)

</div>

---

## 📖 Overview

This repository provides the implementation of **Generalized Diffusion Model (GDM)** and **Adaptive Weighting Graph Convolutional Network (AW-GCN)** for EEG-based epileptic seizure prediction.

## 📝 Abstract

Recently, EEG-based seizure prediction has attracted increasing attention. However, existing methods often suffer from severe data imbalance, as preictal data are much less abundant than interictal data. Moreover, many methods neglect the topological relationships among EEG channels, which are important for distinguishing preictal from interictal signals.

To address these challenges, we first propose a **Generalized Diffusion Model (GDM)** for data augmentation, which replaces the Gaussian distribution in conventional diffusion models with an exponential power distribution to capture both super-Gaussian and sub-Gaussian characteristics in preictal EEG data.

We further propose an **Adaptive Weighting Graph Convolutional Network (AW-GCN)** for seizure prediction, consisting of three modules: an initial feature extraction module, an adaptive weighting graph construction module, and a graph convolutional module. Specifically, the first module extracts features from the input EEG data. Using these features as graph vertices, the second module constructs a graph with edge weights assigned by an adaptive weighting matrix. The third module further refines the graph features for seizure prediction. Through adaptive graph construction, AW-GCN effectively captures and exploits the topological relationships among EEG channels.

In our experiments, the seizure prediction horizon and seizure occurrence period are set to 5 min and 60 min, respectively. Under the **leave-one-seizure-out cross-validation (LOSOCV)** setting, our method achieves an AUC of **0.943**, an FPR of **0.018/h**, and a sensitivity (SN) of **99.25%** on the CHB-MIT dataset (99 seizures from 19 patients), and an AUC of **0.910**, an FPR of **0.043/h**, and an SN of **96.67%** on the Kaggle dataset (45 seizures from 5 patients). Under the **leave-one-patient-out cross-validation (LOPOCV)** setting, our method achieves an AUC of **0.753**, an FPR of **0.272/h**, and an SN of **81.69%** on the CHB-MIT dataset.

## ⭐ Key Components

| Component | Description |
|:---|:---|
| **GDM** | Generalized diffusion-based EEG data augmentation using an exponential power distribution. |
| **AW-GCN** | Adaptive graph construction and graph convolution for modeling inter-channel relationships. |
| **LOSOCV** | Leave-One-Seizure-Out Cross-Validation for evaluating seizure prediction performance. |
| **LOPOCV** | Leave-One-Patient-Out Cross-Validation for evaluating cross-patient generalization. |

## 📑 Table of Contents

- [Overview](#-overview)
- [Abstract](#-abstract)
- [Key Components](#-key-components)
- [Installation](#-installation)
- [Dataset Preparation](#-dataset-preparation)
- [Training and Data Augmentation](#-training-and-data-augmentation)
- [Testing](#-testing)
- [Unit Testing](#-unit-testing)
- [Citation](#-citation)
- [Acknowledgements](#-acknowledgements)

---

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/HotpotRSC/BSPC-GDM-AW-GCN.git
cd BSPC-GDM-AW-GCN
```

Create and activate the Conda environment:

```bash
conda create -n gdm-awgcn python=3.14 -y
conda activate gdm-awgcn
```

Install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

## 📂 Dataset Preparation

### 1. Dataset Sources

The primary dataset used in this project is the **CHB-MIT Scalp EEG Database**.

The following publicly available resources can be used to obtain EEG datasets for seizure prediction research.

| Dataset | Source | Description |
|:---|:---|:---|
| CHB-MIT Scalp EEG Database | [PhysioNet](https://physionet.org/content/chbmit/1.0.0/) | The primary dataset used in this project, containing scalp EEG recordings from patients with epilepsy. |
| American Epilepsy Society Seizure Prediction Challenge | [Kaggle](https://www.kaggle.com/competitions/seizure-prediction/data) | A seizure prediction competition dataset containing intracranial EEG recordings. |

### 2. Dataset Directory Structure

The preprocessed CHB-MIT dataset is organized as follows:

```text
database/chb-mit-scale-eeg-database/chb02/
├── seizure-1/
│   ├── interictal/
│   │   ├── interictal_chunks_60s_30s.npy
│   │   └── interictal_chunks_60s_30s_allwithnoise0.00_connectivity.npy
│   └── preictal/
│       ├── preictal_chunks_60s_10s.npy
│       └── preictal_chunks_60s_10s_allwithnoise0.00_connectivity.npy
├── seizure-2/
└── seizure-3/
```

The same directory structure is used for each seizure.

The default dataset configuration is provided in:

```text
config/database_chbmit.json
```

### 3. Data Format

The preprocessed data are stored in NumPy (`.npy`) format.

| Input | Shape | Description |
|:---|:---|:---|
| EEG signals | `(N, 18, 15360)` | 18 EEG channels, 60-second windows, and a sampling rate of 256 Hz. |
| Connectivity matrices | `(N, 324)` | Flattened 18 × 18 connectivity matrix for each EEG window. |

Here, `N` denotes the number of EEG samples.


## 🚀 Training and Data Augmentation

We use patient `chb02` and hold out `seizure-1` as an example to illustrate the training and evaluation procedure.

Under the Leave-One-Seizure-Out Cross-Validation (LOSOCV) setting, GDM is trained using the real preictal samples from `seizure-2` and `seizure-3`. The generated preictal samples are then incorporated exclusively into the AW-GCN training set of the corresponding fold.

This strategy ensures that generated samples are derived only from the training seizures, preventing information leakage from the held-out test seizure.

### 1. Train GDM

```bash
python train/train_gdm_losocv.py \
    --patient_idx chb02 \
    --epochs 500 \
    --batch_size 128 \
    --auto_set_p \
    --save_path runs/chb02_check/gdm
```

The `--auto_set_p` option enables automatic estimation of the shape parameter.

Specifically, maximum likelihood estimation (MLE) is applied to the current training data to determine the optimal shape parameter `p` of the exponential power distribution. Alternatively, the parameter can be specified manually.

### 2. Generate Preictal Samples

```bash
python generate/generate_gdm_losocv.py \
    --patient_idx chb02 \
    --augment_num 200 \
    --checkpoints_save_path runs/chb02_check/gdm \
    --output_path runs/chb02_check/generated
```

The script loads the corresponding GDM checkpoints for each cross-validation fold, prioritizing the Exponential Moving Average (EMA) parameters when available.

For each fold, 200 synthetic preictal samples are generated to augment the training data. The corresponding connectivity matrices and JSON files recording the source training seizure IDs are also saved.

### 3. Train AW-GCN

```bash
python train/train_awgcn_losocv.py \
    --patient_idx chb02 \
    --epochs 50 \
    --batch_size 32 \
    --augment gdm \
    --augment_path runs/chb02_check/generated \
    --model_path runs/chb02_check/models \
    --model_logs runs/chb02_check/log
```

The AW-GCN model is trained using the original EEG samples together with the generated preictal samples.

## 🧪 Testing

Run the following command to evaluate the trained AW-GCN model:

```bash
python test/test_awgcn_chbmit_losocv.py \
    --patient_idx chb02 \
    --batch_size 32 \
    --model_path runs/chb02_check/models \
    --model_logs runs/chb02_check/log
```

**Evaluation is performed exclusively on real EEG data.** Synthetic samples are used only during training and are excluded from the test set.

The fold-level and patient-level evaluation results are saved in:

```text
runs/chb02_check/log/awgcn/chbmit/test/
```

## 🔍 Unit Testing

Unit tests can be executed without downloading the EEG dataset.

```bash
python -m unittest discover -s test -v
```

## 📚 Citation

If you find this work useful in your research, please consider citing our paper:

```bibtex
@article{FANG2027112143,
  title   = {Epileptic seizure prediction via adaptive weighting graph convolutional network with generalized diffusion-based data augmentation},
  author  = {Yiqin Fang and Qiulei Dong},
  journal = {Biomedical Signal Processing and Control},
  volume  = {134},
  pages   = {112143},
  year    = {2027},
  doi     = {10.1016/j.bspc.2026.112143},
  url     = {https://www.sciencedirect.com/science/article/pii/S1746809426027011}
}
```

## 🙏 Acknowledgements

We sincerely thank the contributors of the **CHB-MIT Scalp EEG Database** and **PhysioNet** for making the EEG recordings publicly accessible.

We also acknowledge **Kaggle** for providing access to public EEG datasets and the open-source communities behind [PyTorch Geometric](https://github.com/pyg-team/pytorch_geometric) and [MNE-Connectivity](https://github.com/mne-tools/mne-connectivity) for their valuable tools and resources.

---

<div align="center">

**GDM & AW-GCN**

*Advancing EEG-based epileptic seizure prediction through generative modeling and graph learning.*

</div>
