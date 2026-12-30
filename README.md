 <div align="center">

# GDM & AW-GCN

**Epileptic seizure prediction via adaptive weighting graph convolutional network with generalized diffusion-based data augmentation**

Yiqin Fang · Qiulei Dong

*Biomedical Signal Processing and Control*, Vol. 134, 112143, 2027

[![Paper](https://img.shields.io/badge/Paper-ScienceDirect-orange)](https://doi.org/10.1016/j.bspc.2026.112143)
[![Code](https://img.shields.io/badge/Code-PyTorch-EE4C2C)](https://github.com/HotpotRSC/BSPC-GDM-AW-GCN)
[![Dataset](https://img.shields.io/badge/Dataset-CHB--MIT-2879BC)](https://physionet.org/content/chbmit/1.0.0/)
[![Kaggle](https://img.shields.io/badge/Dataset-Kaggle-20BEFF)](https://www.kaggle.com/competitions/seizure-prediction/data?utm_source=chatgpt.com)

</div>

本仓库提供基于广义扩散模型（Generalized Diffusion Model, GDM）和自适应加权图卷积网络（Adaptive Weighting Graph Convolutional Network, AW-GCN）的脑电癫痫发作预测代码。

癫痫发作前期的脑电记录通常远少于发作间期。为缓解这一类别不平衡问题，GDM 使用指数幂分布替代传统扩散模型中的高斯分布，通过形状参数 `p` 刻画发作前期脑电中的超高斯和亚高斯成分，并生成新的发作前期样本。

AW-GCN 首先提取各脑电通道的特征，再以通道特征为节点，通过自适应加权矩阵确定边权，最后利用图卷积聚合通道间的信息，判别发作前期和发作间期。

## 环境安装

```bash
git clone https://github.com/HotpotRSC/BSPC-GDM-AW-GCN.git
cd BSPC-GDM-AW-GCN

conda create -n gdm-awgcn python=3.14 -y
conda activate gdm-awgcn

python -m pip install -r requirements.txt
```

## 数据准备

### 1. 数据集下载

本项目主要使用 CHB-MIT Scalp EEG Database 进行实验。提供以下两种数据获取渠道：

| 数据来源 | 下载链接                                                                                                                                                 | 说明 |
|---|------------------------------------------------------------------------------------------------------------------------------------------------------|---|
| PhysioNet | [CHB-MIT Scalp EEG Database](https://physionet.org/content/chbmit/1.0.0/)                                                                            | 原始数据官方发布平台 |
| Kaggle | [American Epilepsy Society Seizure Prediction Challenge Dataset](https://www.kaggle.com/competitions/seizure-prediction/data?utm_source=chatgpt.com) | Kaggle 上的美国癫痫学会发作预测竞赛数据 |


### 2. 数据目录结构

本项目预处理后的数据目录结构如下：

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

各发作目录结构相同。默认设置见 `config/database_chbmit.json`。

| 输入 | 数组形状 | 说明 |
|---|---|---|
| EEG 信号 | `(N, 18, 15360)` | 18 个通道，每窗 60 秒，采样率 256 Hz |
| 连接矩阵 | `(N, 324)` | 每窗对应一个 18 × 18 的矩阵 |

其中，`N` 表示样本数量。上述数据结构为本项目预处理后的标准输入格式。

## 训练与数据增强

以留出 `chb02` 患者的 `seizure-1` 为例，GDM 在 `seizure-2` 和 `seizure-3` 的真实发作前期数据上进行训练。生成的发作前期数据只加入对应训练-测试折的 AW-GCN 训练集中，保证训练过程中无数据泄露。

### 1. 训练 GDM

```bash
python train/train_gdm_losocv.py \
    --patient_idx chb02 \
    --epochs 500 \
    --batch_size 128 \
    --auto_set_p \
    --save_path runs/chb02_check/gdm
```

通过 `--auto_set_p` 启用形状参数自动估计，基于当前训练集，采用最大似然估计确定最佳的指数幂分布形状参数 `p`（也可手动设置形状参数）。

### 2. 生成发作前期样本

```bash
python generate/generate_gdm_losocv.py \
    --patient_idx chb02 \
    --augment_num 200 \
    --checkpoints_save_path runs/chb02_check/gdm \
    --output_path runs/chb02_check/generated
```

加载各折的 GDM 权重，每折生成 200 个发作前期样本，用于增强前期数据，参与AW-GCN的训练。

### 3. 训练 AW-GCN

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

## 测试

```bash
python test/test_awgcn_chbmit_losocv.py \
    --patient_idx chb02 \
    --batch_size 32 \
    --model_path runs/chb02_check/models \
    --model_logs runs/chb02_check/log
```

仅评估真实数据（生成数据不参与测试）。逐折与患者级结果保存在：

```text
runs/chb02_check/log/awgcn/chbmit/test/
```

## 单元测试

无需下载脑电数据即可运行单元测试。

```bash
python -m unittest discover -s test -v
```

## 引用

如果本项目对你的研究有所帮助，欢迎引用我们的论文。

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

## 致谢

感谢 CHB-MIT 数据集的贡献者及 PhysioNet 提供数据访问服务，感谢 [Kaggle](https://www.kaggle.com/) 提供数据集共享平台，以及 [PyTorch Geometric](https://github.com/pyg-team/pytorch_geometric) 和 [MNE-Connectivity](https://github.com/mne-tools/mne-connectivity) 社区提供开源工具。
