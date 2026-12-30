<div align="center">

# GDM & AW-GCN

**Epileptic seizure prediction via adaptive weighting graph convolutional network with generalized diffusion-based data augmentation**

Yiqin Fang · Qiulei Dong

*Biomedical Signal Processing and Control*, Vol. 134, 112143, 2027

[![Paper](https://img.shields.io/badge/Paper-ScienceDirect-orange)](https://doi.org/10.1016/j.bspc.2026.112143)
[![Code](https://img.shields.io/badge/Code-PyTorch-EE4C2C)](https://github.com/HotpotRSC/BSPC-GDM-AW-GCN)
[![Dataset](https://img.shields.io/badge/Dataset-CHB--MIT-2879BC)](https://physionet.org/content/chbmit/1.0.0/)

</div>

本仓库提供基于广义扩散模型（GDM）和自适应加权图卷积网络（AW-GCN）的脑电癫痫发作预测代码。

癫痫发作前期的脑电记录通常远少于发作间期。为缓解这一类别不平衡问题，GDM 使用指数幂分布替代传统扩散模型中的高斯分布，通过形状参数 `p` 刻画发作前期脑电中的超高斯和亚高斯成分，并生成新的发作前期样本。

AW-GCN 首先提取各脑电通道的特征，再以通道特征为节点，通过自适应加权矩阵确定边权，最后利用图卷积聚合通道间的信息，判别发作前期和发作间期。

## 论文结果

论文将发作预测间隔（SPH）设为 5 分钟，发作发生期（SOP）设为 60 分钟。下表为论文报告的结果。

| 交叉验证方式 | 数据集 | AUC | FPR（次/小时） | SN |
| --- | --- | ---: | ---: | ---: |
| 留一发作（LOSOCV） | CHB-MIT | 0.943 | 0.018 | 99.25% |
| 留一发作（LOSOCV） | Kaggle | 0.910 | 0.043 | 96.67% |
| 留一患者（LOPOCV） | CHB-MIT | 0.753 | 0.272 | 81.69% |

当前公开版本提供 **CHB-MIT 留一发作交叉验证** 的训练、生成与测试流程。下文以 `chb02` 为例，每折训练 1 轮，用于检查流程。Kaggle 配置仅供参考，仓库暂未提供完整的留一患者实验入口。

## 环境安装

```bash
git clone https://github.com/HotpotRSC/BSPC-GDM-AW-GCN.git
cd BSPC-GDM-AW-GCN
conda create -n gdm-awgcn python=3.14 -y
conda activate gdm-awgcn
python -m pip install -r requirements.txt
```

本地验证环境为 Python 3.14、PyTorch 2.13.0+cu130、PyTorch Geometric 2.8.0.post1 和 NVIDIA RTX 5060。使用 GPU 时，请根据本机环境选择适配的 [PyTorch 安装命令](https://pytorch.org/get-started/locally/)。下列命令均在仓库根目录执行。

## 数据准备

原始脑电数据可从 [PhysioNet 的 CHB-MIT 页面](https://physionet.org/content/chbmit/1.0.0/) 获取。仓库不包含患者数据、原始数据预处理脚本或预训练权重。请自行准备分窗后的 EEG 和对应的连接矩阵，按患者和发作编号存放。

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

各发作目录结构相同。默认设置见 [database_chbmit.json](config/database_chbmit.json)。

| 输入 | 数组形状 | 说明 |
| --- | --- | --- |
| EEG | `(N, 18, 15360)` | 18 个通道，每窗 60 秒，采样率 256 Hz |
| 连接矩阵 | `(N, 324)` | 每窗对应一张 18 × 18 的图，按行展开，顺序与 EEG 窗口一致 |

发作间期和发作前期的滑窗步长分别为 30 秒和 10 秒。各折应使用相同的通道排列。测试时应独立于真实标签构图，按类别汇总后再分配连接矩阵可能泄露标签。计算事件级指标时还需保留时间顺序，打乱的窗口无法反映连续报警过程。

## 训练与数据增强

以留出 `seizure-1` 为例，GDM 只读取 `seizure-2` 和 `seizure-3` 的真实发作前期窗口。生成数据只加入这一折的 AW-GCN 训练集。分类器按固定轮次保存，留出发作不参与权重选择。默认遍历全部发作，训练和生成时可用 `--seizure_idx seizure-1` 指定单折。

### 1. 训练 GDM

```bash
python train/train_gdm_losocv.py --patient_idx chb02 --epochs 1 --batch_size 4 --distribution_p 1.5 --save_path runs/chb02_check/gdm
```

示例使用 `p=1.5` 和 2,000 个扩散时间步。其余参数见 [params_gdm.json](config/params_gdm.json)。

### 2. 生成发作前期样本

```bash
python generate/generate_gdm_losocv.py --patient_idx chb02 --augment_num 2 --checkpoints_save_path runs/chb02_check/gdm --output_path runs/chb02_check/generated
```

脚本加载各折的 GDM 权重，优先使用指数移动平均（EMA）参数。每折生成两个窗口，并保存对应的连接矩阵和记录训练发作编号的 JSON 文件。

### 3. 训练 AW-GCN

```bash
python train/train_awgcn_losocv.py --patient_idx chb02 --epochs 1 --batch_size 8 --bf16 --augment gdm --augment_path runs/chb02_check/generated --model_path runs/chb02_check/models --model_logs runs/chb02_check/log
```

分类器配置见 [params_awgcn.json](config/params_awgcn.json)。在默认的 50% 发作间期窗口重叠设置下，加载器会排除与留出集共享完整半窗的训练样本。若硬件不支持 BF16，请移除 `--bf16`。如需无增强对照实验，可省略 `--augment` 和 `--augment_path`，另设模型和日志目录。

## 测试

```bash
python test/test_awgcn_chbmit_losocv.py --patient_idx chb02 --batch_size 8 --model_path runs/chb02_check/models --model_logs runs/chb02_check/log
```

测试脚本为每折加载最近保存的分类器，仅评估真实窗口。逐折与患者级结果保存在 `runs/chb02_check/log/awgcn/chbmit/test/`。建议为不同实验设置独立的输出目录，以免混用权重或覆盖生成数据。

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

感谢 CHB-MIT 数据集的贡献者及 PhysioNet 提供数据访问服务，感谢 [PyTorch Geometric](https://github.com/pyg-team/pytorch_geometric) 和 [MNE-Connectivity](https://github.com/mne-tools/mne-connectivity) 社区提供开源工具。
