# CNN-LSTM-GPU: 基于深度学习的股票价格回归预测

[![Python](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15+-orange.svg)](https://www.tensorflow.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

基于 **CNN-LSTM-Attention** 混合深度学习模型，对 A 股 50 只股票的收盘价进行时序回归预测。支持 GPU 加速训练（混合精度 + tf.data 管道），配有贝叶斯超参数优化和 5 折交叉验证。

## 模型架构

```
Input (7 days × 9 features)
  ↓
Conv2D + PReLU + MaxPooling2D + Dropout       ← CNN 局部特征提取
  ↓
Reshape → LSTM(63) → LSTM(43) → LSTM(25)     ← 三层LSTM时序建模
  ↓
Attention Layer                                ← 自适应权重聚焦
  ↓
Dense(8) + PReLU → Dense(1)                   ← 回归输出
  ↓
第8天收盘价预测值
```

## 技术亮点

- **CNN-LSTM-Attention 架构** — CNN提取局部模式，LSTM捕捉长程时序依赖，Attention聚焦关键时间步
- **GPU 全链路加速** — 混合精度训练(mixed_float16)、tf.data预取管道、XLA编译、LossScaleOptimizer
- **贝叶斯超参数优化** — 自动搜索最优卷积核数、LSTM单元数、学习率等7个参数
- **小波去噪** — db4小波3层分解 + 一阶差分，消除噪声同时保留趋势特征
- **5-Fold交叉验证** — 稳健评估 + EarlyStopping + ReduceLROnPlateau + ModelCheckpoint
- **TensorBoard 可视化** — 实时监控训练loss曲线
- **50只A股覆盖** — 金融、消费、制造、医药多行业，一键批量训练

## 快速开始

### 环境要求

- Python 3.9+
- (可选) NVIDIA GPU + CUDA — CPU 也可运行，GPU 显著加速
- 推荐 WSL2 或 Linux

### 安装

```bash
git clone https://github.com/Zhouchengye-0914/Stock-Price-Prediction-Based-on-CNN-LSTM.git
cd CNN-LSTM-GPU
pip install -r requirements.txt
```

**GPU 用户** (WSL2):

```bash
pip install tensorflow[and-cuda]==2.18.0
```

### 一键运行

```bash
# 完整流水线（数据合并 → 清洗 → 训练 50 只股票）
python run_pipeline.py

# 只训练单只股票
python run_pipeline.py --stock 万科A
```

### 单独训练

```bash
python run_train.py                     # 全部股票
python run_train.py --stock 万科A       # 指定股票
python run_train.py --stock 万科A --epochs 100 --batch-size 128
```

### 超参数优化

```bash
python run_optimize.py --stock 爱旭股份
```

### 预测

```bash
# 使用内置演示数据预测
python run_predict.py --stock 万科A

# 使用自定义数据
python run_predict.py --stock 万科A --data /path/to/new_data.xlsx
```

## 目录结构

```
CNN-LSTM-GPU/
├── src/                    # 核心源码（模块化设计）
│   ├── config.py           # 全局配置中心
│   ├── gpu_config.py       # GPU检测与加速配置
│   ├── model.py            # CNN-LSTM-Attention模型
│   ├── attention.py        # 自定义Attention层
│   ├── data_merge.py       # 步骤1: 数据合并
│   ├── data_cleaning.py    # 步骤2: 数据清洗
│   ├── data_loader.py      # 预处理 + tf.data管道
│   ├── train.py            # K-Fold交叉验证训练
│   ├── predict.py          # 模型加载与推理
│   ├── optimize.py         # 贝叶斯超参数优化
│   └── utils.py            # 小波去噪/日志/字体
├── run_pipeline.py         # 完整流水线入口
├── run_train.py            # 训练入口
├── run_predict.py          # 预测入口
├── run_optimize.py         # 优化入口
├── data/                   # 数据集（含原始/清洗后）
├── outputs/                # 模型/结果/图表/日志
├── tests/                  # 单元测试
├── pyproject.toml          # 项目配置
└── requirements.txt        # 依赖清单
```

详细架构说明见 [PROJECT_ARCHITECTURE.md](PROJECT_ARCHITECTURE.md)。

## 数据格式

输入数据为 Excel 文件，每只股票包含以下 9 个特征列：

| 特征 | 类型 | 说明 |
|------|------|------|
| 开盘价 | float | 当日开盘价 |
| 收盘价 | float | 当日收盘价（**预测目标**） |
| 日内最高价 | float | 当日最高价 |
| 日内最低价 | float | 当日最低价 |
| 成交额 | float | 当日成交额 |
| 换手率 | float | 当日换手率(%) |
| 涨跌幅 | float | 当日涨跌幅(%) |
| 顺势指标CCI | float | CCI技术指标 |
| 布林带指标 | float | 布林带中轨 |

更多细节见 [data/READMEDATA.md](data/READMEDATA.md)。

## 评估指标

| 指标 | 说明 |
|------|------|
| RMSE | 均方根误差 |
| MAE | 平均绝对误差 |
| MAPE | 平均绝对百分比误差 |
| R² | 决定系数 |
| Direction Accuracy | 涨跌方向准确率 |

## 运行测试

```bash
pip install pytest
python -m pytest tests/ -v
```

## 免责声明

本项目仅用于学术研究和算法验证，模型预测结果**不构成任何投资建议**。历史数据不代表未来表现。

## License

MIT License — 详见 [LICENSE](LICENSE)。
