# CNN-LSTM-GPU: 基于深度学习的股票价格回归预测

[![Python](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15+-orange.svg)](https://www.tensorflow.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

基于 **CNN-LSTM-Attention** 混合深度学习模型，对 A 股 50 只股票的收盘价进行时序回归预测。支持 GPU 混合精度和 tf.data 预取，配有贝叶斯超参数优化和 5 折按时间推进的验证。

## 模型架构

```
Input (7 daily differences × 9 features, from 8 observations)
  ↓
Conv2D + PReLU + Dropout                      ← CNN 局部特征提取
  ↓
Reshape → LSTM(63) → LSTM(43) → LSTM(25)     ← 三层LSTM时序建模
  ↓
Attention Layer                                ← 自适应权重聚焦
  ↓
Dense(8) + PReLU → Dense(1)                   ← 回归输出
  ↓
下一个交易日收盘价预测值
```

## 技术亮点

- **CNN-LSTM-Attention 架构** — CNN提取局部模式，LSTM捕捉长程时序依赖，Attention聚焦关键时间步
- **GPU 训练** — 在支持的 GPU 上使用混合精度和损失缩放，tf.data 预取批次
- **贝叶斯超参数优化** — 自动搜索最优卷积核数、LSTM单元数、学习率等7个参数
- **小波去噪** — 仅对预测时已经可见的差分输入窗口应用 db4，目标使用实际收盘价差
- **时序交叉验证** — 每折只用较早交易日拟合归一化器和模型，在随后一段交易日验证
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

# 已有该股票合并表时，只重新清洗和训练这一只
python run_pipeline.py --skip-merge --stock 万科A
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
# 新模型默认读取该股票的清洗后数据，旧模型仍支持内置演示数据
python run_predict.py --stock 万科A

# 使用自定义数据
python run_predict.py --stock 万科A --data /path/to/new_data.xlsx
```

新模型需要最近至少 8 条有效交易记录，含下列 9 个原始指标。提供 `日期` 列时按日期排序，否则按文件顺序处理。新模型包自带训练时对应的归一化器。已有模型仍可加载，沿用原先的 7 行输入方式。重新训练后使用新的输入规则。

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
│   ├── train.py            # 扩展训练集的时序交叉验证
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

`Predictions` 工作表按折列出验证交易日，以当日观测收盘价计分，方向从上一条交易记录的收盘价起算。各折分数用于选择模型，属于验证结果。如果继续使用以前生成的 `data/cleaned` 表格，其历史插值和异常值处理仍会影响这些结果。可用 `run_pipeline.py --skip-merge --stock 万科A` 从现有合并表重新清洗后训练。

## 运行测试

```bash
pip install pytest
python -m pytest tests/ -v
```

## 免责声明

本项目仅用于学术研究和算法验证，模型预测结果**不构成任何投资建议**。历史数据不代表未来表现。

## License

MIT License — 详见 [LICENSE](LICENSE)。
