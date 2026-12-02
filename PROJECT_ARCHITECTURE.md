# CNN-LSTM-GPU 项目架构文档

## 1. 项目概述

本项目基于 **CNN-LSTM-Attention** 深度学习模型，对 A 股 50 只股票的**收盘价**进行时序回归预测。

合并、清洗、训练、超参数搜索和推理都在本地运行。训练按交易日推进验证，预测复用训练时的输入窗口处理和模型包内的缩放器。

## 2. 目录结构

```
CNN-LSTM-GPU/
├── src/                          # 核心源码包
│   ├── __init__.py               # 包初始化
│   ├── config.py                 # 全局配置中心
│   ├── gpu_config.py             # GPU检测与混合精度配置
│   ├── model.py                  # CNN-LSTM-Attention模型定义
│   ├── attention.py              # 自定义Attention层
│   ├── data_merge.py             # 步骤1: 指标→股票数据合并
│   ├── data_cleaning.py          # 步骤2: 缺失值+异常值清洗
│   ├── data_loader.py            # 差分/去噪/归一化/窗口/tf.data管道
│   ├── train.py                  # 按时间推进的交叉验证
│   ├── predict.py                # 模型加载与推理预测
│   ├── optimize.py               # 贝叶斯超参数优化
│   └── utils.py                  # 小波去噪/日志/matplotlib配置
│
├── run_pipeline.py               # 完整流水线入口(merge→clean→train)
├── run_train.py                  # 训练入口(单只/全量)
├── run_predict.py                # 预测入口(新数据推理)
├── run_optimize.py               # 超参数优化入口
│
├── data/
│   ├── raw/                      # 原始数据源(*.xlsx)
│   ├── indicators/               # 按指标组织的9个文件(行=日期,列=股票)
│   ├── merged/                   # 合并后(每只股票一个文件,9个指标)
│   ├── cleaned/                  # 清洗后(缺失值插补+异常值处理)
│   └── READMEDATA.md             # 数据格式说明
│
├── outputs/
│   ├── models/                   # 训练好的模型(*.keras + scaler.pkl)
│   ├── results/                  # 评估结果Excel(指标+预测值)
│   ├── figures/                  # 预测图表(png)
│   └── logs/                     # 训练日志 + TensorBoard事件文件
│
├── tests/                        # 单元测试
│   ├── __init__.py
│   └── test_project.py           # 配置/Attention/GPU/工具函数测试
│
├── pyproject.toml                # 包元数据(PyPI标准)
├── requirements.txt              # 依赖清单
├── README.md                     # 项目说明
├── PROJECT_ARCHITECTURE.md       # 架构文档(本文件)
├── LICENSE                       # MIT许可证
└── .gitignore                    # Git忽略规则
```

---

## 3. 数据流水线详解

```mermaid
flowchart TD
    A["1. 手动运行 run_pipeline.py"] --> B["2. 自动按交易日合并 9 个指标"]
    I["本地数据 · indicators/*.xlsx"] --> B
    B --> M["本地数据 · merged/*.xlsx"]
    M --> C["3. 自动清洗 · 仅用历史记录填补特征"]
    C --> D["本地数据 · cleaned/*.xlsx"]
    D --> E["4. 自动构造差分窗口并按交易日分折"]
    E --> F["5. 自动逐折训练、验证和选择模型"]
    F --> G["6. 本地输出 · 模型包、验证表、图表"]
    H["手动运行 run_predict.py"] --> J["自动加载模型并预测下一个交易日"]
    G --> J
    D --> J
    classDef automatic fill:#e8f1ff
    classDef manual fill:#fff4d6
    classDef result fill:#eef2f5
    class A,H manual
    class B,C,E,F,J automatic
    class I,M,D,G result
```

### 3.1 data_merge.py — 指标→股票合并

- **输入**: `data/indicators/` 目录下 9 个 Excel（按指标组织，行=日期，列=股票名）
- **输出**: `data/merged/` 目录下 50 个 Excel（每只股票一个文件，列=9个指标）
- **逻辑**: 遍历 9 个指标文件，对每只股票收集对应列，合并写入

### 3.2 data_cleaning.py — 数据清洗

| 处理步骤 | 方法 | 参数 |
|---------|------|------|
| 缺失指标 | 用较早交易记录的有效值前向填充 | 保留有效观测收盘价 |
| 特征异常值 | 用此前最多 60 条记录计算稳健 Z-Score | 阈值为 3 |
| 价格合理性 | 检查价格为正值和最低价 ≤ 最高价 | 无效收盘价留空 |
| CCI、成交额、换手率 | 对照现有取值限制筛选后前向填充 | CCI 为 ±200，成交额和换手率非负 |

### 3.3 data_loader.py — 预处理与数据管道

1. `load_history` 读取并排序，仅用已经出现的值填充缺失的非目标指标，剔除无效收盘价和仍缺特征的行。
2. `make_feature_windows` 从 8 条交易记录得到 7 个日差分，在各自输入窗口内作对称延拓和 db4 去噪。从最后一条输入记录到目标日的实际价差作为训练标签。
3. `iter_time_series_folds` 用该折训练期内的原始差分拟合缩放器。该折训练和验证共用该缩放器，特征形状为 `(n, 7, 9, 1)`。
4. `create_tf_dataset` 打包批次并预取。模型输出还原为价差后，加上预测时已知的上一条交易记录收盘价。

---

## 4. 模型架构

### 4.1 完整网络结构

```
┌─────────────────────────────────────────────────────────┐
│  Input: (batch, 7, 9, 1)                               │
├─────────────────────────────────────────────────────────┤
│  Conv2D(filters=9, kernel=(3,3), padding='same')       │
│  PReLU()                                                │
│  Dropout(rate=0.28)                                     │
├─────────────────────────────────────────────────────────┤
│  Reshape → (batch, 7, 9*9=81)                          │
├─────────────────────────────────────────────────────────┤
│  LSTM(63, return_sequences=True)                       │
│  LSTM(43, return_sequences=True)                       │
│  LSTM(25, return_sequences=True)                        │
├─────────────────────────────────────────────────────────┤
│  AttentionLayer(units=None)                             │
│    ├── Dense(units, tanh)  → query                     │
│    ├── Dense(1)            → scores                     │
│    ├── Softmax over time   → weights                    │
│    └── Sum over time      → weighted_sum               │
├─────────────────────────────────────────────────────────┤
│  Dense(8) + PReLU()                                     │
│  Dense(1, dtype='float32')                              │
├─────────────────────────────────────────────────────────┤
│  Output: 下一交易日收盘价差分值                               │
└─────────────────────────────────────────────────────────┘
```

### 4.2 默认训练超参数

| 参数 | 值 | 说明 |
|------|-----|------|
| WINDOW | 7 | 滑动窗口天数 |
| CONV_FILTERS | 9 | Conv2D卷积核数 |
| KERNEL_SIZE | (3,3) | 卷积核尺寸 |
| LSTM_UNITS | [63, 43, 25] | 三层LSTM单元数 |
| DROPOUT_RATE | 0.280005452 | Dropout比例 |
| DENSE_UNITS | 8 | 全连接隐藏单元 |
| LEARNING_RATE | 0.000392053 | Adam学习率 |
| BATCH_SIZE | 64 | GPU批大小 |
| EPOCHS | 64 | 训练轮数 |
| N_SPLITS | 5 | 时序验证折数 |

### 4.3 AttentionLayer 序列化设计

```python
@keras.saving.register_keras_serializable(package='CNN_LSTM_GPU')
class AttentionLayer(Layer):
    def __init__(self, units=None, **kwargs):
        # units=None → 自动取 input_shape[-1]
    
    def build(self, input_shape):
        self.dense_query = Dense(units, activation='tanh', name='attn_query')
        self.dense_score = Dense(1, name='attn_score')
        # 手动 build 子层 + super().build(input_shape)
    
    def get_config(self):
        # 返回 {'units': self.units}，确保序列化/反序列化
    
    def compute_output_shape(self, input_shape):
        return (batch, features)  # 加权求和后降维
```

**关键设计决策**: 子层命名 `attn_query`/`attn_score` 避免与主模型 Dense 层冲突；调用 `super().build(input_shape)` 确保 `_build_input_shape` 被设置。

---

## 5. 训练流程

### 5.1 时序交叉验证（5 折）

```mermaid
flowchart TD
    A["1. 本地交易记录和有标签窗口"] --> B["2. 自动划分 · 扩展历史训练期，随后一段为验证期"]
    B --> C["3. 自动拟合 · 训练期差分的缩放器"]
    C --> D["4. 自动训练 · 用随后验证期损失选择训练轮次"]
    D --> E["5. 自动评估 · 只预测本折验证日期，和观测价格比较"]
    E --> F["6. 本地结果 · 各折验证值和最低价格 RMSE 的模型包"]
    E -.-> G["断点一 · 当前未划出独立数据评估最终选中模型"]
    classDef automatic fill:#e8f1ff
    classDef missing fill:#ffe7e7
    classDef result fill:#eef2f5
    class B,C,D,E automatic
    class G missing
    class A,F result
```

后续验证日可以使用在当日预测之前已经观测到的交易记录。历史清洗文件曾使用全样本统计和双向插值。要验证新的清洗流程，应使用新流程从合并数据重新清洗。

### 5.2 回调机制

| 回调 | 参数 | 作用 |
|------|------|------|
| EarlyStopping | patience=10 | val_loss连续10轮不降则停止 |
| ReduceLROnPlateau | factor=0.5, patience=5 | 学习率衰减 |
| 保存模型 | 按折保存 | 训练结束后写入所选轮次的权重和配套缩放器 |
| TensorBoard | histogram_freq=0 | 记录训练曲线 |
| TerminateOnNaN | - | NaN时终止训练 |

### 5.3 评估指标

| 指标 | 公式 | 说明 |
|------|------|------|
| MSE | mean((y-ŷ)²) | 均方误差 |
| MAE | mean(|y-ŷ|) | 平均绝对误差 |
| RMSE | sqrt(MSE) | 均方根误差 |
| MAPE | 100*mean(|(y-ŷ)/y|) | 平均绝对百分比误差 |
| R² | 1 - SSres/SStot | 决定系数 |
| Direction Accuracy | accuracy(sign(y − 上一日收盘价), sign(ŷ − 上一日收盘价)) | 涨跌方向准确率 |

---

## 6. GPU 加速策略

### 6.1 gpu_config.py — 设备和混合精度

`configure_gpu()` 检测 TensorFlow 可用设备。GPU 模式按需分配显存，在支持的设备（计算能力至少 7.0）上启用 `mixed_float16`。训练从 `tf.data` 预取批次，回归输出保持 `float32`。Keras 使用动态损失缩放，当前编译显式关闭 XLA。

## 7. 预测流程

### 7.1 下一个交易日

新模型从模型包读取对应的缩放器。输入是最近至少 8 条原始价格和指标记录。模型对最后一个已知窗口输出归一化价差，反变换后加上最后一条实际收盘价。旧模型包使用独立的 `scaler.pkl`，并兼容旧版 7 行输入。

### 7.2 历史批量预测

`predict_from_dataframe` 一次构造历史窗口，再调用一次 Keras 批处理接口。已训练模型被复用到传入的所有历史日期。需要训练期和验证期按时间隔离的评估时，使用训练生成的 `Predictions` 工作表。

---

## 8. 贝叶斯超参数优化

基于 `bayesian-optimization` 库，对7个超参数进行自动搜索：

| 参数 | 搜索范围 | 当前默认值 | 类型 |
|------|---------|---------|------|
| filters | [8, 32] | 9 | int |
| lstm_units_1 | [16, 64] | 63 | int |
| lstm_units_2 | [16, 64] | 43 | int |
| lstm_units_3 | [8, 32] | 25 | int |
| dropout_rate | [0.1, 0.3] | 0.28 | float |
| learning_rate | [1e-4, 1e-3] | 3.92e-4 | float |
| epochs | [30, 70] | 64 | int |

默认搜索 15 次（5 次初始采样、10 次贝叶斯迭代）。候选参数复用同一套时序折，以各折原始价格尺度下的平均 RMSE 为目标。搜索只输出最优参数。

---

## 9. 配置管理

所有可调参数集中在 [src/config.py](src/config.py)，使用模块级常量：

- **路径配置**: ROOT_DIR自动推断，DATA_DIR/OUTPUTS_DIR一级子目录
- **数据配置**: FEATURES(9个指标), TARGET_COL(收盘价), STOCK_NAMES(50只)
- **模型配置**: WINDOW, CONV_FILTERS, LSTM_UNITS, DROPOUT_RATE, LEARNING_RATE等
- **训练配置**: BATCH_SIZE, EPOCHS, N_SPLITS, 回调参数
- **小波配置**: WAVELET='db4', LEVEL=3, THRESHOLD_FACTOR=0.4
- **优化配置**: BO_INIT_POINTS, BO_N_ITER, BO_PBOUNDS

修改 `config.py` 即可全局生效，无需逐一修改各模块。

---

## 10. 入口脚本说明

| 脚本 | 用途 | 关键参数 |
|------|------|---------|
| `run_pipeline.py` | 完整流水线 | `--skip-merge`, `--skip-cleaning`, `--stock` |
| `run_train.py` | 单独训练 | `--stock`, `--epochs`, `--batch-size` |
| `run_predict.py` | 模型推理 | `--stock`(必填), `--data` |
| `run_optimize.py` | 超参数优化 | `--stock`(默认:爱旭股份) |

---

## 11. 依赖清单

```
tensorflow>=2.15.0   # 深度学习框架(GPU)
numpy>=1.24.0        # 数值计算
pandas>=2.0.0        # 数据处理
openpyxl>=3.1.0      # Excel读写
scikit-learn>=1.3.0  # 预处理/时序分折/评估指标
scipy>=1.10.0        # 科学计算
PyWavelets>=1.4.0    # 小波变换(db4)
bayesian-optimization>=1.4.0  # 贝叶斯优化
matplotlib>=3.7.0    # 绑图
seaborn>=0.12.0      # 统计可视化
```
