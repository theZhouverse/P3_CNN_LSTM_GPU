# CNN-LSTM-GPU 项目架构文档

## 1. 项目概述

本项目基于 **CNN-LSTM-Attention** 深度学习模型，对 A 股 50 只股票的**收盘价**进行时序回归预测。完整技术路线：

```
原始数据 → 指标拆分 → 按股票合并 → 数据清洗 → 一阶差分 → 小波去噪(db4)
→ MinMax归一化 → 滑动窗口(W=7) → CNN局部特征 → 三层LSTM时序建模
→ Attention权重聚焦 → Dense输出 → 反归一化+反差分 → 真实收盘价预测
```

### 与原始项目的改进对比

| 改进项 | 原始项目 | GPU重构后 |
|--------|---------|-----------|
| GPU加速 | CPU训练 | 混合精度(mixed_float16) + tf.data管道 + XLA编译 |
| 项目结构 | 7个散乱脚本 | 模块化 `src/` 包 + 入口脚本 |
| 路径管理 | 硬编码绝对路径 | `config.py` 集中配置，自动推断根目录 |
| 日志系统 | 无 | `logging` 双输出（控制台+文件） |
| 训练回调 | 无 | EarlyStopping + ReduceLROnPlateau + ModelCheckpoint + TensorBoard |
| 数据加载 | 逐文件读取 | `tf.data.Dataset` + `prefetch(AUTOTUNE)` |
| 序列化 | 无自定义层支持 | `@register_keras_serializable` 自定义Attention层 |
| 中文兼容 | 依赖Windows SimHei | WSL/Linux自动降级 |

---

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
│   ├── train.py                  # K-Fold交叉验证训练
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

```
 ┌──────────┐    ┌──────────────┐    ┌──────────┐    ┌───────────┐
 │ raw/*.xlsx│───→│indicators/*. │───→│merged/*. │───→│cleaned/*. │
 │ (3个文件) │    │xlsx (9个)    │    │xlsx(50个)│    │xlsx (50个)│
 └──────────┘    └──────────────┘    └──────────┘    └───────────┘
                                                           │
                                    ┌──────────────────────┘
                                    ▼
 ┌───────────┐    ┌───────────┐    ┌──────────────┐    ┌──────────────┐
 │ K-Fold CV │←───│ tf.data   │←───│ 滑动窗口(W=7)│←───│ 小波去噪+差分│
 │  训练评估  │    │ GPU管道   │    │ X:(N,7,9,1) │    │ + MinMax归一化│
 └───────────┘    └───────────┘    └──────────────┘    └──────────────┘
```

### 3.1 data_merge.py — 指标→股票合并

- **输入**: `data/indicators/` 目录下 9 个 Excel（按指标组织，行=日期，列=股票名）
- **输出**: `data/merged/` 目录下 50 个 Excel（每只股票一个文件，列=9个指标）
- **逻辑**: 遍历 9 个指标文件，对每只股票收集对应列，合并写入

### 3.2 data_cleaning.py — 数据清洗

| 处理步骤 | 方法 | 阈值/参数 |
|---------|------|----------|
| 缺失值 | 线性插值（基于日期索引） | - |
| 异常值(Z-Score) | 基于IQR的稳健Z-Score | 阈值=3 |
| 价格合理性 | 最低价≤最高价, 价格≥0 | - |
| CCI范围约束 | 限制在[-200, 200] | threshold=200 |
| 成交额/换手率 | 非负约束 | - |

### 3.3 data_loader.py — 预处理与数据管道

```
load_and_preprocess(file_path)
  ├── 1. 读取 cleaned_*.xlsx
  ├── 2. ffill/bfill 兜底填充
  ├── 3. df.diff() 一阶差分
  ├── 4. np.apply_along_axis(wavelet_denoising) 逐列小波去噪
  ├── 5. MinMaxScaler(0,1) 归一化
  ├── 6. 滑动窗口 WINDOW=7 → X(n,7,9,1), y(n,)
  └── 7. 返回 X_seq, y_seq, dates_seq, scaler, df

create_tf_dataset(X, y, batch_size, shuffle)
  ├── tf.data.Dataset.from_tensor_slices(X, y)
  ├── .shuffle(buffer_size)     # 乱序训练
  ├── .batch(batch_size)        # GPU批次
  └── .prefetch(AUTOTUNE)       # GPU预取，消除IO等待

inverse_transform_and_diff(pred, y, scaler, df, dates)
  ├── dummy矩阵反归一化
  └── 收盘价 = 前日收盘价 + 差分值
```

---

## 4. 模型架构

### 4.1 完整网络结构

```
┌─────────────────────────────────────────────────────────┐
│  Input: (batch, 7, 9, 1)                               │
├─────────────────────────────────────────────────────────┤
│  Conv2D(filters=9, kernel=(3,3), padding='same')       │
│  PReLU()                                                │
│  MaxPooling2D(pool=(1,1), strides=(1,1))               │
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
│    ├── Flatten + Softmax   → weights                    │
│    └── Dot(axes=[1,1])     → weighted_sum               │
├─────────────────────────────────────────────────────────┤
│  Flatten()                                              │
│  Dense(8) + PReLU()                                     │
│  Dense(1)                                               │
├─────────────────────────────────────────────────────────┤
│  Output: 第8天收盘价差分值                               │
└─────────────────────────────────────────────────────────┘
```

### 4.2 超参数（贝叶斯优化后）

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
| N_SPLITS | 5 | K-Fold折数 |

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

### 5.1 K-Fold 交叉验证（5折）

```
全量数据 → KFold(n_splits=5, shuffle=True)
  ├── Fold 0: train(80%) / test(20%)
  ├── Fold 1: train(80%) / test(20%)
  ├── Fold 2: train(80%) / test(20%)
  ├── Fold 3: train(80%) / test(20%)
  └── Fold 4: train(80%) / test(20%)
```

每折独立训练新模型，最终取 `val_loss` 最低的模型作为最佳模型。

### 5.2 回调机制

| 回调 | 参数 | 作用 |
|------|------|------|
| EarlyStopping | patience=10 | val_loss连续10轮不降则停止 |
| ReduceLROnPlateau | factor=0.5, patience=5 | 学习率衰减 |
| ModelCheckpoint | save_best_only=True | 每折保存最佳模型 |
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
| Direction Accuracy | accuracy(sign(Δy), sign(Δŷ)) | 涨跌方向准确率 |

---

## 6. GPU 加速策略

### 6.1 gpu_config.py — 三阶段加速

```
configure_gpu()
  ├── 1. 显存增长: set_memory_growth(gpu, True)
  │      → 按需分配，避免一次占满
  ├── 2. 混合精度: set_global_policy('mixed_float16')
  │      → 计算用float16加速，关键路径保持float32
  └── 3. XLA编译: @tf.function(jit_compile=True)
         → 图优化 + 算子融合

get_strategy()
  └── 多GPU时返回 MirroredStrategy()，否则默认策略
```

### 6.2 model.py — LossScaleOptimizer

混合精度训练时，梯度可能下溢到0。使用 `LossScaleOptimizer` 动态缩放loss，防止梯度消失：

```python
if tf.keras.mixed_precision.global_policy().name == 'mixed_float16':
    optimizer = tf.keras.mixed_precision.LossScaleOptimizer(Adam(lr))
```

### 6.3 data_loader.py — tf.data GPU管道

```python
ds = tf.data.Dataset.from_tensor_slices((X, y))
ds = ds.shuffle(buffer_size)  # CPU端乱序
ds = ds.batch(64)             # CPU端组batch
ds = ds.prefetch(AUTOTUNE)    # GPU异步预取下一batch
```

`prefetch` 使 GPU 在训练当前 batch 时，CPU 已准备好下一个 batch，消除数据等待。

---

## 7. 预测流程

### 7.1 单步预测（第8天收盘价）

```
predict_next_day(model, scaler, last_7_days_data, last_close_price)
  ├── 1. 提取FEATURES列 → MinMax归一化
  ├── 2. reshape → (1, 7, 9, 1)
  ├── 3. model.predict → 归一化差分值
  ├── 4. dummy矩阵反归一化 → 真实差分值
  └── 5. 收盘价 = last_close_price + 差分值
```

### 7.2 回测模式

`predict_from_dataframe(model, scaler, df)` — 对完整DataFrame逐日滑动窗口预测，输出所有天的预测值序列。

---

## 8. 贝叶斯超参数优化

基于 `bayesian-optimization` 库，对7个超参数进行自动搜索：

| 参数 | 搜索范围 | 优化结果 | 类型 |
|------|---------|---------|------|
| filters | [8, 32] | 9 | int |
| lstm_units_1 | [16, 64] | 63 | int |
| lstm_units_2 | [16, 64] | 43 | int |
| lstm_units_3 | [8, 32] | 25 | int |
| dropout_rate | [0.1, 0.3] | 0.28 | float |
| learning_rate | [1e-4, 1e-3] | 3.92e-4 | float |
| epochs | [30, 70] | 64 | int |

配置: init_points=5, n_iter=10（共15次采样），5-Fold CV 平均loss作为目标函数。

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
scikit-learn>=1.3.0  # 预处理/KFold/评估指标
scipy>=1.10.0        # 科学计算
PyWavelets>=1.4.0    # 小波变换(db4)
bayesian-optimization>=1.4.0  # 贝叶斯优化
matplotlib>=3.7.0    # 绑图
seaborn>=0.12.0      # 统计可视化
```
