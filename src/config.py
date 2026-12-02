"""
全局配置 — 集中管理所有路径、超参数和模型参数
"""

import os

# ========================================
# 项目根目录（自动推断）
# ========================================
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ========================================
# 数据路径
# ========================================
DATA_DIR = os.path.join(ROOT_DIR, 'data')
RAW_DIR = os.path.join(DATA_DIR, 'raw')
INDICATORS_DIR = os.path.join(DATA_DIR, 'indicators')
MERGED_DIR = os.path.join(DATA_DIR, 'merged')
CLEANED_DIR = os.path.join(DATA_DIR, 'cleaned')

# ========================================
# 输出路径
# ========================================
OUTPUTS_DIR = os.path.join(ROOT_DIR, 'outputs')
MODEL_DIR = os.path.join(OUTPUTS_DIR, 'models')
SCALER_ARCHIVE_MEMBER = 'preprocessing/scaler.pkl'
RESULTS_DIR = os.path.join(OUTPUTS_DIR, 'results')
FIGURES_DIR = os.path.join(OUTPUTS_DIR, 'figures')
LOGS_DIR = os.path.join(OUTPUTS_DIR, 'logs')

# ========================================
# 数据特征配置
# ========================================
FEATURES = [
    "开盘价", "收盘价", "日内最高价", "日内最低价",
    "成交额", "换手率", "涨跌幅", "顺势指标CCI", "布林带指标"
]
TARGET_COL = "收盘价"
TARGET_IDX = 1  # 收盘价在 FEATURES 中的列索引

# ========================================
# 50只股票列表
# ========================================
STOCK_NAMES = [
    '万科A', '平安银行', '福耀玻璃', '青岛啤酒', '川投能源', '海尔智家', '云南白药', '新奥股份',
    '山西汾酒', '海通证券', '宝信软件', '上海医药', '泸州老窖', '东方电气', '国投电力', '伊利股份',
    '航发动力', '藏格矿业', '爱旭股份', '华域汽车', '徐工机械', '闻泰科技', '古井贡酒', '中航沈飞',
    '中油资本', '格力电器', '长春高新', '国电电力', '中信特钢', '国投资本', '北新建材', '长安汽车',
    '广发证券', '一汽解放', '特变电工', '同仁堂', '中航西飞', '振华科技', '盐湖股份', '北方稀土',
    '重庆啤酒', '中国东航', '中兴通讯', '上汽集团', '上海机场', '新希望', '云铝股份', '五粮液',
    '中国船舶', '天坛生物'
]

# ========================================
# 模型超参数（贝叶斯优化后的最优值）
# ========================================
WINDOW = 7                          # 滑动窗口（天数）
CONV_FILTERS = 9                    # Conv2D 卷积核数
KERNEL_SIZE = (3, 3)                # 卷积核尺寸
LSTM_UNITS = [63, 43, 25]           # 三层 LSTM 单元数
DROPOUT_RATE = 0.280005452          # Dropout 比例
DENSE_UNITS = 8                     # 全连接隐藏单元
LEARNING_RATE = 0.000392053         # Adam 学习率
EPOCHS = 64                         # 训练轮数

# GPU 模式下的训练配置
BATCH_SIZE = 64                     # GPU 增大 batch size（原 CPU: 32）
N_SPLITS = 5                        # 按时间顺序扩展训练集的验证折数
RANDOM_SEED = 42                    # 随机种子

# 回调配置
EARLY_STOPPING_PATIENCE = 10        # 早停耐心值
REDUCE_LR_PATIENCE = 5              # 学习率衰减耐心值
REDUCE_LR_FACTOR = 0.5              # 学习率衰减因子

# ========================================
# 小波去噪配置
# ========================================
WAVELET = 'db4'
WAVELET_LEVEL = 3
WAVELET_THRESHOLD_FACTOR = 0.4      # 阈值系数

# ========================================
# 贝叶斯优化配置
# ========================================
BO_INIT_POINTS = 5
BO_N_ITER = 10

BO_PBOUNDS = {
    'filters':        (8, 32),
    'lstm_units_1':   (16, 64),
    'lstm_units_2':   (16, 64),
    'lstm_units_3':   (8, 32),
    'dropout_rate':   (0.1, 0.3),
    'learning_rate':  (0.0001, 0.001),
    'epochs':         (30, 70),
}
