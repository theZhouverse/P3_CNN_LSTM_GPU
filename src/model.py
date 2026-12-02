"""
CNN-LSTM-Attention 模型定义，支持混合精度训练。
"""

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input, Conv2D, PReLU, Dropout, Reshape, LSTM, Dense
)
from tensorflow.keras.optimizers import Adam

from src.attention import AttentionLayer
from src.config import (
    CONV_FILTERS, KERNEL_SIZE, LSTM_UNITS, DROPOUT_RATE, DENSE_UNITS, LEARNING_RATE,
)


def reset_model_state(seed):
    """释放上一个模型的 Keras 状态，并保留已配置的计算精度。"""
    policy = tf.keras.mixed_precision.global_policy()
    tf.keras.backend.clear_session()
    tf.keras.mixed_precision.set_global_policy(policy)
    tf.keras.utils.set_random_seed(seed)


def build_cnn_lstm_model(
    input_shape,
    filters=CONV_FILTERS,
    kernel_size=KERNEL_SIZE,
    lstm_units=tuple(LSTM_UNITS),
    dropout_rate=DROPOUT_RATE,
    dense_units=DENSE_UNITS,
    learning_rate=LEARNING_RATE,
):
    """
    构建 CNN-LSTM-Attention 模型。

    Args:
        input_shape: (window, n_features, 1)
        filters: Conv2D 卷积核数
        kernel_size: 卷积核尺寸
        lstm_units: 三层 LSTM 的单元数 tuple
        dropout_rate: Dropout 比例
        dense_units: 全连接隐藏层单元数
        learning_rate: Adam 学习率

    Returns:
        编译好的 Keras Sequential 模型
    """
    model = Sequential(name='CNN_LSTM_Attention')
    model.add(Input(shape=input_shape))

    # ---- CNN 局部特征提取 ----
    model.add(Conv2D(filters=filters, kernel_size=kernel_size, padding='same'))
    model.add(PReLU())
    model.add(Dropout(dropout_rate))

    # ---- Reshape 送入 LSTM ----
    window, n_feat = input_shape[0], input_shape[1]
    model.add(Reshape((window, n_feat * filters)))

    # ---- 三层 LSTM + Attention ----
    for units in lstm_units:
        model.add(LSTM(units=units, return_sequences=True))

    model.add(AttentionLayer())

    # ---- 输出层 ----
    model.add(Dense(units=dense_units))
    model.add(PReLU())
    model.add(Dense(units=1, dtype='float32'))

    optimizer = Adam(learning_rate=learning_rate)
    if tf.keras.mixed_precision.global_policy().name == 'mixed_float16':
        optimizer = tf.keras.mixed_precision.LossScaleOptimizer(optimizer)

    model.compile(optimizer=optimizer, loss='mse', jit_compile=False)
    return model
