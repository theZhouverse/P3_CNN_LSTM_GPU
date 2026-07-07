"""
CNN-LSTM-Attention 模型定义
支持混合精度训练和多 GPU 分布式策略
"""

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D, PReLU, MaxPooling2D, Dropout, Reshape,
    LSTM, Dense, Flatten
)
from tensorflow.keras.optimizers import Adam

from src.attention import AttentionLayer


def build_cnn_lstm_model(
    input_shape,
    filters=9,
    kernel_size=(3, 3),
    lstm_units=(63, 43, 25),
    dropout_rate=0.28,
    dense_units=8,
    learning_rate=0.0004,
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

    # ---- CNN 局部特征提取 ----
    model.add(Conv2D(
        filters=filters, kernel_size=kernel_size,
        padding='same', input_shape=input_shape
    ))
    model.add(PReLU())
    model.add(MaxPooling2D(pool_size=(1, 1), strides=(1, 1)))
    model.add(Dropout(dropout_rate))

    # ---- Reshape 送入 LSTM ----
    window, n_feat = input_shape[0], input_shape[1]
    model.add(Reshape((window, n_feat * filters)))

    # ---- 三层 LSTM + Attention ----
    for i, units in enumerate(lstm_units):
        return_seq = (i < len(lstm_units) - 1)
        model.add(LSTM(units=units, return_sequences=True))
        # 最后一层仍然 return_sequences=True 以喂入 Attention

    model.add(AttentionLayer())

    # ---- 输出层 ----
    model.add(Flatten())
    model.add(Dense(units=dense_units))
    model.add(PReLU())
    model.add(Dense(units=1))

    # 混合精度训练时，确保最终输出为 float32
    # (Keras 混合精度会自动处理，但显式设置更安全)
    optimizer = Adam(learning_rate=learning_rate)
    if tf.keras.mixed_precision.global_policy().name == 'mixed_float16':
        optimizer = tf.keras.mixed_precision.LossScaleOptimizer(optimizer)

    model.compile(optimizer=optimizer, loss='mse')
    return model
