"""
AttentionLayer — 自定义注意力机制层
用于 LSTM 输出序列的自适应加权汇总
"""

import keras
import tensorflow as tf
from tensorflow.keras.layers import Layer, Dense


@keras.saving.register_keras_serializable(package='CNN_LSTM_GPU')
class AttentionLayer(Layer):
    """对 LSTM 输出序列施加注意力权重，生成加权上下文向量。"""

    def __init__(self, units=None, **kwargs):
        super(AttentionLayer, self).__init__(**kwargs)
        self.units = units

    def build(self, input_shape):
        units = self.units if self.units is not None else input_shape[-1]
        self.dense_query = Dense(units, activation='tanh', name='attn_query')
        self.dense_score = Dense(1, name='attn_score')
        self.dense_query.build(input_shape)
        self.dense_score.build((input_shape[0], input_shape[1], units))
        super(AttentionLayer, self).build(input_shape)

    def call(self, inputs, **kwargs):
        query = self.dense_query(inputs)
        attention_weights = tf.nn.softmax(self.dense_score(query), axis=1)
        # 旧模型的外层精度来自存档，子层精度可以来自当前会话。
        values = tf.cast(inputs, attention_weights.dtype)
        return tf.reduce_sum(values * attention_weights, axis=1)

    def compute_output_shape(self, input_shape):
        return (input_shape[0], input_shape[-1])

    def get_config(self):
        config = super(AttentionLayer, self).get_config()
        config.update({'units': self.units})
        return config
