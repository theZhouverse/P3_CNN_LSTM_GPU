import numpy as np
import tensorflow as tf

from src.attention import AttentionLayer
from src.config import FEATURES, WINDOW
from src.model import build_cnn_lstm_model
from src.train import _compute_metrics


def test_direction_uses_previous_observed_close_for_each_prediction():
    actual = np.array([11.0, 9.0, 10.0])
    predicted = np.array([13.0, 10.0, 10.0])
    previous_close = np.array([10.0, 11.0, 9.0])

    metrics = _compute_metrics(actual, predicted, previous_close)

    assert metrics['MAE'] == 1.0
    assert metrics['Direction Accuracy (%)'] == 100.0


def test_mixed_precision_model_output_is_float32():
    policy = tf.keras.mixed_precision.global_policy()
    try:
        tf.keras.mixed_precision.set_global_policy('mixed_float16')
        model = build_cnn_lstm_model(input_shape=(WINDOW, len(FEATURES), 1))
        assert model.outputs[0].dtype == tf.float32
    finally:
        tf.keras.mixed_precision.set_global_policy(policy)


def test_attention_from_mixed_precision_model_can_run_in_float32_session():
    policy = tf.keras.mixed_precision.global_policy()
    try:
        tf.keras.mixed_precision.set_global_policy('float32')
        layer = AttentionLayer(dtype='mixed_float16')
        inputs = tf.ones((2, 7, 9), dtype=tf.float16)
        assert layer(inputs).shape == (2, 9)
    finally:
        tf.keras.mixed_precision.set_global_policy(policy)
