import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class TestConfig(unittest.TestCase):
    """测试全局配置的正确性。"""

    def test_features_length(self):
        """验证 FEATURES 包含 9 个指标。"""
        from src.config import FEATURES
        self.assertEqual(len(FEATURES), 9)

    def test_target_col_in_features(self):
        """验证 TARGET_COL 在 FEATURES 中，且 TARGET_IDX 正确。"""
        from src.config import TARGET_COL, TARGET_IDX, FEATURES
        self.assertIn(TARGET_COL, FEATURES)
        self.assertEqual(FEATURES[TARGET_IDX], TARGET_COL)

    def test_stock_names_count(self):
        """验证股票列表包含 50 只股票。"""
        from src.config import STOCK_NAMES
        self.assertEqual(len(STOCK_NAMES), 50)

    def test_dirs_exist(self):
        """验证关键目录存在或可创建。"""
        from src.config import DATA_DIR, OUTPUTS_DIR
        self.assertIsNotNone(DATA_DIR)
        self.assertIsNotNone(OUTPUTS_DIR)

    def test_hyperparams_positive(self):
        """验证超参数为正值。"""
        from src.config import WINDOW, CONV_FILTERS, EPOCHS, BATCH_SIZE
        self.assertGreater(WINDOW, 0)
        self.assertGreater(CONV_FILTERS, 0)
        self.assertGreater(EPOCHS, 0)
        self.assertGreater(BATCH_SIZE, 0)

    def test_lstm_units_count(self):
        """验证 LSTM 层数为 3。"""
        from src.config import LSTM_UNITS
        self.assertEqual(len(LSTM_UNITS), 3)

    def test_dropout_range(self):
        """验证 DROPOUT_RATE 在 (0, 1) 之间。"""
        from src.config import DROPOUT_RATE
        self.assertGreater(DROPOUT_RATE, 0)
        self.assertLess(DROPOUT_RATE, 1)

    def test_kfold_splits(self):
        """验证交叉验证折数 >= 2。"""
        from src.config import N_SPLITS
        self.assertGreaterEqual(N_SPLITS, 2)

    def test_bo_pbounds(self):
        """验证贝叶斯优化参数范围配置。"""
        from src.config import BO_PBOUNDS
        for name, (low, high) in BO_PBOUNDS.items():
            self.assertLess(low, high, f"{name}: low={low} must be < high={high}")


class TestAttention(unittest.TestCase):
    """测试 AttentionLayer 的构建与序列化。"""

    def test_build_and_call(self):
        import numpy as np
        import tensorflow as tf
        from src.attention import AttentionLayer

        layer = AttentionLayer(units=8)
        dummy_input = np.random.randn(4, 7, 9).astype(np.float32)
        # build
        output = layer(dummy_input)
        self.assertEqual(output.shape, (4, 9))

    def test_save_and_load(self):
        import os
        import tempfile
        import numpy as np
        import tensorflow as tf
        from src.attention import AttentionLayer

        model = tf.keras.Sequential([
            tf.keras.layers.Input(shape=(7, 9)),
            AttentionLayer(units=8),
        ])
        dummy = np.random.randn(4, 7, 9).astype(np.float32)
        model(dummy)  # build

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, 'test_attn.keras')
            model.save(path)
            loaded = tf.keras.models.load_model(path)
            out_orig = model.predict(dummy, verbose=0)
            out_loaded = loaded.predict(dummy, verbose=0)
            np.testing.assert_allclose(out_orig, out_loaded, rtol=1e-5)


class TestGPUConfig(unittest.TestCase):
    """测试 GPU 配置模块。"""

    def test_configure_gpu_returns_dict(self):
        from src.gpu_config import configure_gpu
        info = configure_gpu()
        self.assertIsInstance(info, dict)
        self.assertIn('device', info)
        self.assertIn('count', info)


class TestUtils(unittest.TestCase):
    """测试工具函数。"""

    def test_wavelet_denoising_shape(self):
        import numpy as np
        from src.utils import wavelet_denoising
        data = np.random.randn(100).astype(np.float64)
        denoised = wavelet_denoising(data)
        self.assertEqual(denoised.shape, data.shape)

    def test_wavelet_denoising_reduces_noise(self):
        import numpy as np
        from src.utils import wavelet_denoising
        np.random.seed(42)
        x = np.linspace(0, 4 * np.pi, 200)
        clean = np.sin(x)
        noisy = clean + 0.5 * np.random.randn(len(x))
        denoised = wavelet_denoising(noisy)
        # 去噪后应更接近原始信号
        mse_noisy = np.mean((noisy - clean) ** 2)
        mse_denoised = np.mean((denoised - clean) ** 2)
        self.assertLess(mse_denoised, mse_noisy)

    def test_setup_logging(self):
        from src.utils import setup_logging
        logger = setup_logging(name='test_logger')
        self.assertIsNotNone(logger)


if __name__ == '__main__':
    unittest.main()
