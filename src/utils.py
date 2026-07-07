"""
工具函数 — 小波去噪、日志、字体配置等
"""

import os
import logging
import numpy as np
import pywt

from src.config import WAVELET, WAVELET_LEVEL, WAVELET_THRESHOLD_FACTOR, LOGS_DIR


def setup_logging(name='cnn_lstm_gpu', log_file=None):
    """配置日志：同时输出到控制台和文件。"""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    if not logger.handlers:
        fmt = logging.Formatter(
            '%(asctime)s [%(levelname)s] %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )

        # 控制台 handler
        ch = logging.StreamHandler()
        ch.setFormatter(fmt)
        logger.addHandler(ch)

        # 文件 handler
        if log_file is None:
            os.makedirs(LOGS_DIR, exist_ok=True)
            log_file = os.path.join(LOGS_DIR, 'training.log')
        fh = logging.FileHandler(log_file, encoding='utf-8')
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    return logger


def wavelet_denoising(data, wavelet=WAVELET, level=WAVELET_LEVEL):
    """
    多贝西小波去噪 (db4)。

    Args:
        data: 1-D numpy array
        wavelet: 小波基名称
        level: 分解层数

    Returns:
        去噪后的 1-D numpy array
    """
    coeffs = pywt.wavedec(data, wavelet, level=level)
    threshold = WAVELET_THRESHOLD_FACTOR
    coeffs[1:] = [pywt.threshold(c, np.std(c) * threshold, mode='soft') for c in coeffs[1:]]
    return pywt.waverec(coeffs, wavelet)[:len(data)]


def configure_matplotlib():
    """配置 matplotlib 中文字体（WSL/Linux 环境自动降级）。"""
    import matplotlib
    try:
        matplotlib.rcParams['font.family'] = 'SimHei'
        matplotlib.rcParams['axes.unicode_minus'] = False
    except (ValueError, KeyError):
        # Linux / WSL 无 SimHei 时，不设置中文字体
        pass
