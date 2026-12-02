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


def wavelet_denoising(data, wavelet=WAVELET, level=WAVELET_LEVEL, *, pad_to_level=False):
    """
    多贝西小波去噪 (db4)。

    Args:
        data: numpy 数组，沿最后一轴独立去噪
        wavelet: 小波基名称
        level: 分解层数
        pad_to_level: 使用序列本身的对称延拓达到分解所需的长度

    Returns:
        与输入形状相同的去噪数组
    """
    data = np.asarray(data)
    original_length = data.shape[-1]
    left_pad = 0
    if pad_to_level:
        min_length = (pywt.Wavelet(wavelet).dec_len - 1) * (2 ** level)
        padding = max(min_length - original_length, 0)
        left_pad = padding // 2
        pad_width = [(0, 0)] * (data.ndim - 1) + [(left_pad, padding - left_pad)]
        data = np.pad(data, pad_width, mode='symmetric')

    coeffs = pywt.wavedec(data, wavelet, level=level)
    for index, detail in enumerate(coeffs[1:], start=1):
        cutoff = np.std(detail, axis=-1, keepdims=True) * WAVELET_THRESHOLD_FACTOR
        # 部分 PyWavelets 版本在阈值和系数均为零时会返回 NaN。
        safe_cutoff = np.where(cutoff == 0, 1, cutoff)
        thresholded = pywt.threshold(detail, safe_cutoff, mode='soft')
        coeffs[index] = np.where(cutoff == 0, detail, thresholded)
    reconstructed = pywt.waverec(coeffs, wavelet)
    return reconstructed[..., left_pad:left_pad + original_length]


def configure_matplotlib():
    """配置 matplotlib 中文字体（WSL/Linux 环境自动降级）。"""
    import matplotlib
    from matplotlib import font_manager

    installed_fonts = {font.name for font in font_manager.fontManager.ttflist}
    for name in ('SimHei', 'Microsoft YaHei', 'Noto Sans CJK SC', 'WenQuanYi Micro Hei'):
        if name in installed_fonts:
            matplotlib.rcParams['font.family'] = name
            break
    matplotlib.rcParams['axes.unicode_minus'] = False
