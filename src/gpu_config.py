"""
GPU 配置模块 — 检测并配置 TensorFlow GPU 加速
适配 WSL2 环境：自动检测 NVIDIA GPU，配置内存增长和混合精度
"""

import tensorflow as tf


def configure_gpu():
    """配置 GPU，返回 GPU 信息字典。无 GPU 时回退到 CPU。"""
    gpus = tf.config.list_physical_devices('GPU')
    info = {'device': 'CPU', 'count': 0, 'mixed_precision': False, 'xla': False}

    if not gpus:
        print("[GPU] 未检测到 GPU，使用 CPU 模式运行。")
        return info

    info.update(device='GPU', count=len(gpus))
    print(f"[GPU] 检测到 {len(gpus)} 块 GPU")

    try:
        # 按需分配显存，避免一次占满
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print("[GPU] 显存增长模式已启用 (memory_growth=True)")

    except RuntimeError as e:
        print(f"[GPU] 运行时已初始化，沿用当前显存配置: {e}")

    devices = [tf.config.experimental.get_device_details(gpu) for gpu in gpus]
    for i, details in enumerate(devices):
        print(f"  GPU[{i}]: {details.get('device_name', 'Unknown')}")
    if devices[0].get('compute_capability', (0, 0)) >= (7, 0):
        tf.keras.mixed_precision.set_global_policy('mixed_float16')
        info['mixed_precision'] = True
        print("[GPU] 混合精度训练已启用 (mixed_float16)")

    return info


def get_strategy():
    """返回分布式训练策略。多 GPU 时使用 MirroredStrategy，否则默认。"""
    gpus = tf.config.list_physical_devices('GPU')
    if len(gpus) > 1:
        print(f"[GPU] 使用 MirroredStrategy 进行 {len(gpus)}-GPU 分布式训练")
        return tf.distribute.MirroredStrategy()
    return tf.distribute.get_strategy()
