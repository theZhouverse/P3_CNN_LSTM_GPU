"""
GPU 配置模块 — 检测并配置 TensorFlow GPU 加速
适配 WSL2 环境：自动检测 NVIDIA GPU，配置内存增长和混合精度
"""

import os
import tensorflow as tf


def configure_gpu():
    """配置 GPU，返回 GPU 信息字典。无 GPU 时回退到 CPU。"""
    gpus = tf.config.list_physical_devices('GPU')
    info = {'device': 'CPU', 'count': 0, 'mixed_precision': False, 'xla': False}

    if not gpus:
        print("[GPU] 未检测到 GPU，使用 CPU 模式运行。")
        return info

    info['count'] = len(gpus)
    print(f"[GPU] 检测到 {len(gpus)} 块 GPU")

    try:
        # 按需分配显存，避免一次占满
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print("[GPU] 显存增长模式已启用 (memory_growth=True)")

        # 切换为混合精度训练 (float16)，大幅提升 GPU 吞吐量
        tf.keras.mixed_precision.set_global_policy('mixed_float16')
        info['mixed_precision'] = True
        print("[GPU] 混合精度训练已启用 (mixed_float16)")

        # XLA 编译加速（在训练函数上用 @tf.function(jit_compile=True)）
        info['xla'] = True
        info['device'] = 'GPU'

        for i, gpu in enumerate(gpus):
            details = tf.config.experimental.get_device_details(gpu)
            name = details.get('device_name', 'Unknown')
            print(f"  GPU[{i}]: {name}")

    except RuntimeError as e:
        print(f"[GPU] 配置失败: {e}，回退到默认设置。")

    return info


def get_strategy():
    """返回分布式训练策略。多 GPU 时使用 MirroredStrategy，否则默认。"""
    gpus = tf.config.list_physical_devices('GPU')
    if len(gpus) > 1:
        print(f"[GPU] 使用 MirroredStrategy 进行 {len(gpus)}-GPU 分布式训练")
        return tf.distribute.MirroredStrategy()
    return tf.distribute.get_strategy()
