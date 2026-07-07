"""
超参数优化入口
用法:
    python run_optimize.py --stock 爱旭股份
"""

import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import CLEANED_DIR
from src.optimize import run_hyperparameter_optimization
from src.gpu_config import configure_gpu
from src.utils import setup_logging


def main():
    parser = argparse.ArgumentParser(description='CNN-LSTM-GPU 超参数优化')
    parser.add_argument('--stock', type=str, default='爱旭股份',
                        help='股票名称（默认: 爱旭股份）')
    args = parser.parse_args()

    configure_gpu()
    logger = setup_logging()

    file_path = os.path.join(CLEANED_DIR, f'cleaned_{args.stock}.xlsx')
    if not os.path.exists(file_path):
        logger.error(f"文件不存在: {file_path}")
        sys.exit(1)

    best_params = run_hyperparameter_optimization(file_path)
    logger.info(f"优化完成！最优参数: {best_params}")


if __name__ == '__main__':
    main()
