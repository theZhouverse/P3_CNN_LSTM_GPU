"""
步骤2：数据清洗 — 缺失值填充、异常值检测、可视化
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import MERGED_DIR, CLEANED_DIR, FIGURES_DIR, FEATURES
from src.utils import setup_logging, configure_matplotlib

configure_matplotlib()
logger = setup_logging()

# 各列的 Z-Score 阈值
ZSCORE_THRESHOLDS = {
    '涨跌幅': 3, '开盘价': 3, '收盘价': 3,
    '日内最高价': 3, '日内最低价': 3,
    '成交额': 3, '换手率': 3, '顺势指标CCI': 3,
}


def clean_single_file(filepath, save_plots=False):
    """
    清洗单个股票数据文件。

    Args:
        filepath: 股票数据 Excel 路径
        save_plots: 是否保存可视化图表

    Returns:
        cleaned_df: 清洗后的 DataFrame
    """
    basename = os.path.splitext(os.path.basename(filepath))[0]
    df = pd.read_excel(filepath)

    if '日期' in df.columns:
        df = df.sort_values(by='日期')

    original_df = df.copy()

    # ---- 缺失值：线性插值 ----
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            if '日期' in df.columns and pd.api.types.is_datetime64_any_dtype(df['日期']):
                df[col] = df.set_index('日期')[col].interpolate(method='linear').values
            else:
                df[col] = df[col].interpolate(method='linear')

    # ---- 异常值：稳健 Z-Score（基于 IQR） ----
    for col, threshold in ZSCORE_THRESHOLDS.items():
        if col in df.columns:
            median = df[col].median()
            q1 = df[col].quantile(0.25)
            q3 = df[col].quantile(0.75)
            iqr = q3 - q1
            if iqr > 0:
                z_scores = np.abs((df[col] - median) / (1.5 * iqr))
                df[col] = np.where(z_scores > threshold, df[col].shift(1), df[col])

    # ---- 价格合理性检查 ----
    price_cols = ['开盘价', '收盘价', '日内最高价', '日内最低价']
    for col in price_cols:
        if col in df.columns:
            df[col] = np.where(df[col] < 0, df[col].shift(1), df[col])
    if '日内最低价' in df.columns and '日内最高价' in df.columns:
        df['日内最低价'] = np.where(df['日内最低价'] > df['日内最高价'],
                               df['日内最高价'].shift(1), df['日内最低价'])
        df['日内最高价'] = np.where(df['日内最高价'] < df['日内最低价'],
                               df['日内最低价'].shift(1), df['日内最高价'])

    # ---- 成交额/换手率非负 ----
    for col in ['成交额', '换手率']:
        if col in df.columns:
            df[col] = np.where(df[col] < 0, df[col].shift(1), df[col])

    # ---- CCI 范围约束 ----
    if '顺势指标CCI' in df.columns:
        cci_threshold = 200
        df['顺势指标CCI'] = np.where(
            (df['顺势指标CCI'] > cci_threshold) | (df['顺势指标CCI'] < -cci_threshold),
            df['顺势指标CCI'].shift(1), df['顺势指标CCI']
        )

    logger.info(f"  {basename}: 缺失值 {original_df.isnull().sum().sum()} → {df.isnull().sum().sum()}")

    # ---- 可选可视化 ----
    if save_plots:
        _save_cleaning_plots(original_df, df, basename)

    return df


def _save_cleaning_plots(original_df, cleaned_df, basename):
    """保存清洗前后对比图。"""
    vis_dir = os.path.join(FIGURES_DIR, 'cleaning', basename)
    os.makedirs(vis_dir, exist_ok=True)

    numeric_cols = cleaned_df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if col not in original_df.columns:
            continue
        plt.figure(figsize=(12, 6))
        plt.subplot(1, 2, 1)
        sns.boxplot(data=original_df[col])
        plt.title(f'{col} (Before)')
        plt.subplot(1, 2, 2)
        sns.boxplot(data=cleaned_df[col])
        plt.title(f'{col} (After)')
        plt.tight_layout()
        plt.savefig(os.path.join(vis_dir, f'{col}_boxplot.png'), dpi=100)
        plt.close()


def clean_all(merge_dir=MERGED_DIR, save_plots=False):
    """
    批量清洗 MERGED_DIR 中所有股票文件。

    Args:
        merge_dir: 合并后数据目录
        save_plots: 是否保存可视化
    """
    os.makedirs(CLEANED_DIR, exist_ok=True)

    files = [f for f in os.listdir(merge_dir) if f.endswith('.xlsx')]
    logger.info(f"开始清洗 {len(files)} 个文件...")

    for fname in files:
        filepath = os.path.join(merge_dir, fname)
        try:
            cleaned_df = clean_single_file(filepath, save_plots=save_plots)
            out_path = os.path.join(CLEANED_DIR, f'cleaned_{fname}')
            cleaned_df.to_excel(out_path, index=False)
        except Exception as e:
            logger.error(f"清洗 {fname} 失败: {e}")

    logger.info(f"清洗完成，结果保存至 {CLEANED_DIR}")


if __name__ == '__main__':
    clean_all(save_plots=True)
