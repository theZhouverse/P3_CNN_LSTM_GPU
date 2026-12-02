"""
步骤2：数据清洗 — 缺失值填充、异常值检测、可视化
"""

import os
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import MERGED_DIR, CLEANED_DIR, FIGURES_DIR, FEATURES, TARGET_COL
from src.utils import setup_logging, configure_matplotlib

configure_matplotlib()
logger = setup_logging()

# 各列的历史稳健 Z-Score 阈值
ZSCORE_THRESHOLDS = {
    '涨跌幅': 3, '开盘价': 3,
    '日内最高价': 3, '日内最低价': 3,
    '成交额': 3, '换手率': 3, '顺势指标CCI': 3,
}
DAILY_RANGE_COLS = ['日内最高价', '日内最低价']
OUTLIER_LOOKBACK_ROWS = 60


def _finite_numeric(series):
    values = pd.to_numeric(series, errors='coerce').astype(float)
    return values.where(np.isfinite(values))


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
        df['日期'] = pd.to_datetime(df['日期'], format='mixed', errors='coerce')
        df = df.sort_values(by='日期', kind='stable')

    original_df = df.copy()
    first_row_of_session = pd.Series(np.arange(len(df)), index=df.index)
    if '日期' in df.columns:
        duplicate_dates = df['日期'].duplicated()
        first_row_of_session = first_row_of_session.mask(duplicate_dates).ffill().astype(int)

    feature_cols = [col for col in FEATURES if col in df.columns]
    df[feature_cols] = df[feature_cols].apply(_finite_numeric)

    for col in ['开盘价', TARGET_COL, *DAILY_RANGE_COLS]:
        if col in feature_cols:
            df[col] = df[col].where(df[col] > 0)
    for col in ['成交额', '换手率']:
        if col in feature_cols:
            df[col] = df[col].where(df[col] >= 0)
    if '顺势指标CCI' in df.columns:
        df['顺势指标CCI'] = df['顺势指标CCI'].where(df['顺势指标CCI'].abs() <= 200)

    high, low = DAILY_RANGE_COLS
    has_daily_range = high in feature_cols and low in feature_cols
    if has_daily_range:
        df.loc[~df[high].ge(df[low]), DAILY_RANGE_COLS] = np.nan

    # 用近期的过往记录估计阈值，以适应持续变动。样本不足或 IQR 为零时跳过筛查。
    for col, threshold in ZSCORE_THRESHOLDS.items():
        if col in feature_cols:
            values = df[col]
            history = values.shift(1).rolling(OUTLIER_LOOKBACK_ROWS, min_periods=4)
            median = history.median().iloc[first_row_of_session].set_axis(df.index)
            iqr = (history.quantile(0.75) - history.quantile(0.25))
            iqr = iqr.iloc[first_row_of_session].set_axis(df.index)
            z_scores = (values - median).abs() / (1.5 * iqr.where(iqr > 0))
            df[col] = values.mask(z_scores > threshold)

    fill_cols = [col for col in feature_cols if col != TARGET_COL]
    if has_daily_range:
        # 如果筛查淘汰任一价格，则同时使用上一次已通过检查的高低价。
        df.loc[~df[high].ge(df[low]), DAILY_RANGE_COLS] = np.nan
    # 使用当日首行之前的记录，同一交易日的其他行也不会提供填充值。
    previous_values = df[fill_cols].ffill().shift(1)
    previous_values = previous_values.iloc[first_row_of_session].set_axis(df.index)
    df[fill_cols] = df[fill_cols].fillna(previous_values)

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
        sns.boxplot(data=_finite_numeric(original_df[col]))
        plt.title(f'{col} (Before)')
        plt.subplot(1, 2, 2)
        sns.boxplot(data=cleaned_df[col])
        plt.title(f'{col} (After)')
        plt.tight_layout()
        plt.savefig(os.path.join(vis_dir, f'{col}_boxplot.png'), dpi=100)
        plt.close()


def clean_all(merge_dir=MERGED_DIR, save_plots=False, stocks=None):
    """
    批量清洗合并后的股票文件。

    Args:
        merge_dir: 合并后数据目录
        save_plots: 是否保存可视化
        stocks: 要清洗的股票名称。为 None 时处理目录内所有工作簿。

    Returns:
        本次成功写入清洗结果的股票名称列表。
    """
    if not os.path.isdir(merge_dir):
        raise NotADirectoryError(f"合并后数据目录不存在或不是目录：{merge_dir}")
    os.makedirs(CLEANED_DIR, exist_ok=True)

    files = {os.path.splitext(fname)[0]: fname for fname in sorted(os.listdir(merge_dir))
             if fname.endswith('.xlsx')}
    selected_stocks = list(files) if stocks is None else list(dict.fromkeys(stocks))
    logger.info(f"开始清洗 {len(selected_stocks)} 只股票的数据...")

    cleaned_stocks = []
    for stock in selected_stocks:
        fname = files.get(stock)
        if fname is None:
            logger.warning(f"跳过 {stock}：合并后工作簿不存在于 {merge_dir}")
            continue
        filepath = os.path.join(merge_dir, fname)
        try:
            cleaned_df = clean_single_file(filepath, save_plots=save_plots)
            out_path = os.path.join(CLEANED_DIR, f'cleaned_{fname}')
            with TemporaryDirectory(dir=CLEANED_DIR, prefix='.cleaning-') as tmp_dir:
                temp_path = os.path.join(tmp_dir, fname)
                cleaned_df.to_excel(temp_path, index=False)
                os.replace(temp_path, out_path)
            cleaned_stocks.append(stock)
        except Exception as e:
            logger.error(f"清洗 {fname} 失败: {e}")

    logger.info(f"数据清洗完成：{len(cleaned_stocks)}/{len(selected_stocks)} 只股票已保存到 {CLEANED_DIR}")
    return cleaned_stocks


if __name__ == '__main__':
    clean_all(save_plots=True)
