from io import BytesIO
import unittest

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from src import data_loader
from src.config import FEATURES, TARGET_COL, TARGET_IDX, WINDOW
from src.utils import wavelet_denoising


def make_history(length):
    dates = pd.bdate_range('2024-01-01', periods=length, name='日期')
    rows = np.arange(length, dtype=float)
    values = np.column_stack([(feature + 1) * rows for feature in range(len(FEATURES))])
    values[:, TARGET_IDX] += 10
    return pd.DataFrame(values, index=dates, columns=FEATURES)


class TestPreprocessing(unittest.TestCase):
    def test_inverse_returns_observed_close(self):
        history = make_history(WINDOW + 2)
        scaler = MinMaxScaler().fit(np.diff(history.to_numpy(), axis=0))
        dates = history.index[-1:].to_numpy()
        predicted, actual = data_loader.inverse_transform_and_diff(
            np.array([0.5]), np.array([0.5]), scaler, history, dates
        )

        self.assertEqual(actual[0], history[TARGET_COL].iloc[-1])
        self.assertEqual(predicted[0], actual[0] + 0.5)

    def test_prepare_history_sorts_drops_invalid_close_and_fills_only_forward(self):
        history = make_history(5)
        feature = FEATURES[0]
        history.loc[history.index[0], feature] = np.nan
        history.loc[history.index[1], TARGET_COL] = np.inf
        history.loc[history.index[3], feature] = np.nan
        shuffled = history.iloc[[3, 0, 2, 4, 1]].reset_index()

        clean = data_loader.prepare_history(shuffled)

        pd.testing.assert_index_equal(clean.index, history.index[2:])
        self.assertEqual(list(clean.columns), FEATURES)
        np.testing.assert_array_equal(clean[feature], [2, 2, 4])
        np.testing.assert_array_equal(clean[TARGET_COL], [14, 16, 18])

    def test_prepare_history_preserves_undated_row_order_and_removes_nonpositive_close(self):
        history = make_history(4).set_axis([40, 10, 20, 30])
        history[TARGET_COL] = [18, 0, -1, 12]

        clean = data_loader.prepare_history(history)

        self.assertEqual(clean.index.tolist(), [40, 30])
        self.assertEqual(clean[TARGET_COL].tolist(), [18, 12])

    def test_prepare_history_sorts_unnamed_datetime_index(self):
        history = make_history(3).rename_axis(None)
        pd.testing.assert_frame_equal(
            data_loader.prepare_history(history.iloc[::-1]), history, check_freq=False
        )

    def test_feature_windows_are_unchanged_by_future_rows(self):
        rng = np.random.default_rng(4)
        differences = rng.normal(size=(WINDOW + 3, len(FEATURES)))
        trailing_extremes = rng.normal(size=(8, len(FEATURES))) * 1000
        early = data_loader.make_feature_windows(differences)
        later = data_loader.make_feature_windows(np.vstack([differences, trailing_extremes]))

        self.assertEqual(early.shape, (4, WINDOW, len(FEATURES)))
        np.testing.assert_allclose(early, later[:len(early)], rtol=0, atol=0)
        self.assertEqual(
            data_loader.make_feature_windows(differences[:WINDOW - 1]).shape,
            (0, WINDOW, len(FEATURES)),
        )

    def test_zero_signal_remains_finite(self):
        zeros = np.zeros(56)
        np.testing.assert_array_equal(wavelet_denoising(zeros), zeros)

    def test_fold_uses_training_cutoff_and_reports_observed_validation_prices(self):
        history = make_history(WINDOW + 17)
        history.iloc[WINDOW + 8:, TARGET_IDX] += 100
        first, second = data_loader.iter_time_series_folds(history, n_splits=2)

        self.assertLess(first.dates[-1], second.dates[0])
        self.assertTrue(first.X_train.flags.c_contiguous)
        self.assertEqual(first.X_train.dtype, np.float32)
        self.assertEqual(first.X_val.shape, (len(first.dates), WINDOW, len(FEATURES), 1))
        self.assertEqual(first.scaler.data_max_[TARGET_IDX], 2)
        self.assertEqual(second.scaler.data_max_[TARGET_IDX], 102)
        self.assertEqual(first.scaler.preprocessing_version_, data_loader.PREPROCESSING_VERSION)
        observed = history.loc[first.dates, TARGET_COL].to_numpy()
        prior = history[TARGET_COL].shift().loc[first.dates].to_numpy()
        np.testing.assert_array_equal(first.actual, observed)
        np.testing.assert_array_equal(first.previous_close, prior)
        np.testing.assert_allclose(
            data_loader.inverse_close_change(first.y_val, first.scaler), observed - prior
        )

    def test_public_loader_retains_window_target_and_date_alignment(self):
        history = make_history(WINDOW + 4)
        workbook = BytesIO()
        history.to_excel(workbook)
        workbook.seek(0)

        windows, labels, dates, scaler, prepared = data_loader.load_and_preprocess(workbook)

        self.assertEqual(windows.shape, (3, WINDOW, len(FEATURES), 1))
        np.testing.assert_array_equal(dates, history.index[WINDOW + 1:].to_numpy())
        np.testing.assert_allclose(data_loader.inverse_close_change(labels, scaler), [2, 2, 2])
        pd.testing.assert_frame_equal(prepared, history, check_freq=False)


if __name__ == '__main__':
    unittest.main()
