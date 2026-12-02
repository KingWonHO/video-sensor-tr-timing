from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd
import torch
from mmev.config import Configuration, instantiate, merge
from mmev.data import EventLabels, InputValidity, SensorWindows
from mmev.warning import CameraAggregator, WarningPolicy, as_of, timing_category


# Exercise configuration, time boundaries and missing-observation contracts.
class ContractTests(unittest.TestCase):
    # Verify replacement, typed references, overrides and plugin construction.
    def test_configuration(self):
        self.assertEqual(merge({}, {'x': {'_replace_': True, 'a': 2}}), {'x': {'a': 2}})
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as temp:
            root = Path(temp)
            (root / 'base.yaml').write_text('size: 2\nitems: [1, 2]\n', encoding='utf-8')
            (root / 'run.yaml').write_text('include: base.yaml\ncopy: ${items}\nshape: [${size}]\n'.replace('[${size}]', "['${size}']"), encoding='utf-8')
            cfg = Configuration.load(root / 'run.yaml', ['size=3'])
            self.assertEqual(cfg['copy'], [1, 2])
            self.assertEqual(cfg['shape'], [3])
            (root / 'cycle.yaml').write_text('x: ${x}', encoding='utf-8')
            with self.assertRaises(ValueError):
                Configuration.load(root / 'cycle.yaml')
            (root / 'cycle.yaml').write_text('include: cycle.yaml', encoding='utf-8')
            with self.assertRaises(ValueError):
                Configuration.load(root / 'cycle.yaml')
        reducer = instantiate({'_target_': 'numpy.nanmax', '_partial_': True})
        self.assertEqual(reducer([1, np.nan, 2]), 2)

    # Exclude future bins and restore gaps without borrowing adjacent samples.
    def test_completed_bins(self):
        grid = pd.DataFrame({'time_s': [0, 1, 3, 4], 'x': [0, 10, 30, 999], 'samples': [1, 1, 1, 1]})
        windows = SensorWindows(grid, {'channels': ['x', 'has_x'], 'mean': [0, 0], 'std': [1, 1]})
        values, masks = windows.window([3.9, 4], 3)
        np.testing.assert_array_equal(values[0, :, 0], [10, 0, 30])
        np.testing.assert_array_equal(masks[0], [True, False, True])
        self.assertEqual(values[1, -1, 0], 999)
        with self.assertRaises(ValueError):
            SensorWindows(grid.iloc[[1, 0, 2, 3]], {'channels': ['x', 'has_x'], 'mean': [0, 0], 'std': [1, 1]})

    # Preserve inclusive horizon boundaries and undefined post-vent forecasts.
    def test_labels(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as temp:
            root = Path(temp)
            pd.DataFrame({'experiment_id': ['known', 'unknown'], 'has_tr': [True, True]}).to_csv(root / 'records.csv', index=False)
            pd.DataFrame([('known', 'first_vent', 40), ('known', 'thermal_runaway', 80), ('unknown', 'thermal_runaway', 80)], columns=['experiment_id', 'event_type', 'time_s']).to_csv(root / 'events.csv', index=False)
            labels = EventLabels(root / 'events.csv', root / 'records.csv')
            result = labels.at('known', [9.99, 10, 39.99, 40, 80])
            np.testing.assert_array_equal(result['vent_within_30s'], [0, 1, 1, -1, -1])
            np.testing.assert_array_equal(result['event_stage_id'], [0, 0, 0, 1, 2])
            np.testing.assert_array_equal(labels.at('unknown', [1, 80])['event_stage_id'], [-1, 2])

    # Prevent sensor and RGB classifier biases from becoming absent-data scores.
    def test_validity(self):
        guard = InputValidity([{'mask': 'mask', 'values': 'sensor', 'flag_start': 1}])
        batch = {'mask': torch.tensor([[1, 1], [1, 0], [1, 1]], dtype=torch.bool), 'sensor': torch.tensor([[[0, 1], [0, 1]], [[0, 1], [0, 1]], [[0, 0], [0, 0]]])}
        self.assertEqual(guard(batch).tolist(), [True, False, False])

    # Reset interrupted evidence and latch confirmations without prior caution.
    def test_warning_timers(self):
        times = np.arange(12) * .2
        tr = np.full(12, .9)
        tr[4] = np.nan
        missing = np.full(12, np.nan)
        states, events = WarningPolicy()(times, missing, missing, tr)
        self.assertAlmostEqual(events['confirmed_tr_s'], 2)
        self.assertIsNone(events['caution_s'])
        self.assertEqual(states[-1], 3)
        states, events = WarningPolicy()(np.array([0, .2, .4, 2, 2.2]), np.ones(5), np.zeros(5), np.zeros(5))
        self.assertIsNone(events['caution_s'])
        states, events = WarningPolicy()(times, np.ones(12), missing, missing)
        self.assertAlmostEqual(events['caution_s'], 1)

    # Enforce camera expiry and latest-sample selection before aggregation.
    def test_camera_expiry(self):
        values = as_of([0, .2, .26], [0], [.9], .25)
        np.testing.assert_allclose(values[:2], [.9, .9])
        self.assertTrue(np.isnan(values[2]))
        cameras = pd.DataFrame({'camera_id': ['a', 'b'], 'decision_time_s': [0, .1], 'p': [.7, .8]})
        result = CameraAggregator(np.nanmax)([0, .2, .4], cameras, ['p'])
        np.testing.assert_allclose(result[:2], [.7, .8])
        self.assertTrue(np.isnan(result[-1]))
        self.assertEqual(timing_category(20, 30, 50, True, 20), 'before_vent')
        self.assertEqual(timing_category(71, 30, 50, True, 20), 'after_window')

    # Build every documented model configuration with the reference capacity.
    def test_architectures(self):
        root = Path(__file__).resolve().parents[1] / 'config'
        expected = {'joint': 833538, 'separate': 1493274, 'forecast': 139745, 'rgb': 520507, 'sensor': 140003, 'fusion': 693019}
        for name, count in expected.items():
            cfg = Configuration.load(root / f'train_{name}.yaml')
            model = instantiate(next(iter(cfg['experiment']['models'].values())))
            self.assertEqual(sum(p.numel() for p in model.parameters()), count, name)


if __name__ == '__main__':
    unittest.main()
