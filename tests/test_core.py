import unittest
import numpy as np
from armbench.reference import G, analytical_elbow
from armbench.imu import simulate_imu, _sample_adc
from armbench.process import process_trace, evaluate


class TestBenchmark(unittest.TestCase):
    def test_static_specific_force(self):
        tr = analytical_elbow()
        np.testing.assert_allclose(tr.accel_true_mps2[0], [0, 0, G], atol=1e-10)
        np.testing.assert_allclose(tr.gyro_true_rads[0], [0, 0, 0], atol=1e-10)

    def test_true_kinematics_and_local_specific_force(self):
        tr = analytical_elbow()
        i = 320
        q = tr.theta_rad[i]
        # Independently compute second derivative of site trajectory.
        r = 0.23
        p = np.column_stack([-r * np.sin(tr.theta_rad), -0.3 - r * np.cos(tr.theta_rad)])
        dt = tr.time_s[1] - tr.time_s[0]
        a_xz = (p[i + 1] - 2 * p[i] + p[i - 1]) / dt**2
        expected = np.array([np.cos(q)*a_xz[0] - np.sin(q)*(a_xz[1]+G),
                             0.0,
                             np.sin(q)*a_xz[0] + np.cos(q)*(a_xz[1]+G)])
        np.testing.assert_allclose(tr.accel_true_mps2[i], expected, atol=.005)

    def test_adc_clips_and_quantizes(self):
        counts, actual = _sample_adc(np.array([1e9, -1e9, 0.0]), .001, 19.6133)
        self.assertEqual(int(counts[0]), 19613)
        self.assertEqual(int(counts[1]), -19613)
        self.assertEqual(float(actual[2]), 0.0)

    def test_reproducibility(self):
        tr = analytical_elbow()
        first = simulate_imu(tr.accel_true_mps2, tr.gyro_true_rads)
        second = simulate_imu(tr.accel_true_mps2, tr.gyro_true_rads)
        np.testing.assert_array_equal(first['accel_counts'], second['accel_counts'])

    def test_calibration_and_orientation(self):
        tr = analytical_elbow()
        raw = simulate_imu(tr.accel_true_mps2, tr.gyro_true_rads)
        p = process_trace(tr.time_s, raw['accel_raw_mps2'], raw['gyro_raw_rads'])
        result = evaluate(tr, raw, p)
        self.assertLess(result['gyro_rmse_calibrated_dps'], result['gyro_rmse_raw_dps'])
        self.assertLess(result['accel_rmse_calibrated_mps2'], result['accel_rmse_raw_mps2'])
        self.assertLess(result['angle_rmse_deg'], 5.0)
        self.assertLess(result['stationary_accel_noise_filtered_std_mps2'],
                        result['stationary_accel_noise_raw_std_mps2'])
        self.assertLess(result['stationary_gyro_noise_filtered_std_dps'],
                        result['stationary_gyro_noise_raw_std_dps'])


if __name__ == '__main__':
    unittest.main()
