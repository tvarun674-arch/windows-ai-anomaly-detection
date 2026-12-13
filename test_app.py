import unittest
from detect import detect, np


class Model(unittest.TestCase):
    def test_spike(self):
        data = np.random.default_rng(5).normal(10,1,(101,4))
        data[-1] = 100
        self.assertTrue(detect(data,100)[0]['anomaly'])

    def test_missing(self):
        with self.assertRaises(ValueError):
            detect([[np.nan]*4]*30, 20)

    def test_short(self):
        with self.assertRaises(ValueError):
            detect([[1]*4]*20, 20)

    def test_partial_counters(self):
        result = detect([[1, 2]]*21, 20, ['cpu', 'memory'])
        self.assertEqual(len(result), 1)
