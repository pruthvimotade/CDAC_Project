import unittest

import numpy as np

from src.gps_ocr import read_overlay_text


class GpsOcrTest(unittest.TestCase):
    def test_blank_crop_has_no_recognized_fields(self):
        crop = np.zeros((50, 978, 3), dtype=np.uint8)
        self.assertEqual(read_overlay_text(crop), "")
