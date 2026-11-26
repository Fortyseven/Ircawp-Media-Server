"""Pure sizing helpers for video canvases (match source, pixel cap)."""

import unittest

from app.backends.video.sizing import cap_pixels, fit_longest_edge


class FitLongestEdgeTests(unittest.TestCase):
    def test_landscape_sets_the_width_and_snaps_the_height_to_the_nearest_32(self):
        # 16:9 -> 640x360, nearest multiple of 32 is 352 (not rounded up to 384).
        self.assertEqual(fit_longest_edge(1920, 1080, 640), (640, 352))
        self.assertEqual(fit_longest_edge(1600, 1200, 640), (640, 480))

    def test_portrait_sets_the_height_and_snaps_the_width(self):
        self.assertEqual(fit_longest_edge(1080, 1920, 640), (352, 640))
        self.assertEqual(fit_longest_edge(48, 64, 640), (480, 640))

    def test_square_and_the_edge_itself_snap_to_a_multiple_of_32(self):
        self.assertEqual(fit_longest_edge(100, 100, 640), (640, 640))
        self.assertEqual(fit_longest_edge(100, 100, 650), (640, 640))
        self.assertEqual(fit_longest_edge(100, 100, 656), (672, 672))

    def test_extreme_aspect_never_drops_below_32(self):
        self.assertEqual(fit_longest_edge(4000, 10, 640), (640, 32))
        self.assertEqual(fit_longest_edge(10, 4000, 640), (32, 640))

    def test_source_size_does_not_matter_only_its_shape(self):
        self.assertEqual(fit_longest_edge(64, 48, 640), (640, 480))
        self.assertEqual(fit_longest_edge(4000, 3000, 640), (640, 480))


class CapPixelsTests(unittest.TestCase):
    def test_sizes_within_the_cap_are_untouched(self):
        self.assertEqual(cap_pixels(960, 544, 960 * 544), (960, 544))
        self.assertEqual(cap_pixels(864, 480, 960 * 544), (864, 480))

    def test_oversized_canvases_shrink_keeping_shape_on_the_32_grid(self):
        width, height = cap_pixels(1920, 1080, 960 * 544)
        self.assertLessEqual(width * height, 960 * 544)
        self.assertEqual((width % 32, height % 32), (0, 0))
        self.assertAlmostEqual(width / height, 1920 / 1080, delta=0.1)

    def test_a_square_canvas_is_capped_to_a_square(self):
        width, height = cap_pixels(960, 960, 960 * 544)
        self.assertEqual(width, height)
        self.assertLessEqual(width * height, 960 * 544)
        self.assertEqual(width, 704)

    def test_no_cap_means_no_change(self):
        for disabled in (None, 0):
            self.assertEqual(cap_pixels(2048, 2048, disabled), (2048, 2048))

    def test_the_result_never_drops_below_32(self):
        self.assertEqual(cap_pixels(4096, 32, 1000), (32, 32))
