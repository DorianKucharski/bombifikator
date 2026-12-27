from __future__ import annotations

import dataclasses
import unittest

import numpy

from sharedkernel.utils.geometry import BoundingBox
from transform.character_prompt import CLOSE_UP_PHRASE, CloseUpRule, depth_framing
from transform.depth_painting import (control_image, found_head, head_region, lifted, matted, owned_by_nearer,
                                      paint_mask, softened_within)
from transform.scene_inpainting import grown_around
from transform.scene_inpainting import InpaintWindow, inpaint_window
from transform.transform_config import DepthPaintingConfig

_CONFIG = DepthPaintingConfig(controlnet_id="controlnet", render_pixels=1328, conditioning_scale=0.6,
                              guidance_end=0.5, context_ratio=0.2, mask_growth_ratio=0.015, clear_growth_ratio=0.03,
                              headroom_ratio=0.1, head_side_ratio=0.4, head_rise_ratio=0.5, missing_head_ratio=0.2,
                              feather_pixels=15,
                              close_up_area_ratio=0.2, close_up_head_ratio=0.25,
                              close_up_conditioning_scale=0.0, matte_model="birefnet-general", matte_on_cpu=True,
                              min_matte_coverage=0.4)
_CLOSE_UP = CloseUpRule(whole_figure_min_aspect=1.8, area_ratio=0.2, head_ratio=0.25)
_PERSON = BoundingBox(left=40, top=100, right=140, bottom=300)
_HEAD = BoundingBox(left=70, top=80, right=110, bottom=150)


def _silhouette() -> numpy.ndarray:
    silhouette = numpy.zeros((400, 200), dtype=bool)
    silhouette[_PERSON.top:_PERSON.bottom, _PERSON.left:_PERSON.right] = True
    return silhouette


class TestLifted(unittest.TestCase):

    def test_the_mask_moves_up_by_the_given_rows(self) -> None:
        mask = numpy.zeros((10, 4), dtype=numpy.uint8)
        mask[6] = 1
        self.assertTrue(lifted(mask, 4)[2].all())
        self.assertFalse(lifted(mask, 4)[6].any())

    def test_no_rows_leave_the_mask_unchanged(self) -> None:
        mask = numpy.eye(5, dtype=numpy.uint8)
        numpy.testing.assert_array_equal(mask, lifted(mask, 0))


class TestPaintMask(unittest.TestCase):

    def test_the_mask_reaches_above_the_head_by_the_headroom(self) -> None:
        mask = paint_mask(_silhouette(), _PERSON, _HEAD, _CONFIG)
        self.assertTrue(mask[_PERSON.top - 18, 90])
        self.assertFalse(mask[_PERSON.top - 30, 90])

    def test_the_headroom_stays_above_the_head(self) -> None:
        mask = paint_mask(_silhouette(), _PERSON, _HEAD, _CONFIG)
        self.assertFalse(mask[_PERSON.top - 18, 50])

    def test_the_mask_grows_slightly_past_the_sides(self) -> None:
        mask = paint_mask(_silhouette(), _PERSON, _HEAD, _CONFIG)
        self.assertTrue(mask[200, _PERSON.left - 1])
        self.assertFalse(mask[200, _PERSON.left - 10])


_HEAD_AREA = dataclasses.replace(_CONFIG, head_area_mask=True)
_RISE = int(_PERSON.height * _CONFIG.headroom_ratio)
_SIDE = int(_HEAD.width * _CONFIG.head_side_ratio)


def _column_strip_mask(silhouette: numpy.ndarray, person: BoundingBox, head: BoundingBox) -> numpy.ndarray:
    grown = grown_around(silhouette, person, _CONFIG.mask_growth_ratio)
    raised = lifted(grown, int(person.height * _CONFIG.headroom_ratio))
    headroom = numpy.zeros_like(grown)
    headroom[:, head.left:head.right] = raised[:, head.left:head.right]
    return numpy.maximum(grown, headroom)


class TestHeadAreaMask(unittest.TestCase):

    def test_switched_off_the_mask_is_the_column_strip_byte_for_byte(self) -> None:
        expected = _column_strip_mask(_silhouette(), _PERSON, _HEAD)
        actual = paint_mask(_silhouette(), _PERSON, _HEAD, _CONFIG)
        self.assertEqual(expected.dtype, actual.dtype)
        self.assertEqual(expected.tobytes(), actual.tobytes())

    def test_the_head_area_switch_is_off_by_default(self) -> None:
        self.assertFalse(_CONFIG.head_area_mask)

    def test_the_area_reaches_past_the_head_box_by_the_side_ratio(self) -> None:
        mask = paint_mask(_silhouette(), _PERSON, _HEAD, _HEAD_AREA)
        row = _HEAD.top - 1
        self.assertTrue(mask[row, _HEAD.left - _SIDE])
        self.assertTrue(mask[row, _HEAD.right + _SIDE - 1])
        self.assertFalse(mask[row, _HEAD.left - _SIDE - 1])
        self.assertFalse(mask[row, _HEAD.right + _SIDE])

    def test_the_area_is_raised_above_the_head_by_the_headroom(self) -> None:
        mask = paint_mask(_silhouette(), _PERSON, _HEAD, _HEAD_AREA)
        self.assertTrue(mask[_HEAD.top - _RISE, _HEAD.left - _SIDE])
        self.assertFalse(mask[_HEAD.top - _RISE - 1, 90])

    def test_the_area_is_filled_beside_the_head_where_the_silhouette_is_not(self) -> None:
        mask = paint_mask(_silhouette(), _PERSON, _HEAD, _HEAD_AREA)
        self.assertTrue(mask[_HEAD.top - _RISE:_HEAD.bottom, _HEAD.left - _SIDE:_HEAD.right + _SIDE].all())

    def test_nothing_is_added_below_the_bottom_of_the_head(self) -> None:
        silhouette = _silhouette()
        grown = grown_around(silhouette, _PERSON, _CONFIG.mask_growth_ratio)
        mask = paint_mask(silhouette, _PERSON, _HEAD, _HEAD_AREA)
        numpy.testing.assert_array_equal(grown[_HEAD.bottom:], mask[_HEAD.bottom:])

    def test_the_grown_silhouette_is_kept(self) -> None:
        grown = grown_around(_silhouette(), _PERSON, _CONFIG.mask_growth_ratio)
        mask = paint_mask(_silhouette(), _PERSON, _HEAD, _HEAD_AREA)
        self.assertTrue(numpy.all(mask >= grown))

    def test_the_area_is_clipped_at_the_photo_edges(self) -> None:
        person = BoundingBox(left=0, top=10, right=60, bottom=210)
        head = BoundingBox(left=5, top=5, right=45, bottom=60)
        silhouette = numpy.zeros((400, 200), dtype=bool)
        silhouette[person.top:person.bottom, person.left:person.right] = True
        mask = paint_mask(silhouette, person, head, _HEAD_AREA)
        self.assertEqual(silhouette.shape, mask.shape)
        self.assertTrue(mask[0, 0])
        self.assertTrue(mask[0, head.right + int(head.width * _CONFIG.head_side_ratio) - 1])

    def test_a_missing_head_uses_the_top_of_the_person_box(self) -> None:
        head = found_head(_PERSON, None, _HEAD_AREA)
        side = int(_PERSON.width * _CONFIG.head_side_ratio)
        mask = paint_mask(_silhouette(), _PERSON, head, _HEAD_AREA)
        self.assertTrue(mask[_PERSON.top - _RISE, _PERSON.left - side])
        self.assertTrue(mask[_PERSON.top - _RISE, _PERSON.right + side - 1])
        self.assertFalse(mask[head.bottom + 10, _PERSON.left - side])


def _boxed(top: int, left: int, bottom: int, right: int) -> numpy.ndarray:
    silhouette = numpy.zeros((400, 200), dtype=bool)
    silhouette[top:bottom, left:right] = True
    return silhouette


class TestOwnedByNearer(unittest.TestCase):

    def test_a_pixel_claimed_by_two_people_goes_to_the_nearer_one(self) -> None:
        farther, nearer = owned_by_nearer((_boxed(0, 0, 100, 100), _boxed(50, 50, 150, 150)))
        self.assertFalse(farther[75, 75])
        self.assertTrue(nearer[75, 75])

    def test_the_farther_person_keeps_the_pixels_nobody_else_claims(self) -> None:
        farther, _ = owned_by_nearer((_boxed(0, 0, 100, 100), _boxed(50, 50, 150, 150)))
        self.assertTrue(farther[25, 25])

    def test_people_who_do_not_touch_keep_their_whole_silhouettes(self) -> None:
        silhouettes = (_boxed(0, 0, 50, 50), _boxed(100, 100, 150, 150))
        owned = owned_by_nearer(silhouettes)
        self.assertTrue(all((kept == silhouette).all() for kept, silhouette in zip(owned, silhouettes)))


class TestHeadRegion(unittest.TestCase):

    def test_a_found_head_widens_and_rises(self) -> None:
        head = BoundingBox(left=70, top=110, right=110, bottom=150)
        self.assertEqual(BoundingBox(left=54, top=90, right=126, bottom=150),
                         head_region(_PERSON, head, (400, 200), _CONFIG))

    def test_without_a_head_the_top_of_the_box_stands_in(self) -> None:
        self.assertEqual(BoundingBox(left=0, top=80, right=180, bottom=140),
                         head_region(_PERSON, None, (400, 200), _CONFIG))

    def test_the_region_stays_inside_the_photo(self) -> None:
        head = BoundingBox(left=0, top=0, right=40, bottom=40)
        region = head_region(_PERSON, head, (400, 200), _CONFIG)
        self.assertEqual((0, 0), (region.left, region.top))


class TestSoftenedWithin(unittest.TestCase):

    def test_only_the_region_is_blurred(self) -> None:
        disparity = numpy.zeros((100, 100), dtype=numpy.float32)
        disparity[::2] = 1.0
        softened = softened_within(disparity, BoundingBox(left=20, top=20, right=60, bottom=60))
        self.assertLess(numpy.ptp(softened[30:50, 30:50]), 0.2)
        numpy.testing.assert_allclose(disparity[80:], softened[80:], atol=1e-4)

    def test_the_blur_fades_in_without_a_hard_edge(self) -> None:
        disparity = numpy.zeros((100, 100), dtype=numpy.float32)
        disparity[:, ::2] = 1.0
        softened = softened_within(disparity, BoundingBox(left=20, top=20, right=60, bottom=60))
        contrast = [numpy.ptp(softened[row, 30:50]) for row in range(10, 31)]
        self.assertTrue(all(later <= earlier + 1e-4 for earlier, later in zip(contrast, contrast[1:])))
        self.assertLess(numpy.max(numpy.abs(numpy.diff(contrast))), 0.3)


class TestControlImage(unittest.TestCase):

    def test_the_image_is_gray_at_the_render_size(self) -> None:
        disparity = numpy.tile(numpy.linspace(0.0, 1.0, 200, dtype=numpy.float32), (400, 1))
        window = inpaint_window(_PERSON, (400, 200), 0.2, 512)
        image = control_image(disparity, window)
        self.assertEqual((window.render_height, window.render_width, 3), image.shape)
        numpy.testing.assert_array_equal(image[..., 0], image[..., 2])

    def test_the_window_spans_the_full_gray_range(self) -> None:
        disparity = numpy.tile(numpy.linspace(0.0, 1.0, 200, dtype=numpy.float32), (400, 1))
        image = control_image(disparity, inpaint_window(_PERSON, (400, 200), 0.2, 512))
        self.assertLess(int(image.min()), 10)
        self.assertGreater(int(image.max()), 245)


class TestMatted(unittest.TestCase):

    def _window(self) -> InpaintWindow:
        return inpaint_window(_PERSON, (400, 200), 0.0, 200)

    def test_only_the_matted_part_of_the_mask_is_kept(self) -> None:
        mask = _silhouette()
        window = self._window()
        matte = numpy.zeros((window.render_height, window.render_width), dtype=numpy.uint8)
        matte[:, :matte.shape[1] // 2 + 10] = 255
        kept = matted(mask, matte, window, 0.4)
        self.assertTrue(kept[200, _PERSON.left + 10])
        self.assertFalse(kept[200, _PERSON.right - 10])

    def test_a_matte_covering_too_little_keeps_the_whole_mask(self) -> None:
        mask = _silhouette()
        window = self._window()
        matte = numpy.zeros((window.render_height, window.render_width), dtype=numpy.uint8)
        matte[:10, :10] = 255
        numpy.testing.assert_array_equal(mask, matted(mask, matte, window, 0.4))


class TestCloseUp(unittest.TestCase):

    def test_a_person_filling_a_fifth_of_the_photo_is_a_close_up(self) -> None:
        self.assertTrue(_CLOSE_UP.applies(BoundingBox(left=0, top=240, right=200, bottom=400), None, (400, 200)))

    def test_a_smaller_person_is_not_a_close_up(self) -> None:
        self.assertFalse(_CLOSE_UP.applies(_PERSON, None, (800, 400)))

    def test_a_large_person_seen_whole_is_not_a_close_up(self) -> None:
        self.assertFalse(_CLOSE_UP.applies(BoundingBox(left=50, top=20, right=150, bottom=360), None, (400, 200)))

    def test_a_large_head_makes_a_close_up(self) -> None:
        self.assertTrue(_CLOSE_UP.applies(_PERSON, BoundingBox(left=60, top=100, right=120, bottom=210), (400, 200)))

    def test_a_small_head_rules_out_a_close_up_however_large_the_box(self) -> None:
        wide = BoundingBox(left=0, top=100, right=200, bottom=360)
        self.assertFalse(_CLOSE_UP.applies(wide, BoundingBox(left=80, top=100, right=120, bottom=140), (400, 200)))

    def test_a_close_up_is_framed_as_head_and_shoulders(self) -> None:
        self.assertEqual(CLOSE_UP_PHRASE, depth_framing(BoundingBox(left=0, top=0, right=200, bottom=400), None,
                                                        (400, 200), _CLOSE_UP))


if __name__ == "__main__":
    unittest.main()
