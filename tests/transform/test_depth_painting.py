from __future__ import annotations

import dataclasses
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy

from scripts.headgear_mask_report import edge_counts
from sharedkernel.config_provider import ConfigProvider
from sharedkernel.utils.geometry import BoundingBox
from transform.character_prompt import CLOSE_UP_PHRASE, CloseUpRule, depth_framing
from transform.depth_painting import (control_image, found_head, head_dome, head_region, lifted, matted,
                                      owned_by_nearer, paint_mask, softened_within)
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


_ROUNDED = dataclasses.replace(_CONFIG, rounded_headroom=True)
_STRAIGHT_LIMIT = 12
_NEARER_PERSON = BoundingBox(left=90, top=90, right=210, bottom=590)
_NEARER_HEAD = BoundingBox(left=120, top=90, right=180, bottom=150)
_FARTHER_HEAD_ZONE = numpy.s_[30:140, 80:140]


def _person_with_shoulders() -> numpy.ndarray:
    rows, columns = numpy.ogrid[:700, :300]
    head = (rows - 120) ** 2 + (columns - 150) ** 2 <= 30 ** 2
    neck = (rows >= 140) & (rows < 150) & (columns >= 138) & (columns < 162)
    body = (rows >= 150) & (rows < _NEARER_PERSON.bottom) & (columns >= _NEARER_PERSON.left) & (
            columns < _NEARER_PERSON.right)
    return head | neck | body


def _longest_straight_run(mask: numpy.ndarray) -> int:
    padded = numpy.pad(mask > 0, 1, mode="edge")
    inside = padded[1:-1, 1:-1]
    sides = (inside & ~padded[1:-1, :-2], inside & ~padded[1:-1, 2:])
    caps = (inside & ~padded[:-2, 1:-1], inside & ~padded[2:, 1:-1])
    lines = [edge[:, column] for edge in sides for column in range(edge.shape[1])]
    lines += [edge[row] for edge in caps for row in range(edge.shape[0])]
    return max((_longest_true_run(line) for line in lines), default=0)


def _longest_true_run(line: numpy.ndarray) -> int:
    changes = numpy.flatnonzero(numpy.diff(numpy.concatenate(([0], line.astype(numpy.int8), [0]))))
    return int((changes[1::2] - changes[::2]).max(initial=0))


def _nearer_mask(config: DepthPaintingConfig) -> numpy.ndarray:
    return paint_mask(_person_with_shoulders(), _NEARER_PERSON, _NEARER_HEAD, config)


_COMMITTED = ConfigProvider.from_file(Path("config/config.toml"))
_DEFAULT = DepthPaintingConfig.from_config_provider(_COMMITTED)
_GEAR = dataclasses.replace(_DEFAULT, character_headgear_mask=True)


class TestHeadgear(unittest.TestCase):

    def test_default_preserves_the_original_strip_byte_for_byte(self) -> None:
        self.assertFalse(_DEFAULT.character_headgear_mask)
        silhouette = _person_with_shoulders()
        expected = _column_strip_mask(silhouette, _NEARER_PERSON, _NEARER_HEAD)
        actual = paint_mask(silhouette, _NEARER_PERSON, _NEARER_HEAD, _DEFAULT, "tytus-bomba")
        self.assertEqual(expected.tobytes(), actual.tobytes())

    def test_environment_enables_the_switch(self) -> None:
        with patch.dict("os.environ", BOMBIFIKATOR_TRANSFORM_DEPTH_PAINTING_CHARACTER_HEADGEAR_MASK="true"):
            self.assertTrue(DepthPaintingConfig.from_config_provider(_COMMITTED).character_headgear_mask)

    def test_gear_is_centred_on_the_head_and_ends_at_the_chin(self) -> None:
        empty = numpy.zeros((400, 200), dtype=bool)
        for slug, width, height in (("tytus-bomba", 52, 112), ("sultan-kosmitow", 62, 140),
                                    ("faraon-onanhutep", 76, 105)):
            rows, columns = numpy.where(paint_mask(empty, _PERSON, _HEAD, _GEAR, slug))
            self.assertEqual((90 - width // 2, 90 + width // 2), (columns.min(), columns.max() + 1))
            self.assertEqual((150 - height, 150), (rows.min(), rows.max() + 1))

    def test_gear_clips_at_the_top_left_without_wrapping(self) -> None:
        empty = numpy.zeros((100, 100), dtype=bool)
        head = BoundingBox(0, 0, 40, 40)
        mask = paint_mask(empty, head, head, _GEAR, "sultan-kosmitow")
        self.assertTrue(mask[0, 0])
        self.assertFalse(mask[-1].any() or mask[:, -1].any())

    def test_extra_pixels_cannot_claim_a_nearer_silhouette(self) -> None:
        near = numpy.zeros_like(_silhouette())
        near[50:60, 80:90] = True
        far, front = owned_by_nearer((_silhouette(), near))
        self.assertTrue(paint_mask(far, _PERSON, _HEAD, _GEAR, "tytus-bomba")[near].all())
        self.assertFalse(paint_mask(far, _PERSON, _HEAD, _GEAR, "tytus-bomba", front)[near].any())

    def test_torpeda_keeps_the_original_mask(self) -> None:
        actual = paint_mask(_silhouette(), _PERSON, _HEAD, _GEAR, "chorazy-torpeda")
        self.assertEqual(actual.tobytes(), _column_strip_mask(_silhouette(), _PERSON, _HEAD).tobytes())

    def test_window_reaches_beyond_the_usual_context_to_include_the_gear(self) -> None:
        mask = paint_mask(_silhouette(), _PERSON, _HEAD, _GEAR, "sultan-kosmitow")
        window = inpaint_window(_PERSON, mask.shape, 0.2, 1328, mask)
        self.assertEqual(10, window.region.top)

    def test_report_counts_only_foreground_contacts_that_leave_the_boundary(self) -> None:
        old = numpy.zeros((7, 7), dtype=bool)
        old[2:5, 2:5] = True
        new = old.copy()
        new[1, 2:5] = True
        foreground = numpy.zeros_like(old)
        foreground[2:5, 3] = True
        self.assertEqual((2, 1), edge_counts(old, new, foreground))
        self.assertEqual((2, 0), edge_counts(old, old, foreground))


class TestRoundedHeadroom(unittest.TestCase):

    def test_the_rounded_headroom_switch_is_off_by_default(self) -> None:
        self.assertFalse(_CONFIG.rounded_headroom)

    def test_switched_off_a_person_with_shoulders_gets_the_column_strip_byte_for_byte(self) -> None:
        expected = _column_strip_mask(_person_with_shoulders(), _NEARER_PERSON, _NEARER_HEAD)
        actual = _nearer_mask(_CONFIG)
        self.assertEqual(expected.dtype, actual.dtype)
        self.assertEqual(expected.tobytes(), actual.tobytes())

    def test_the_column_strip_cuts_a_farther_head_on_a_straight_line(self) -> None:
        cut = _nearer_mask(_CONFIG)[_FARTHER_HEAD_ZONE]
        self.assertGreater(_longest_straight_run(cut), _STRAIGHT_LIMIT)

    def test_the_rounded_headroom_has_no_straight_edge_over_a_farther_head(self) -> None:
        cut = _nearer_mask(_ROUNDED)[_FARTHER_HEAD_ZONE]
        self.assertLessEqual(_longest_straight_run(cut), _STRAIGHT_LIMIT)

    def test_the_mask_still_reaches_above_the_head_by_the_headroom(self) -> None:
        mask = _nearer_mask(_ROUNDED)
        rise = int(_NEARER_PERSON.height * _CONFIG.headroom_ratio)
        self.assertTrue(mask[90 - rise + 2, 150])
        self.assertFalse(mask[90 - rise - 8, 150])

    def test_the_grown_silhouette_is_kept(self) -> None:
        grown = grown_around(_person_with_shoulders(), _NEARER_PERSON, _CONFIG.mask_growth_ratio)
        self.assertTrue(numpy.all(_nearer_mask(_ROUNDED) >= grown))

    def test_the_raised_shoulders_do_not_fill_the_sides_of_the_face(self) -> None:
        grown = grown_around(_person_with_shoulders(), _NEARER_PERSON, _CONFIG.mask_growth_ratio)
        mask = _nearer_mask(_ROUNDED)
        numpy.testing.assert_array_equal(grown[_NEARER_HEAD.top + _NEARER_HEAD.height // 2:],
                                         mask[_NEARER_HEAD.top + _NEARER_HEAD.height // 2:])

    def test_the_headroom_never_reaches_past_the_head_columns(self) -> None:
        grown = grown_around(_person_with_shoulders(), _NEARER_PERSON, _CONFIG.mask_growth_ratio)
        added = (_nearer_mask(_ROUNDED) > 0) & (grown == 0)
        self.assertFalse(added[:, :_NEARER_HEAD.left].any())
        self.assertFalse(added[:, _NEARER_HEAD.right:].any())

    def test_a_flat_head_box_gets_a_round_dome_instead_of_a_flat_sliver(self) -> None:
        head = BoundingBox(left=20, top=200, right=280, bottom=240)
        dome = head_dome(head, 30, (500, 300))
        self.assertTrue(dome[head.top + head.width // 2 - 2, 150])
        self.assertFalse(dome[head.top + head.width // 2 + 2, 150])
        self.assertTrue(dome[head.top - 30 - head.width // 2 + 2, 150])

    def test_the_dome_is_widest_at_the_top_of_the_head(self) -> None:
        dome = head_dome(_NEARER_HEAD, 50, (700, 300))
        widths = dome.sum(axis=1)
        self.assertEqual(_NEARER_HEAD.width, widths.max())
        self.assertEqual(_NEARER_HEAD.width, widths[_NEARER_HEAD.top])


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
