from __future__ import annotations

import unittest

import numpy

from sharedkernel.utils.geometry import BoundingBox
from transform.character_prompt import build_character_prompt, shows_whole_figure
from transform.person_compositor import (HeadFit, crop_to_alpha, head_size, largest_component_only,
                                          paste_character, placed_on_canvas, widened, with_faded_cuts)
from transform.person_eraser import dilated
from transform.render_size import render_size
from codex.character_models import AgeGroup, PersonDescription, Sex

_DESCRIPTION = PersonDescription(
        person_index=0,
        sex=Sex.MALE,
        age_group=AgeGroup.ADULT,
        build_description="wysoki mezczyzna",
        outfit="czarna kurtka",
        pose="stoi bokiem",
        facing="w lewo",
)


def _opaque_character(height: int, width: int, value: int = 200) -> numpy.ndarray:
    character = numpy.full((height, width, 4), value, dtype=numpy.uint8)
    character[:, :, 3] = 255
    return character


def _silhouette_of(box: BoundingBox, shape: tuple[int, int] = (200, 200)) -> numpy.ndarray:
    silhouette = numpy.zeros(shape, dtype=bool)
    silhouette[box.top:box.bottom, box.left:box.right] = True
    return silhouette


def _pasted(photo: numpy.ndarray, character: numpy.ndarray, box: BoundingBox,
            silhouette: numpy.ndarray | None = None) -> tuple[numpy.ndarray, numpy.ndarray]:
    return paste_character(photo, character, box, _silhouette_of(box, photo.shape[:2])
                           if silhouette is None else silhouette, margin_ratio=0.0)


class TestPersonCompositor(unittest.TestCase):

    def test_character_takes_the_height_of_the_box(self) -> None:
        placed = placed_on_canvas(_opaque_character(400, 100), BoundingBox(50, 0, 150, 200), (300, 300))
        self.assertEqual(200, placed.drawn_height)

    def test_narrow_character_is_widened_up_to_the_stretch_limit(self) -> None:
        self.assertEqual(130, widened(100, 200, 1.3))

    def test_widening_never_passes_the_box(self) -> None:
        self.assertEqual(110, widened(100, 110, 1.3))

    def test_character_wider_than_the_box_is_not_squeezed(self) -> None:
        self.assertEqual(300, widened(300, 200, 1.3))

    def test_wider_character_keeps_its_proportions_at_the_box_height(self) -> None:
        placed = placed_on_canvas(_opaque_character(100, 200), BoundingBox(200, 0, 300, 200), (300, 600))
        self.assertEqual(400, int(placed.covered[100].sum()))

    def test_pasting_covers_the_box_bottom(self) -> None:
        photo = numpy.zeros((200, 200, 3), dtype=numpy.uint8)
        pasted, _ = _pasted(photo, _opaque_character(100, 50), BoundingBox(50, 50, 100, 150))
        self.assertEqual(200, int(pasted[149, 75, 0]))

    def test_pasting_leaves_the_rest_of_the_photo_untouched(self) -> None:
        photo = numpy.zeros((200, 200, 3), dtype=numpy.uint8)
        pasted, _ = _pasted(photo, _opaque_character(100, 50), BoundingBox(50, 50, 100, 150))
        self.assertEqual(0, int(pasted[10, 10, 0]))

    def test_transparent_character_changes_nothing(self) -> None:
        photo = numpy.full((200, 200, 3), 33, dtype=numpy.uint8)
        character = _opaque_character(100, 50)
        character[:, :, 3] = 0
        pasted, _ = _pasted(photo, character, BoundingBox(50, 50, 100, 150))
        self.assertTrue(numpy.array_equal(photo, pasted))

    def test_character_outside_the_silhouette_is_cut_away(self) -> None:
        photo = numpy.zeros((200, 200, 3), dtype=numpy.uint8)
        box = BoundingBox(50, 50, 100, 150)
        narrow = _silhouette_of(BoundingBox(60, 50, 90, 150))
        _, covered = _pasted(photo, _opaque_character(100, 50), box, narrow)
        self.assertFalse(covered[100, 55])
        self.assertTrue(covered[100, 75])

    def test_top_of_the_character_is_free_of_the_silhouette(self) -> None:
        photo = numpy.zeros((200, 200, 3), dtype=numpy.uint8)
        box = BoundingBox(50, 50, 100, 150)
        narrow = _silhouette_of(BoundingBox(60, 50, 90, 150))
        _, covered = paste_character(photo, _opaque_character(100, 50), box, narrow, margin_ratio=0.0,
                                     free_top_ratio=0.5)
        self.assertTrue(covered[60, 55])
        self.assertFalse(covered[140, 55])

    def test_hidden_character_reports_how_little_of_it_shows(self) -> None:
        placed = placed_on_canvas(_opaque_character(100, 50), BoundingBox(50, 50, 100, 150), (200, 200))
        occluders = numpy.zeros((200, 200), dtype=bool)
        occluders[50:125, :] = True
        self.assertAlmostEqual(0.25, placed.visible_fraction(occluders), places=2)

    def test_visible_height_spans_the_unhidden_rows(self) -> None:
        placed = placed_on_canvas(_opaque_character(100, 50), BoundingBox(50, 50, 100, 150), (200, 200))
        occluders = numpy.zeros((200, 200), dtype=bool)
        occluders[90:, :] = True
        self.assertAlmostEqual(0.4, placed.visible_height(occluders), places=2)

    def test_character_crossing_the_photo_edge_is_clipped_not_shifted(self) -> None:
        photo = numpy.zeros((200, 200, 3), dtype=numpy.uint8)
        box = BoundingBox(150, 100, 200, 200)
        _, covered = _pasted(photo, _opaque_character(100, 100), box, numpy.ones((200, 200), dtype=bool))
        self.assertTrue(covered[150, 199])
        self.assertFalse(covered[150, 120])


def _fit(person_head: BoundingBox, character_head: BoundingBox) -> HeadFit:
    return HeadFit(person_head=person_head, character_head=character_head, allowance=1.0, min_ratio=0.5)


class TestHeadFit(unittest.TestCase):

    def test_head_size_is_the_side_of_a_square_of_equal_area(self) -> None:
        self.assertAlmostEqual(20.0, head_size(BoundingBox(0, 0, 40, 10)))

    def test_big_headed_character_shrinks_to_the_person_head(self) -> None:
        self.assertAlmostEqual(0.5, _fit(BoundingBox(0, 0, 50, 50), BoundingBox(0, 0, 100, 100)).scale(1.0))

    def test_small_headed_character_never_outgrows_the_person(self) -> None:
        self.assertAlmostEqual(1.0, _fit(BoundingBox(0, 0, 100, 100), BoundingBox(0, 0, 20, 20)).scale(1.0))

    def test_shrinking_stops_at_the_minimum_ratio(self) -> None:
        self.assertAlmostEqual(0.5, _fit(BoundingBox(0, 0, 10, 10), BoundingBox(0, 0, 100, 100)).scale(1.0))

    def test_headless_character_keeps_the_height_match(self) -> None:
        self.assertAlmostEqual(0.8, _fit(BoundingBox(0, 0, 50, 50), BoundingBox(0, 0, 0, 0)).scale(0.8))

    def test_shrunk_character_stands_on_the_bottom_of_the_box(self) -> None:
        box = BoundingBox(0, 0, 200, 200)
        fit = _fit(BoundingBox(50, 0, 100, 50), BoundingBox(0, 0, 100, 100))
        placed = placed_on_canvas(_opaque_character(200, 100), box, (200, 300), fit=fit)
        rows = numpy.nonzero(placed.covered.any(axis=1))[0]
        self.assertEqual((100, 199), (int(rows.min()), int(rows.max())))

    def test_character_head_is_centred_over_the_person_head(self) -> None:
        box = BoundingBox(0, 0, 200, 200)
        fit = _fit(BoundingBox(150, 0, 250, 100), BoundingBox(0, 0, 100, 100))
        placed = placed_on_canvas(_opaque_character(200, 100), box, (200, 400), fit=fit)
        columns = numpy.nonzero(placed.covered.any(axis=0))[0]
        self.assertEqual((150, 249), (int(columns.min()), int(columns.max())))

    def test_character_head_stays_inside_the_photo_when_the_person_head_is_at_the_edge(self) -> None:
        box = BoundingBox(0, 0, 200, 200)
        fit = _fit(BoundingBox(0, 0, 60, 100), BoundingBox(0, 0, 100, 100))
        placed = placed_on_canvas(_opaque_character(200, 100), box, (200, 400), fit=fit)
        columns = numpy.nonzero(placed.covered.any(axis=0))[0]
        self.assertEqual((0, placed.drawn_pixels), (int(columns.min()), int(placed.covered.sum())))


class TestFadedCuts(unittest.TestCase):

    def test_side_cut_by_the_render_edge_fades_out(self) -> None:
        character = numpy.zeros((100, 100, 4), dtype=numpy.uint8)
        character[20:100, 0:60, 3] = 255
        faded = with_faded_cuts(character, 0.1, False)
        self.assertEqual((26, 255), (int(faded[50, 0, 3]), int(faded[50, 30, 3])))

    def test_free_side_keeps_its_outline(self) -> None:
        character = numpy.zeros((100, 100, 4), dtype=numpy.uint8)
        character[20:100, 0:60, 3] = 255
        self.assertEqual(255, int(with_faded_cuts(character, 0.1, False)[50, 59, 3]))

    def test_bottom_fades_only_when_asked(self) -> None:
        character = numpy.zeros((100, 100, 4), dtype=numpy.uint8)
        character[20:100, 20:80, 3] = 255
        self.assertEqual((255, 26), (int(with_faded_cuts(character, 0.1, False)[99, 50, 3]),
                                     int(with_faded_cuts(character, 0.1, True)[99, 50, 3])))


class TestLargestComponent(unittest.TestCase):

    def test_detached_blob_is_dropped(self) -> None:
        character = numpy.zeros((100, 100, 4), dtype=numpy.uint8)
        character[10:60, 10:60, 3] = 255
        character[80:90, 80:90, 3] = 255
        kept = largest_component_only(character)
        self.assertEqual(255, int(kept[30, 30, 3]))
        self.assertEqual(0, int(kept[85, 85, 3]))

    def test_single_figure_is_left_alone(self) -> None:
        character = numpy.zeros((100, 100, 4), dtype=numpy.uint8)
        character[10:60, 10:60, 3] = 255
        self.assertTrue(numpy.array_equal(character, largest_component_only(character)))

    def test_fully_transparent_character_survives(self) -> None:
        character = numpy.zeros((10, 10, 4), dtype=numpy.uint8)
        self.assertTrue(numpy.array_equal(character, largest_component_only(character)))


class TestAlphaCropping(unittest.TestCase):

    def test_transparent_margins_are_trimmed(self) -> None:
        character = numpy.zeros((100, 100, 4), dtype=numpy.uint8)
        character[40:60, 45:55, 3] = 255
        self.assertEqual((20, 10), crop_to_alpha(character).shape[:2])

    def test_fully_transparent_character_is_left_alone(self) -> None:
        character = numpy.zeros((10, 10, 4), dtype=numpy.uint8)
        self.assertEqual((10, 10), crop_to_alpha(character).shape[:2])

    def test_trimmed_character_fills_the_box(self) -> None:
        photo = numpy.zeros((200, 200, 3), dtype=numpy.uint8)
        character = numpy.zeros((100, 100, 4), dtype=numpy.uint8)
        character[40:60, 40:60] = 255
        pasted, _ = _pasted(photo, character, BoundingBox(50, 50, 100, 100))
        self.assertEqual(255, int(pasted[99, 75, 0]))


class TestPersonEraser(unittest.TestCase):

    def test_dilation_grows_the_mask(self) -> None:
        mask = numpy.zeros((64, 64), dtype=bool)
        mask[30:34, 30:34] = True
        self.assertGreater(dilated(mask, 0.1).sum(), mask.sum())

    def test_dilation_keeps_the_mask_shape(self) -> None:
        mask = numpy.zeros((64, 64), dtype=bool)
        mask[30:34, 30:34] = True
        self.assertEqual((64, 64), dilated(mask, 0.1).shape)


class TestRenderSize(unittest.TestCase):

    def test_render_size_is_a_multiple_of_sixteen(self) -> None:
        width, height = render_size(333, 777, 1024)
        self.assertEqual(0, width % 16)
        self.assertEqual(0, height % 16)

    def test_tall_box_renders_tall(self) -> None:
        width, height = render_size(200, 600, 1024)
        self.assertGreater(height, width)

    def test_small_box_is_still_rendered_large_enough(self) -> None:
        width, height = render_size(40, 90, 1024)
        self.assertGreaterEqual(min(width, height), 256)


class TestCharacterPrompt(unittest.TestCase):

    def test_prompt_starts_with_the_trained_token(self) -> None:
        self.assertTrue(build_character_prompt(_DESCRIPTION, "bmb16").startswith("bmb16,"))

    def test_prompt_carries_the_pose(self) -> None:
        self.assertIn("stoi bokiem", build_character_prompt(_DESCRIPTION, "bmb16"))

    def test_prompt_carries_the_facing(self) -> None:
        self.assertIn("w lewo", build_character_prompt(_DESCRIPTION, "bmb16"))

    def test_prompt_demands_a_plain_background(self) -> None:
        self.assertIn("plain white background", build_character_prompt(_DESCRIPTION, "bmb16"))

    def test_prompt_forbids_invented_props(self) -> None:
        self.assertIn("no props", build_character_prompt(_DESCRIPTION, "bmb16"))

    def test_cut_off_person_is_drawn_from_the_waist_up(self) -> None:
        prompt = build_character_prompt(_DESCRIPTION, "bmb16", whole_figure=False)
        self.assertIn("upper body", prompt)
        self.assertNotIn("full figure", prompt)


class TestWholeFigure(unittest.TestCase):

    def test_tall_person_inside_the_frame_is_a_whole_figure(self) -> None:
        self.assertTrue(shows_whole_figure(BoundingBox(0, 0, 100, 300), 1000, 1.8))

    def test_person_touching_the_bottom_edge_is_cut_off(self) -> None:
        self.assertFalse(shows_whole_figure(BoundingBox(0, 500, 100, 1000), 1000, 1.8))

    def test_squat_box_is_a_close_up(self) -> None:
        self.assertFalse(shows_whole_figure(BoundingBox(0, 0, 200, 250), 1000, 1.8))


if __name__ == "__main__":
    unittest.main()
