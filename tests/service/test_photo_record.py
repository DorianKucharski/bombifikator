import unittest

from service.photo_record import LONGEST_SILENCE_SECONDS, PhotoFailure, PhotoRecord, PhotoStatus


class TestPhotoRecord(unittest.TestCase):
    def test_record_survives_the_round_trip_through_a_dict(self) -> None:
        record = PhotoRecord.created("0" * 16, 1.0).failed(PhotoFailure.NO_PEOPLE, 2.0)
        self.assertEqual(record, PhotoRecord.from_dict(record.to_dict()))

    def test_finishing_adds_one_version(self) -> None:
        record = PhotoRecord.created("0" * 16, 1.0).painting(2, 3, 2.0).finished(3.0)
        self.assertEqual((PhotoStatus.DONE, 1), (record.status, record.versions))

    def test_queueing_again_keeps_versions_and_clears_the_failure(self) -> None:
        failed = PhotoRecord.created("0" * 16, 1.0).finished(2.0).failed(PhotoFailure.INTERNAL, 3.0)
        again = failed.queued_again(4.0)
        self.assertEqual((1, None, True), (again.versions, again.failure, again.is_running))

    def test_photo_left_by_a_lost_pod_counts_as_failed(self) -> None:
        painting = PhotoRecord.created("0" * 16, 1.0).painting(1, 2, 2.0)
        self.assertTrue(painting.settled(2.0 + LONGEST_SILENCE_SECONDS).is_running)
        self.assertEqual(PhotoFailure.INTERNAL, painting.settled(3.0 + LONGEST_SILENCE_SECONDS).failure)

    def test_finished_photo_stays_finished_after_a_long_time(self) -> None:
        finished = PhotoRecord.created("0" * 16, 1.0).finished(2.0)
        self.assertEqual(finished, finished.settled(3.0 + LONGEST_SILENCE_SECONDS))


if __name__ == "__main__":
    unittest.main()
