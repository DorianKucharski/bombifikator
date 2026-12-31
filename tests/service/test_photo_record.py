import unittest

from service.photo_record import PhotoFailure, PhotoRecord, PhotoStatus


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


if __name__ == "__main__":
    unittest.main()
