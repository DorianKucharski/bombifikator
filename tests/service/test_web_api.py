import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from fastapi.testclient import TestClient

from service.photo_library import PhotoLibrary
from service.photo_record import LONGEST_SILENCE_SECONDS, PhotoRecord
from service.pod_state import PodPhase, PodStatus
from service.web_api import MAX_PHOTO_BYTES, ServiceBackend, create_web_api

JPEG = b"\xff\xd8\xff\xe0photo"


class TestWebApi(unittest.TestCase):
    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.library = PhotoLibrary(Path(directory.name))
        self.started: list[str] = []
        self.live: dict[str, dict] = {}
        self.wake = Mock()
        self.now = 5.0
        self.client = TestClient(create_web_api(ServiceBackend(
                library=self.library, storage=Mock(), live_records=self.live, start_transform=self.started.append,
                wake_pod=self.wake, pod_status=lambda: PodStatus(PodPhase.ASLEEP), clock=lambda: self.now)))
        self.client.headers["Authorization"] = f"Bearer {self.library.access_key()}"

    def _added(self) -> str:
        return self.client.post("/api/photos", content=JPEG).json()["photo_id"]

    def _finished(self, photo_id: str) -> None:
        record = PhotoRecord.from_dict(self.live[photo_id]).finished(9.0)
        self.library.version_path(photo_id, 1).write_bytes(JPEG + b"painted")
        self.library.save(record)
        self.live[photo_id] = record.to_dict()

    def test_every_route_refuses_a_wrong_key(self) -> None:
        for headers in ({"Authorization": "Bearer wrong"}, {"Authorization": ""}):
            for path in ("/api/pod", "/api/photos", f"/api/photos/{'0' * 16}/original"):
                self.assertEqual(401, self.client.get(path, headers=headers).status_code)

    def test_access_key_stays_the_same_after_a_restart(self) -> None:
        self.assertEqual(self.library.access_key(), self.library.access_key())

    def test_pod_status_is_shown_without_starting_the_pod(self) -> None:
        self.assertEqual("asleep", self.client.get("/api/pod").json()["phase"])
        self.wake.assert_not_called()

    def test_added_photo_is_stored_and_started_once(self) -> None:
        photo_id = self._added()
        self.assertEqual([photo_id], self.started)
        self.assertEqual(JPEG, self.client.get(f"/api/photos/{photo_id}/original").content)

    def test_other_formats_and_oversized_photos_are_refused(self) -> None:
        self.assertEqual(415, self.client.post("/api/photos", content=b"GIF89a").status_code)
        oversized = JPEG + b"0" * MAX_PHOTO_BYTES
        self.assertEqual(413, self.client.post("/api/photos", content=oversized).status_code)
        self.assertEqual([], self.started)

    def test_another_version_waits_until_the_running_one_ends(self) -> None:
        photo_id = self._added()
        self.assertEqual(409, self.client.post(f"/api/photos/{photo_id}/versions").status_code)
        self._finished(photo_id)
        self.assertEqual(202, self.client.post(f"/api/photos/{photo_id}/versions").status_code)
        self.assertEqual([photo_id, photo_id], self.started)

    def test_finished_photo_shows_its_painted_version(self) -> None:
        photo_id = self._added()
        self._finished(photo_id)
        self.assertEqual(1, self.client.get(f"/api/photos/{photo_id}").json()["versions"])
        self.assertEqual(JPEG + b"painted", self.client.get(f"/api/photos/{photo_id}/versions/1").content)
        self.assertEqual(404, self.client.get(f"/api/photos/{photo_id}/versions/2").status_code)

    def test_photo_left_by_a_lost_pod_can_be_tried_again(self) -> None:
        photo_id = self._added()
        self.now += LONGEST_SILENCE_SECONDS + 1
        self.assertEqual("failed", self.client.get("/api/photos").json()[0]["status"])
        self.assertEqual(202, self.client.post(f"/api/photos/{photo_id}/versions").status_code)
        self.assertEqual([photo_id, photo_id], self.started)

    def test_removed_photo_disappears_from_the_list(self) -> None:
        photo_id = self._added()
        self._finished(photo_id)
        self.assertEqual(204, self.client.delete(f"/api/photos/{photo_id}").status_code)
        self.assertEqual([], self.client.get("/api/photos").json())

    def test_path_outside_the_library_is_not_a_photo(self) -> None:
        self.assertEqual(404, self.client.get("/api/photos/..%2F..%2Faccess_key").status_code)
        self.assertEqual(404, self.client.get("/api/photos/access_key/original").status_code)


if __name__ == "__main__":
    unittest.main()
