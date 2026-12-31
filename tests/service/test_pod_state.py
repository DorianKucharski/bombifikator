import unittest

from service.pod_state import PodPhase, PodReport, observed_status


class TestObservedStatus(unittest.TestCase):
    def test_no_container_and_no_photo_means_asleep_even_after_a_ready_report(self) -> None:
        status = observed_status(PodReport(PodPhase.READY, 10.0), 0, 0, 300)
        self.assertEqual(PodPhase.ASLEEP, status.phase)

    def test_waiting_photo_without_container_waits_for_gpu(self) -> None:
        self.assertEqual(PodPhase.WAITING_FOR_GPU, observed_status(None, 0, 1, 300).phase)

    def test_new_container_is_not_shown_with_the_sleep_report_of_the_previous_one(self) -> None:
        status = observed_status(PodReport(PodPhase.ASLEEP, 10.0), 1, 1, 300)
        self.assertEqual(PodPhase.WAITING_FOR_GPU, status.phase)

    def test_loading_shows_the_step(self) -> None:
        status = observed_status(PodReport(PodPhase.LOADING, 10.0, 2, 6), 1, 1, 300)
        self.assertEqual((PodPhase.LOADING, 2, 6, None), (status.phase, status.step, status.steps, status.sleeps_at))

    def test_idle_ready_pod_tells_when_it_falls_asleep(self) -> None:
        self.assertEqual(310.0, observed_status(PodReport(PodPhase.READY, 10.0), 1, 0, 300).sleeps_at)

    def test_working_pod_has_no_sleep_time(self) -> None:
        self.assertIsNone(observed_status(PodReport(PodPhase.WORKING, 10.0), 1, 0, 300).sleeps_at)


if __name__ == "__main__":
    unittest.main()
