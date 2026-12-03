import threading
import time

from fotoviewer.services.gpu import WAITING_PHASE, exclusive_gpu


def _wait_until(condition, timeout=5):
    deadline = time.time() + timeout
    while not condition():
        assert time.time() < deadline, "timed out"
        time.sleep(0.01)


def test_free_lock_is_taken_without_waiting_phase():
    lock = threading.Lock()
    status = {"phase": "starting"}
    with exclusive_gpu(lock, status):
        assert lock.locked()
        assert status["phase"] == "starting"
    assert not lock.locked()


def test_busy_lock_reports_waiting_until_released():
    lock = threading.Lock()
    lock.acquire()
    status = {"phase": "starting"}
    entered = threading.Event()

    def job():
        with exclusive_gpu(lock, status):
            entered.set()

    thread = threading.Thread(target=job)
    thread.start()
    _wait_until(lambda: status["phase"] == WAITING_PHASE)
    assert not entered.is_set()

    lock.release()
    thread.join(5)
    assert entered.is_set()
    assert not lock.locked()


def test_lock_is_released_on_error():
    lock = threading.Lock()
    try:
        with exclusive_gpu(lock, {}):
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    assert not lock.locked()


def test_no_lock_means_no_coordination():
    with exclusive_gpu(None, {}):
        pass
