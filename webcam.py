"""Interactive laptop capture for the Palmimo lesson grader."""

import json
import logging
import math
import os
import select
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

from lessons import AUTO, LESSONS
from sign_recognition import AttemptRecorder

LOGGER = logging.getLogger("palmimo_jsl.webcam")
WINDOW = "Palmimo | Webcam practice"


class PreviewClosed(Exception):
    """The learner quit or closed the camera window."""


@contextmanager
def terminal_shortcuts():
    """Read single keys from the launching Terminal while keeping Ctrl+C active."""
    if os.name != "posix" or not sys.stdin.isatty():
        yield lambda: b""
        return

    import termios
    import tty

    fd = sys.stdin.fileno()
    original = termios.tcgetattr(fd)

    def read_keys():
        if select.select([fd], [], [], 0)[0]:
            return os.read(fd, 1024)
        return b""

    try:
        tty.setcbreak(fd, termios.TCSANOW)
        yield read_keys
    finally:
        termios.tcsetattr(fd, termios.TCSANOW, original)


class WebcamPreview:
    def __init__(self, cv2, camera, read_keys):
        self.cv2 = cv2
        self.camera = camera
        self.read_keys = read_keys
        self.consumer = None

    def add_consumer(self, callback):
        self.consumer = callback

    def show(self, message):
        cv2 = self.cv2
        ok, image = self.camera.read()
        if not ok or image is None:
            raise RuntimeError("Webcam stopped delivering frames. Check camera permission and device selection.")
        self.consumer(image, time.monotonic())
        # Mirror and annotate only the local preview. The grader receives clean camera frames.
        preview = cv2.flip(image, 1)
        cv2.rectangle(preview, (0, 0), (preview.shape[1], 48), (30, 30, 30), -1)
        cv2.putText(preview, message, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        cv2.imshow(WINDOW, preview)
        key = cv2.waitKey(1) & 0xff
        typed = self.read_keys().lower()
        if (key in (27, ord("q"), ord("Q")) or b"q" in typed or b"\x1b" in typed
                or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1):
            raise PreviewClosed
        if key in (10, 13) or any(ch in typed for ch in (b" ", b"\n", b"\r")):
            return ord(" ")
        return key

    def timed_preview(self, seconds, label):
        end = time.monotonic() + seconds
        while (remaining := end - time.monotonic()) > 0:
            self.show(f"{label}  {math.ceil(remaining)}")


def open_camera(cv2, index):
    camera = cv2.VideoCapture(index)
    if camera.isOpened():
        return camera
    camera.release()

    if sys.platform == "darwin" and sys.stdin.isatty():
        # AVFoundation can return before the user answers its first access prompt.
        input(f"Webcam {index} hasn't opened. If macOS asks for camera access, click Allow. "
              "Then press Return here to retry (Ctrl+C to quit): ")
        camera = cv2.VideoCapture(index)
        if camera.isOpened():
            return camera
        camera.release()

    permission_hint = ("Check System Settings → Privacy & Security → Camera for Terminal or your IDE."
                       if sys.platform == "darwin" else "Check camera permission for your terminal or IDE.")
    raise RuntimeError(f"Could not open webcam {index}. {permission_hint} "
                       "Close other camera apps or try a different --camera-index.")


def run_webcam(index, seconds, lesson, grader, feedback_lines):
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("Install the laptop dependency with python -m pip install 'opencv-python>=4,<5'.") from exc

    camera = open_camera(cv2, index)
    worker = ThreadPoolExecutor(max_workers=1)
    try:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        with terminal_shortcuts() as read_keys:
            preview = WebcamPreview(cv2, camera, read_keys)
            recorder = AttemptRecorder(preview)
            target = "Any of 6 signs" if lesson == AUTO else LESSONS[lesson].english_name
            status = f"{target} | SPACE: start   Q: quit" if grader else "Preview only | Q: quit"
            if grader:
                if lesson != AUTO:
                    print(f"{lesson} — {LESSONS[lesson].instruction}", flush=True)
                print("Frame your face, hands and chest. Press Space or Return to start one attempt. Q quits.",
                      flush=True)
            else:
                print("Camera preview only. Restart with an OpenAI API key to grade a sign.", flush=True)
            previous_waiting = None
            attempt = 0
            while True:
                if preview.show(status) != ord(" ") or grader is None:
                    continue
                attempt += 1
                LOGGER.info("Starting webcam attempt %d. Sign after the countdown.", attempt)
                frames = recorder.capture(seconds, cue=lambda: preview.timed_preview(3, "Get ready"),
                                          wait=lambda duration: preview.timed_preview(duration, "Sign now"))
                request = worker.submit(grader, frames)
                while not request.done():
                    preview.show("Checking your sign...")
                try:
                    result = request.result()
                except RuntimeError as exc:
                    LOGGER.error("Assessment failed: %s", exc)
                    status = "Grading error (see terminal) | SPACE: retry   Q: quit"
                    print("Ready to retry. Press Space or Return.", flush=True)
                    continue
                lines = feedback_lines(result, previous_waiting if result.verdict == "waiting" else None)
                reply = " ".join(text for text, _ in lines)
                previous_waiting = reply if result.verdict == "waiting" else None
                print(f"{result.verdict} | {result.sign or '—'} | {reply}", flush=True)
                status = result.verdict
                if result.sign:
                    reaction = LESSONS[result.sign]
                    print(f"Simulated reaction: {reaction.expression}, {reaction.motion} {reaction.look_pose or ''}",
                          flush=True)
                    status = f"{reaction.english_name} | {reaction.expression} {reaction.motion}"
                print(json.dumps(result.checks, ensure_ascii=False), flush=True)
                status += " | SPACE: again   Q: quit"
                print("Ready for the next attempt. Press Space or Return.", flush=True)
    except PreviewClosed:
        pass
    finally:
        camera.release()
        worker.shutdown(wait=False, cancel_futures=True)
        cv2.destroyAllWindows()
