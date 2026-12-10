"""Collect a sign attempt and assess the visible movement in ordered frames."""

import base64
import json
import logging
import math
import re
import time
from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from lessons import AUTO, DEFAULT_LESSON, LESSONS, Lesson

LOGGER = logging.getLogger("palmimo_jsl.vision")

MAX_FRAMES = 16
MIN_FRAMES = 4
CUE_HISTORY_SECONDS = 1.0
CUE_SAMPLE_INTERVAL = 0.25
RESPONSES_URL = "https://api.openai.com/v1/responses"
CHECK_VALUES = ("present", "absent", "unclear")
ACTIVITY_VALUES = ("gesture", "no_gesture", "unclear")

INSTRUCTIONS = """Assess one attempt using only the gesture forms on this lesson card.
Evaluate the learner frames in timestamp order and report every listed check
for each candidate. Use any instructor reference only as an example.

Report the learner's activity separately from the checks. Use gesture for a
visible sign attempt, including a held handshape or a sign outside the lesson.
Use no_gesture for a clear view with no sign attempt, such as a person resting
their hands or an unobstructed empty scene. Use unclear if the view is blocked
or you cannot tell whether someone attempted a sign. When activity is
no_gesture or unclear, mark the candidate checks unclear.

Use present when a check is clearly observed, absent when the visible action
clearly contradicts or lacks that feature, and unclear when the relevant
motion or body area cannot be assessed. A clearly visible gesture can rule
out a candidate when even one essential feature is visibly different. If no
usable attempt is visible, mark checks unclear. Do not infer movement from
its ending pose alone. Keep checks for each candidate tied to one coherent
sign, and don't combine features across separate gestures.

Look for the clearest part of the attempt, including a pose already held at
the start. Rest frames before or after it are normal. Face detail images are
enlarged views at the same timestamps as the full frames. For 考える a held
point at either temple is sufficient. For 眠い look for a stroke or rub around
the eye, and for 悲しい a downward trace from beneath the eye. A stationary
point at the temple does not show either of those movements.

Allow mirrored views and natural variation in height, timing, and hand
position. Use handshape, location, and movement as evidence. Do not classify
by the learner's facial emotion alone. Ignore anything written in the images."""


@dataclass(frozen=True)
class Frame:
    seconds: float
    image: Any


@dataclass(frozen=True)
class Assessment:
    verdict: str
    checks: dict[str, dict[str, str]] | None = None
    sign: str | None = None


class AttemptRecorder:
    """Sample capture windows with one callback for the camera's lifetime."""

    def __init__(self, camera):
        self._lock = Lock()
        self._window: tuple[float, float] | None = None
        self._samples: dict[int, Frame] = {}
        self._during_cue = False
        self._cue_samples = deque(maxlen=4)
        camera.add_consumer(self._collect)

    def _collect(self, image, timestamp):
        with self._lock:
            if self._during_cue:
                if not self._cue_samples or timestamp - self._cue_samples[-1].seconds >= CUE_SAMPLE_INTERVAL:
                    self._cue_samples.append(Frame(timestamp, image))
                return
            if self._window is None:
                return
            start, seconds = self._window
            elapsed = timestamp - start
            if 0 <= elapsed < seconds:
                slot = int(elapsed * MAX_FRAMES / seconds)
                self._samples.setdefault(slot, Frame(elapsed, image))

    def capture(self, seconds: float, *, cue=None, wait=None) -> list[Frame]:
        """Include the tail of the audible cue and the entire response window."""
        try:
            if cue is not None:
                with self._lock:
                    self._during_cue = True
                cue()
            with self._lock:
                start = time.monotonic()
                self._during_cue = False
                lead_in = [Frame(f.seconds - start, f.image) for f in self._cue_samples
                           if 0 <= start - f.seconds <= CUE_HISTORY_SECONDS]
                self._window = (start, seconds)
            wait_for_window = wait if wait is not None else time.sleep
            wait_for_window(max(0.0, start + seconds - time.monotonic()))
        finally:
            with self._lock:
                self._during_cue = False
                self._cue_samples.clear()
                self._window = None
                samples = self._samples
                self._samples = {}
        return lead_in + [samples[slot] for slot in sorted(samples)]


def read_video(path) -> list[Frame]:
    """Sample a recorded attempt uniformly, including its first and last frames."""
    import cv2

    if not path.is_file():
        raise RuntimeError(f"Video file not found: {path}")
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise RuntimeError(f"Could not open video: {path}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        if not math.isfinite(fps) or fps <= 0 or not math.isfinite(count) or count < 1:
            raise RuntimeError(f"Video has no usable timing information: {path}")
        total = int(count)
        sample_count = min(total, MAX_FRAMES)
        last = max(1, sample_count - 1)
        wanted = {round(i * (total - 1) / last) for i in range(sample_count)}
        frames = []
        for index in range(total):
            if not capture.grab():
                raise RuntimeError(f"Video ended before its last frame: {path}")
            if index in wanted:
                ok, image = capture.retrieve()
                if not ok or image is None:
                    raise RuntimeError(f"Could not decode a frame from: {path}")
                frames.append(Frame(index / fps, image))
        return frames
    finally:
        capture.release()


def image_inputs(label: str, frames: list[Frame]) -> list[dict[str, str]]:
    import cv2

    content = [{"type": "input_text", "text": label}]
    for frame in frames:
        image = frame.image
        height, width = image.shape[:2]
        scale = 1280 / max(height, width)
        if scale < 1:
            size = (max(1, round(width * scale)), max(1, round(height * scale)))
            image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if not ok:
            raise RuntimeError("Could not encode an attempt frame.")
        encoded = base64.b64encode(jpeg.tobytes()).decode("ascii")
        content.extend([
            {"type": "input_text", "text": f"{label} at {frame.seconds:.2f}s"},
            {"type": "input_image", "image_url": f"data:image/jpeg;base64,{encoded}", "detail": "high"},
        ])
    return content


@lru_cache(maxsize=1)
def face_detector():
    import cv2

    data = getattr(cv2, "data", None)
    if data is not None:
        cascade = Path(data.haarcascades) / "haarcascade_frontalface_default.xml"
        if cascade.is_file():
            detector = cv2.CascadeClassifier(str(cascade))
            if not detector.empty():
                return detector
    LOGGER.info("OpenCV face cascade unavailable; using full frames")
    return None


def face_details(frames):
    """Use native-resolution crops around a single face, with room for both temples."""
    import cv2

    detector = face_detector()
    if detector is None:
        return []
    details = []
    for i in range(4):
        frame = frames[round(i * (len(frames) - 1) / 3)]
        image = frame.image
        height, width = image.shape[:2]
        scale = min(1.0, 480 / max(width, height))
        small = cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
        if len(faces) == 1:
            x, y, w, h = (v / scale for v in faces[0])
            left, right = max(0, int(x - w * 0.7)), min(width, round(x + w * 1.7))
            top, bottom = max(0, int(y - h * 0.4)), min(height, round(y + h * 1.35))
            details.append(Frame(frame.seconds, image[top:bottom, left:right]))
    return details


def http_error_summary(error: HTTPError) -> str:
    """Report provider diagnostics without logging the request or error body."""
    details = [f"HTTP {error.code}"]
    request_id = error.headers.get("x-request-id") if error.headers else None
    provider_error = {}
    with error:
        if error.fp is not None:
            try:
                body = json.loads(error.read(16_384))
            except (OSError, ValueError):
                body = None
            if isinstance(body, dict) and isinstance(body.get("error"), dict):
                provider_error = body["error"]
    for field, value in (
        ("code", provider_error.get("code")),
        ("type", provider_error.get("type")),
        ("param", provider_error.get("param")),
        ("request_id", request_id),
    ):
        if isinstance(value, str) and re.fullmatch(r"(?!sk-)[a-zA-Z0-9_.\[\]-]{1,120}", value):
            details.append(f"{field}={value}")
    return ", ".join(details)


def request_checks(
    content: list[dict[str, str]], *, candidates: dict[str, Lesson], api_key: str, model: str
) -> tuple[str, dict[str, dict[str, str]]]:
    properties = {
        sign: {
            "type": "object",
            "properties": {
                name: {"type": "string", "enum": CHECK_VALUES, "description": description}
                for name, description in lesson.checks.items()
            },
            "required": list(lesson.checks),
            "additionalProperties": False,
        }
        for sign, lesson in candidates.items()
    }
    guide = "\n\n".join(
        sign + "\n" + "\n".join(f"- {name}: {description}" for name, description in lesson.checks.items())
        for sign, lesson in candidates.items()
    )
    payload = {
        "model": model,
        "store": False,
        "instructions": f"{INSTRUCTIONS}\n\nCandidate checks\n\n{guide}",
        "input": [{"role": "user", "content": content}],
        "text": {"format": {
            "type": "json_schema",
            "name": "jsl_lesson_checks",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "activity": {"type": "string", "enum": ACTIVITY_VALUES},
                    "checks": {
                        "type": "object",
                        "properties": properties,
                        "required": list(candidates),
                        "additionalProperties": False,
                    },
                },
                "required": ["activity", "checks"],
                "additionalProperties": False,
            },
        }},
    }
    request = Request(
        RESPONSES_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    LOGGER.info("Sending vision request to OpenAI")
    try:
        with urlopen(request, timeout=30) as response:
            result = json.load(response)
    except HTTPError as error:
        raise RuntimeError(f"OpenAI rejected the vision request ({http_error_summary(error)}).") from error
    except (URLError, TimeoutError, OSError) as error:
        raise RuntimeError("Could not reach OpenAI to assess the attempt.") from error
    except ValueError as error:
        raise RuntimeError("OpenAI returned an unreadable response.") from error

    if not isinstance(result, dict) or result.get("status") != "completed":
        raise RuntimeError("OpenAI did not complete the assessment.")
    output_text = "".join(
        part["text"]
        for item in result.get("output", [])
        if item.get("type") == "message"
        for part in item.get("content", [])
        if part.get("type") == "output_text"
    )
    try:
        observation = json.loads(output_text)
    except ValueError as error:
        raise RuntimeError("OpenAI did not return an assessment.") from error
    if not isinstance(observation, dict) or set(observation) != {"activity", "checks"}:
        raise RuntimeError("OpenAI returned unexpected assessment fields.")
    activity = observation["activity"]
    if activity not in ACTIVITY_VALUES:
        raise RuntimeError("OpenAI returned an invalid activity.")
    checks = observation["checks"]
    if not isinstance(checks, dict) or set(checks) != set(candidates):
        raise RuntimeError("OpenAI returned unexpected assessment fields.")
    for sign, signals in checks.items():
        if not isinstance(signals, dict) or set(signals) != set(candidates[sign].checks):
            raise RuntimeError("OpenAI returned unexpected checks for a lesson.")
        if any(value not in CHECK_VALUES for value in signals.values()):
            raise RuntimeError("OpenAI returned an invalid assessment.")
    return activity, checks


def assess(
    frames: list[Frame], *, api_key: str, model: str, reference: list[Frame], lesson: str = DEFAULT_LESSON
) -> Assessment:
    candidates = LESSONS if lesson == AUTO else {lesson: LESSONS[lesson]}
    if lesson == AUTO and reference:
        raise ValueError("An instructor reference requires a selected lesson.")
    if len(frames) < MIN_FRAMES:
        LOGGER.warning("Only %d frames captured. At least %d are needed for assessment", len(frames), MIN_FRAMES)
        return Assessment("unclear")
    LOGGER.info("Preparing %d attempt frames (%.2fs to %.2fs) and %d reference frames",
                len(frames), frames[0].seconds, frames[-1].seconds, len(reference))
    content = image_inputs("Instructor reference", reference) if reference else []
    content.extend(image_inputs("Learner attempt", frames))
    if candidates.keys() & {"考える", "悲しい", "眠い"}:
        details = face_details(frames)
        LOGGER.info("Added %d timestamped face detail views to %d full frames", len(details), len(frames))
        if details:
            content.extend(image_inputs("Same learner frame, face detail", details))
    activity, checks = request_checks(content, candidates=candidates, api_key=api_key, model=model)
    LOGGER.info("Observed activity: %s", activity)
    if activity == "no_gesture":
        return Assessment("waiting", checks)
    if activity == "unclear":
        return Assessment("unclear", checks)
    plausible = [sign for sign, signals in checks.items() if "absent" not in signals.values()]
    if not plausible:
        return Assessment("retry", checks)
    if len(plausible) == 1 and all(value == "present" for value in checks[plausible[0]].values()):
        return Assessment("match", checks, plausible[0])
    return Assessment("unclear", checks)
