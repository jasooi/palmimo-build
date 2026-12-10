"""Practise signs on Palmimo or grade a recorded clip."""

import argparse
import faulthandler
import getpass
import json
import logging
import os
import signal
import sys
import time
from contextlib import ExitStack, contextmanager
from functools import partial, wraps
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from random import choice

from lessons import AUTO, DEFAULT_LESSON, LESSONS, Lesson
from sign_recognition import AttemptRecorder, assess, read_video

LOGGER = logging.getLogger("palmimo_jsl")
OPENAI_KEY_ENV = "OPENAI_API_KEY"

FEEDBACK = {
    "match": ("できたね！", "やったね！", "すごいね！"),
    "retry": ("また頑張ろうね。",),
    "unclear": ("おしい！", "もう一回！"),
    "waiting": ("次は何かな？", "見せて！", "準備いい？"),
}
WAIT_PROMPT_INTERVAL_SECONDS = 20.0
STACK_DUMP_SECONDS = 10


@contextmanager
def diagnostic_step(label, *, watch=False):
    """Time an operation. Watched steps run on the main thread and must not nest."""
    start = time.perf_counter()
    LOGGER.info("Starting %s", label)
    armed = False
    if watch:
        try:
            faulthandler.dump_traceback_later(STACK_DUMP_SECONDS, file=sys.stderr)
            armed = True
        except (OSError, ValueError, RuntimeError) as exc:
            LOGGER.warning("Could not schedule a stack dump for %s: %s", label, exc)
    try:
        yield
    except KeyboardInterrupt:
        LOGGER.info("Interrupted during %s after %.2fs", label, time.perf_counter() - start)
        raise
    except BaseException:
        LOGGER.exception("Failed during %s after %.2fs", label, time.perf_counter() - start)
        raise
    else:
        LOGGER.info("Completed %s in %.2fs", label, time.perf_counter() - start)
    finally:
        if armed:
            faulthandler.cancel_dump_traceback_later()


def trace_method(device, method_name, label, *, watch=False):
    """Log calls made by the SDK itself, including rollback, on this instance."""
    method = getattr(device, method_name)

    @wraps(method)
    def traced(*args, **kwargs):
        with diagnostic_step(label, watch=watch):
            return method(*args, **kwargs)

    setattr(device, method_name, traced)


def speak(robot, text, lang="ja"):
    with diagnostic_step(f"speech synthesis and playback (language={lang})", watch=True):
        handle = robot.say(text, lang=lang)
        if handle is None:
            raise RuntimeError("Palmimo has no speaker attached.")
        handle.join()
        if handle.error is not None:
            raise RuntimeError(f"Palmimo could not play the {lang} speech.") from handle.error


def play_motion(robot, lesson: Lesson):
    if lesson.look_pose is not None:
        pitch, yaw = lesson.look_pose
        if not robot.look(pitch=pitch, yaw=yaw):
            LOGGER.warning("Palmimo's neck guard prevented the look motion.")
            return
        try:
            robot.run(seconds=1.2)
        finally:
            robot.look_center()
        with diagnostic_step("return from look to neutral"):
            robot.return_to_neutral()
        return
    if lesson.motion == "perform_dance":
        robot.perform_dance()
        return

    start = {"wave_both": robot.wave_both, "head_shake": robot.head_shake}[lesson.motion]
    if start() is False:
        LOGGER.warning("Palmimo's neck guard prevented the head shake.")
        return
    try:
        robot.run(seconds=3.0)
    finally:
        robot.stop()
    robot.look_center()
    robot.return_to_neutral()


def feedback_lines(result, previous=None):
    options = FEEDBACK[result.verdict]
    japanese = choice(tuple(line for line in options if line != previous) or options)
    if result.verdict != "match":
        return ((japanese, "ja"),)
    if result.sign not in LESSONS:
        raise RuntimeError("No supported sign was identified for the reaction.")
    return ((LESSONS[result.sign].english_name, "en"), (japanese, "ja"))


def give_feedback(robot, result, previous=None):
    lines = feedback_lines(result, previous)
    if result.verdict != "match":
        reply, lang = lines[0]
        speak(robot, reply, lang=lang)
        return reply
    lesson = LESSONS[result.sign]
    robot.set_expression(lesson.expression)
    try:
        for reply, lang in lines:
            LOGGER.info("Playing match feedback (language=%s)", lang)
            speak(robot, reply, lang=lang)
        LOGGER.info("Running %s motion for %s", lesson.motion, result.sign)
        play_motion(robot, lesson)
    finally:
        robot.set_expression("IDLE")


def open_hardware(resources):
    LOGGER.info("Loading Palmimo SDK")
    from palmimo_sdk import DynamixelDriver, FaceDisplay, HeadCamera, OpenAiEngine, Palmimo, Speaker, SpeakerConfig

    try:
        sdk_version = version("palmimo-sdk")
    except PackageNotFoundError:
        sdk_version = "unknown"
    LOGGER.info("Palmimo SDK %s, OpenAI speech configured via %s", sdk_version, OPENAI_KEY_ENV)
    LOGGER.info("Creating head camera")
    camera = HeadCamera()
    trace_method(camera, "open", "camera open")
    trace_method(camera, "start_drain", "camera frame reader startup")
    trace_method(camera, "close", "camera close")
    LOGGER.info("Creating OpenAI speaker")
    speaker = Speaker(
        SpeakerConfig(lang="ja", device_name_hint="ReSpeaker"),
        engine=OpenAiEngine(api_key_env=OPENAI_KEY_ENV),
    )
    trace_method(speaker, "open", "speaker open")
    trace_method(speaker, "close", "speaker close")
    LOGGER.info("Creating servo bus driver")
    driver = DynamixelDriver()
    trace_method(driver, "connect", "servo bus connection")
    trace_method(driver, "disconnect", "servo bus disconnect")
    LOGGER.info("Creating face display")
    display = FaceDisplay()
    trace_method(display, "connect", "face display connection")
    trace_method(display, "wake", "face display wake")
    trace_method(display, "disconnect", "face display disconnect")
    LOGGER.info("Creating Palmimo controller")
    robot = Palmimo(driver=driver, display=display, camera=camera, speaker=speaker)
    trace_method(robot, "wake", "robot wake")
    trace_method(robot, "disconnect", "robot shutdown", watch=True)
    return resources.enter_context(robot), camera


def practise(seconds, grader, selected_lesson=DEFAULT_LESSON, *, continuous=False):
    with ExitStack() as resources:
        with diagnostic_step("Palmimo SDK and hardware startup", watch=True):
            robot, camera = open_hardware(resources)
        with diagnostic_step("first camera frame", watch=True):
            if camera.latest(timeout=5.0) is None:
                raise RuntimeError("Palmimo's camera did not produce a frame.")
        LOGGER.info("Camera ready. Playing lesson instructions")
        disclosure = "この音声はAIが生成しています。"
        if selected_lesson == AUTO:
            intro = "練習した六つの手話から、一つ選んで見せてね。"
        else:
            intro = f"「{selected_lesson}」の手話を練習しましょう。{LESSONS[selected_lesson].instruction}"
        speak(robot, disclosure + intro)
        speak(robot, "顔と両手、胸がカメラに入るようにしてね。合図に合わせて手話をして、最後の形を少し止めてね。")
        recorder = AttemptRecorder(camera)
        countdown = partial(speak, robot, "さん、に、いち。")
        cue = countdown
        next_prompt_at = time.monotonic()
        previous_prompt = None
        while True:
            LOGGER.info("Capturing a %.1f-second attempt", seconds)
            frames = recorder.capture(seconds, cue=cue, wait=lambda duration: robot.run(seconds=duration))
            cue = None
            try:
                result = grader(frames)
            except RuntimeError:
                speak(robot, "今は手話を確認できなかったよ。少し待ってから、もう一度試してね。")
                raise
            LOGGER.info("Result: %s, sign: %s, checks: %s", result.verdict, result.sign, result.checks)
            if result.verdict != "waiting":
                give_feedback(robot, result)
                if not continuous:
                    return
                LOGGER.info("Ready for another attempt; keeping the robot connected")
                cue = partial(speak, robot, "手を下ろしてね。さん、に、いち。")
                next_prompt_at = time.monotonic() + WAIT_PROMPT_INTERVAL_SECONDS
                continue
            if time.monotonic() >= next_prompt_at:
                previous_prompt = give_feedback(robot, result, previous_prompt)
                next_prompt_at = time.monotonic() + WAIT_PROMPT_INTERVAL_SECONDS


def main(argv=None):
    logging.basicConfig(
        level=logging.INFO,
        stream=sys.stderr,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    parser = argparse.ArgumentParser(description="Practise or recognize six JSL lesson gestures.")
    parser.add_argument("--lesson", choices=(AUTO, *LESSONS),
                        help="Practice a selected sign or use auto to recognize any of the six.")
    parser.add_argument("--seconds", type=float, default=4.0, help="Live recording length in seconds.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--video", type=Path, help="Grade a short clip without the robot.")
    source.add_argument("--webcam", action="store_true", help="Open the interactive laptop webcam simulator.")
    parser.add_argument("--camera-index", type=int, help="Webcam device index (default 0).")
    parser.add_argument("--continuous", action="store_true", help="Keep the live lesson open between attempts.")
    parser.add_argument("--reference", type=Path, help="Optional instructor-approved reference clip.")
    parser.add_argument("--expect", choices=FEEDBACK, help="With --video, fail if the verdict differs.")
    parser.add_argument("--expect-sign", choices=LESSONS, help="With --video, fail if the recognized sign differs.")
    parser.add_argument("--model", default=os.getenv("PALMIMO_VISION_MODEL") or "gpt-5.4-mini")
    args = parser.parse_args(argv)
    args.lesson = args.lesson or (AUTO if args.webcam else DEFAULT_LESSON)
    source_name = "laptop webcam" if args.webcam else ("recorded video" if args.video else "live camera")
    LOGGER.info(
        "Starting Palmimo JSL (PID %d, Python %s, %s, lesson=%s, model=%s)",
        os.getpid(), sys.version.split()[0], source_name,
        args.lesson, args.model,
    )
    if not 2.0 <= args.seconds <= 6.0:
        parser.error("--seconds must be between 2 and 6.")
    if (args.expect or args.expect_sign) and args.video is None:
        parser.error("--expect and --expect-sign require --video.")
    if args.lesson == AUTO and args.reference:
        parser.error("--reference requires a specific --lesson.")
    if args.camera_index is not None and (not args.webcam or args.camera_index < 0):
        parser.error("--camera-index requires --webcam and a non-negative index.")
    api_key = os.getenv(OPENAI_KEY_ENV, "").strip()
    if args.webcam and not api_key and sys.stdin.isatty():
        api_key = getpass.getpass("OpenAI API key (hidden; Enter for camera preview only): ").strip()
    if not api_key and not args.webcam:
        LOGGER.error("%s is missing. Set it in Portal or in your shell.", OPENAI_KEY_ENV)
        return 2

    try:
        if args.reference:
            LOGGER.info("Reading instructor reference video")
        reference = read_video(args.reference) if args.reference else []
        grader = partial(assess, api_key=api_key, model=args.model, reference=reference, lesson=args.lesson)
        if args.webcam:
            from webcam import run_webcam

            run_webcam(args.camera_index or 0, args.seconds, args.lesson, grader if api_key else None, feedback_lines)
            return 0
        if args.video is None:
            os.environ[OPENAI_KEY_ENV] = api_key
            practise(args.seconds, grader, args.lesson, continuous=args.continuous)
            return 0
        LOGGER.info("Reading recorded attempt")
        result = grader(read_video(args.video))
        reply = " ".join(line for line, _ in feedback_lines(result))
        checks = result.checks
        if checks is not None and args.lesson != AUTO:
            checks = checks[args.lesson]
        output = {"verdict": result.verdict, "sign": result.sign, "checks": checks, "reply": reply}
        print(json.dumps(output, ensure_ascii=False))
    except Exception:
        LOGGER.exception("Palmimo JSL failed")
        return 1
    if args.expect and result.verdict != args.expect:
        LOGGER.error("Expected %s, got %s.", args.expect, result.verdict)
        return 1
    if args.expect_sign and result.sign != args.expect_sign:
        LOGGER.error("Expected sign %s, got %s.", args.expect_sign, result.sign)
        return 1
    return 0


if __name__ == "__main__":
    # Let Portal's stop request unwind the SDK context and release the hardware.
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        LOGGER.info("Palmimo JSL stopped")
