"""Run one sign-language attempt on Palmimo or grade a recorded clip."""

import argparse
import json
import logging
import os
import sys
import time
from functools import partial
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


def speak(robot, text, lang="ja"):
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
        robot.run(seconds=0.6)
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


def practise(seconds, grader, selected_lesson=DEFAULT_LESSON):
    LOGGER.info("Loading Palmimo SDK")
    from palmimo_sdk import DynamixelDriver, FaceDisplay, HeadCamera, OpenAiEngine, Palmimo, Speaker, SpeakerConfig

    LOGGER.info("Using OpenAI text-to-speech with %s", OPENAI_KEY_ENV)
    LOGGER.info("Connecting to Palmimo hardware (motors, face display, camera, speaker)")
    camera = HeadCamera()
    speaker = Speaker(
        SpeakerConfig(lang="ja", device_name_hint="ReSpeaker"),
        engine=OpenAiEngine(api_key_env=OPENAI_KEY_ENV),
    )
    with Palmimo(driver=DynamixelDriver(), display=FaceDisplay(), camera=camera, speaker=speaker) as robot:
        LOGGER.info("Hardware connected. Waiting for the first camera frame")
        if camera.latest(timeout=5.0) is None:
            raise RuntimeError("Palmimo's camera did not produce a frame.")
        LOGGER.info("Camera ready. Playing lesson instructions")
        disclosure = "この音声はAIが生成しています。"
        if selected_lesson == AUTO:
            intro = "練習した六つの手話から、一つ選んで見せてね。"
        else:
            intro = f"「{selected_lesson}」の手話を練習しましょう。{LESSONS[selected_lesson].instruction}"
        speak(robot, disclosure + intro)
        speak(robot, "顔と手がカメラに入るようにしてね。合図のあとに見せてね。")
        speak(robot, "さん、に、いち。")
        recorder = AttemptRecorder(camera)
        next_prompt_at = time.monotonic()
        previous_prompt = None
        while True:
            LOGGER.info("Capturing a %.1f-second attempt", seconds)
            frames = recorder.capture(seconds)
            try:
                result = grader(frames)
            except RuntimeError:
                speak(robot, "今は手話を確認できなかったよ。少し待ってから、もう一度試してね。")
                raise
            LOGGER.info("Result: %s, sign: %s, checks: %s", result.verdict, result.sign, result.checks)
            if result.verdict != "waiting":
                give_feedback(robot, result)
                return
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
    parser.add_argument("--lesson", choices=(AUTO, *LESSONS), default=DEFAULT_LESSON,
                        help="Practice a selected sign or use auto to recognize any of the six.")
    parser.add_argument("--seconds", type=float, default=3.0, help="Live recording length in seconds.")
    parser.add_argument("--video", type=Path, help="Grade a short clip without the robot.")
    parser.add_argument("--reference", type=Path, help="Optional instructor-approved reference clip.")
    parser.add_argument("--expect", choices=FEEDBACK, help="With --video, fail if the verdict differs.")
    parser.add_argument("--expect-sign", choices=LESSONS, help="With --video, fail if the recognized sign differs.")
    parser.add_argument("--model", default=os.getenv("PALMIMO_VISION_MODEL") or "gpt-5.4-mini")
    args = parser.parse_args(argv)
    LOGGER.info(
        "Starting Palmimo JSL (Python %s, %s, lesson=%s, model=%s)",
        sys.version.split()[0], "recorded video" if args.video else "live camera",
        args.lesson, args.model,
    )
    if not 2.0 <= args.seconds <= 6.0:
        parser.error("--seconds must be between 2 and 6.")
    if (args.expect or args.expect_sign) and args.video is None:
        parser.error("--expect and --expect-sign require --video.")
    if args.lesson == AUTO and args.reference:
        parser.error("--reference requires a specific --lesson.")
    api_key = os.getenv(OPENAI_KEY_ENV, "").strip()
    if not api_key:
        LOGGER.error("%s is missing. Set it in Portal or in your shell.", OPENAI_KEY_ENV)
        return 2

    try:
        if args.reference:
            LOGGER.info("Reading instructor reference video")
        reference = read_video(args.reference) if args.reference else []
        grader = partial(assess, api_key=api_key, model=args.model, reference=reference, lesson=args.lesson)
        if args.video is None:
            os.environ[OPENAI_KEY_ENV] = api_key
            practise(args.seconds, grader, args.lesson)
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
    raise SystemExit(main())
