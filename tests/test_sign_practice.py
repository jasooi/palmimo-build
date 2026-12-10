import io
import json
import logging
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call, patch
from urllib.error import HTTPError

import main
from lessons import AUTO, DEFAULT_LESSON, LESSONS
from sign_recognition import Assessment, AttemptRecorder, Frame, assess, face_details, request_checks

CHECKS = tuple(LESSONS[DEFAULT_LESSON].checks)


def all_checks(sign, value):
    return dict.fromkeys(LESSONS[sign].checks, value)


def empty_capture(seconds, *, cue, wait):
    if cue is not None:
        cue()
    wait(seconds)
    return []


class CaptureTests(unittest.TestCase):
    def test_sign_started_on_countdown_is_included_only_in_that_attempt(self):
        camera = Mock()
        recorder = AttemptRecorder(camera)
        deliver = camera.add_consumer.call_args.args[0]
        def cue():
            for ts in (7.0, 9.0, 9.1, 9.5, 9.8):
                deliver("countdown", ts)
        with patch("sign_recognition.time.monotonic", side_effect=[10, 10, 20, 20]):
            with patch("sign_recognition.time.sleep", side_effect=lambda _: deliver("sign", 10.5)):
                frames = recorder.capture(3, cue=cue)
                self.assertEqual(recorder.capture(3), [])
        self.assertEqual([round(f.seconds, 1) for f in frames], [-1.0, -0.5, -0.2, 0.5])

    def test_capture_reuses_one_callback_and_ignores_frames_outside_each_window(self):
        class Camera:
            def add_consumer(self, callback):
                self.registrations += 1
                self.callback = callback

            registrations = 0

        camera = Camera()
        recorder = AttemptRecorder(camera)

        def deliver_first_window(seconds):
            for timestamp in (9.9, 10.0, 10.01, 11.0, 12.9, 13.0):
                camera.callback(timestamp, timestamp)

        with patch("sign_recognition.time.monotonic", side_effect=[10.0, 10.0, 20.0, 20.0]):
            with patch("sign_recognition.time.sleep", side_effect=deliver_first_window):
                frames = recorder.capture(3.0)
            camera.callback("while grading", 19.0)
            with patch("sign_recognition.time.sleep", side_effect=lambda _: camera.callback("next sign", 21.0)):
                next_frames = recorder.capture(3.0)

        self.assertEqual(camera.registrations, 1)
        self.assertEqual([frame.image for frame in frames], [10.0, 11.0, 12.9])
        self.assertAlmostEqual(frames[-1].seconds, 2.9)
        self.assertEqual(next_frames, [Frame(1.0, "next sign")])


class AssessmentTests(unittest.TestCase):
    @patch("sign_recognition.request_checks")
    @patch("sign_recognition.image_inputs")
    @patch("sign_recognition.face_details")
    def test_thinking_uses_full_sequence_and_face_detail_without_guessing(self, crop, encode, request):
        frames = [Frame(ts, f"wide {ts}") for ts in range(4)]
        detail = [Frame(2, "temple detail")]
        crop.return_value = detail
        encode.side_effect = lambda label, sequence: [{"type": "input_text", "text": label}]
        checks = {sign: all_checks(sign, "absent") for sign in LESSONS}
        checks["眠い"] = all_checks("眠い", "unclear")
        request.return_value = ("gesture", checks)
        options = dict(api_key="test", model="test", reference=[], lesson=AUTO)
        self.assertEqual(assess(frames, **options).verdict, "unclear")
        encode.assert_has_calls([call("Learner attempt", frames), call("Same learner frame, face detail", detail)])
        self.assertEqual([part["text"] for part in request.call_args.args[0]],
                         ["Learner attempt", "Same learner frame, face detail"])
        checks["考える"] = all_checks("考える", "present")
        checks["眠い"]["eye_area_stroke_or_rub"] = "absent"
        self.assertEqual(assess(frames, **options), Assessment("match", checks, "考える"))

    def test_face_crops_keep_both_temples_and_skip_ambiguous_subjects(self):
        image = MagicMock()
        image.shape = (960, 1280, 3)
        frames = [Frame(i, image) for i in range(4)]
        detector = Mock()
        face = (180, 75, 60, 75)
        detector.detectMultiScale.side_effect = [[face], [], [face, face], [face]]
        with patch.dict("sys.modules", cv2=Mock()), patch("sign_recognition.face_detector", return_value=detector):
            details = face_details(frames)
        self.assertEqual([f.seconds for f in details], [0, 3])
        image.__getitem__.assert_called_with((slice(120, 470), slice(368, 752)))

    def test_incomplete_camera_attempt_returns_unclear_without_calling_model(self):
        with patch("sign_recognition.request_checks") as request:
            result = assess([Frame(0.0, None)], api_key="test", model="test", reference=[])
        self.assertEqual(result, Assessment("unclear"))
        request.assert_not_called()

    def test_match_retry_and_unclear_are_separate_outcomes(self):
        frames = [Frame(i / 2, None) for i in range(4)]
        for rise, opening, expected in (
            ("present", "present", "match"),
            ("absent", "absent", "retry"),
            ("present", "unclear", "unclear"),
        ):
            with self.subTest(expected=expected):
                checks = {DEFAULT_LESSON: dict(zip(CHECKS, ("present", rise, opening)))}
                with patch("sign_recognition.image_inputs", return_value=[]):
                    with patch("sign_recognition.request_checks", return_value=("gesture", checks)):
                        self.assertEqual(
                            assess(frames, api_key="test", model="test", reference=[]),
                            Assessment(expected, checks, DEFAULT_LESSON if expected == "match" else None),
                        )

    def test_idle_and_obstructed_views_have_different_verdicts(self):
        frames = [Frame(i / 2, None) for i in range(4)]
        checks = {DEFAULT_LESSON: all_checks(DEFAULT_LESSON, "unclear")}
        for activity, verdict in (("no_gesture", "waiting"), ("unclear", "unclear")):
            with self.subTest(activity=activity):
                with patch("sign_recognition.image_inputs", return_value=[]):
                    with patch("sign_recognition.request_checks", return_value=(activity, checks)):
                        self.assertEqual(
                            assess(frames, api_key="test", model="test", reference=[]),
                            Assessment(verdict, checks),
                        )

    @patch("sign_recognition.face_details", return_value=[])
    def test_auto_only_recognizes_one_supported_and_unambiguous_sign(self, _details):
        frames = [Frame(i / 2, None) for i in range(4)]
        for happy, sad, expected, sign in (
            ("present", "absent", "match", "うれしい"),
            ("present", "present", "unclear", None),
            ("present", "unclear", "unclear", None),
            ("absent", "absent", "retry", None),
        ):
            with self.subTest(happy=happy, sad=sad):
                checks = {word: all_checks(word, "absent") for word in LESSONS}
                checks["うれしい"] = all_checks("うれしい", happy)
                checks["悲しい"] = all_checks("悲しい", sad)
                with patch("sign_recognition.image_inputs", return_value=[]):
                    with patch("sign_recognition.request_checks", return_value=("gesture", checks)) as request:
                        result = assess(frames, api_key="test", model="test", reference=[], lesson=AUTO)
                self.assertEqual(set(request.call_args.kwargs["candidates"]), set(LESSONS))
                self.assertEqual(result, Assessment(expected, checks, sign))

    def test_api_request_uses_images_and_checks_schema(self):
        checks = {DEFAULT_LESSON: all_checks(DEFAULT_LESSON, "present")}
        output = json.dumps({"activity": "gesture", "checks": checks})
        candidates = {DEFAULT_LESSON: LESSONS[DEFAULT_LESSON]}
        reply = {
            "status": "completed",
            "output": [{"type": "message", "content": [{"type": "output_text", "text": output}]}],
        }
        images = [{"type": "input_image", "image_url": "data:image/jpeg;base64,aW1hZ2U=", "detail": "high"}]
        with patch("sign_recognition.urlopen", return_value=io.BytesIO(json.dumps(reply).encode())) as urlopen:
            self.assertEqual(
                request_checks(images, candidates=candidates, api_key="test", model="test"),
                ("gesture", checks),
            )
        payload = json.loads(urlopen.call_args.args[0].data)
        self.assertFalse(payload["store"])
        self.assertEqual(payload["input"][0]["content"], images)
        response_schema = payload["text"]["format"]["schema"]
        self.assertEqual(response_schema["required"], ["activity", "checks"])
        schema = response_schema["properties"]["checks"]
        self.assertEqual(schema["required"], [DEFAULT_LESSON])
        self.assertEqual(schema["properties"][DEFAULT_LESSON]["required"], list(CHECKS))

    def test_api_cannot_return_an_unsupported_sign(self):
        output = json.dumps({"activity": "gesture", "checks": {"other": {}}})
        reply = {
            "status": "completed",
            "output": [{"type": "message", "content": [{"type": "output_text", "text": output}]}],
        }
        with patch("sign_recognition.urlopen", return_value=io.BytesIO(json.dumps(reply).encode())):
            with self.assertRaisesRegex(RuntimeError, "unexpected assessment fields"):
                request_checks([], candidates=LESSONS, api_key="test", model="test")

    def test_model_refusal_is_a_service_error(self):
        reply = {
            "status": "completed",
            "output": [{"type": "message", "content": [{"type": "refusal", "refusal": "example"}]}],
        }
        with patch("sign_recognition.urlopen", return_value=io.BytesIO(json.dumps(reply).encode())):
            with self.assertRaisesRegex(RuntimeError, "did not return an assessment"):
                request_checks([], candidates=LESSONS, api_key="test", model="test")

    def test_http_failure_reports_provider_diagnostics_without_exposing_the_body(self):
        body = io.BytesIO(json.dumps({
            "error": {"code": "invalid_json_schema", "param": "text.format.schema",
                      "message": "request contained sk-secret-example and user data"},
        }).encode())
        error = HTTPError("https://api.openai.com/v1/responses", 400, "Bad Request",
                          {"x-request-id": "req_example"}, body)
        with patch("sign_recognition.urlopen", side_effect=error):
            with self.assertRaises(RuntimeError) as caught:
                request_checks([], candidates=LESSONS, api_key="sk-secret-example", model="test")
        message = str(caught.exception)
        for detail in ("HTTP 400", "code=invalid_json_schema", "param=text.format.schema", "request_id=req_example"):
            self.assertIn(detail, message)
        self.assertNotIn("sk-secret-example", message)
        self.assertNotIn("user data", message)
        self.assertTrue(body.closed)


class AppTests(unittest.TestCase):
    def test_wake_failure_is_logged_before_sdk_rolls_back(self):
        class Robot:
            def __init__(self, driver, **other_devices):
                self.driver = driver

            def __enter__(self):
                self.driver.connect()
                logging.getLogger("palmimo_sdk").info("Servo incidents will be written to <directory>")
                try:
                    self.wake()
                except Exception:
                    self.driver.disconnect()
                    raise

            def wake(self):
                raise RuntimeError("simulated wake failure")

            def disconnect(self):
                pass

            def __exit__(self, *exc):
                self.disconnect()

        sdk = SimpleNamespace(Palmimo=Robot, DynamixelDriver=Mock(), FaceDisplay=Mock(),
                              HeadCamera=Mock(), OpenAiEngine=Mock(), Speaker=Mock(), SpeakerConfig=Mock())
        with patch.dict("sys.modules", palmimo_sdk=sdk), patch.dict("os.environ", OPENAI_API_KEY="dummy"):
            with self.assertLogs(level="INFO") as logs:
                self.assertEqual(main.main([]), 1)
        transcript = "\n".join(logs.output)
        checkpoints = ("Completed servo bus connection", "Servo incidents will be written",
                       "Starting robot wake", "Failed during robot wake", "RuntimeError: simulated wake failure",
                       "Starting servo bus disconnect")
        positions = [transcript.index(checkpoint) for checkpoint in checkpoints]
        self.assertEqual(positions, sorted(positions))
        self.assertNotIn("Completed robot wake", transcript)
        self.assertNotIn("Starting first camera frame", transcript)

    def test_stalled_step_emits_stack_and_can_still_finish(self):
        with TemporaryFile(mode="w+b") as journal, patch.object(main, "STACK_DUMP_SECONDS", 0.02):
            with patch.object(main.sys, "stderr", journal), self.assertLogs("palmimo_jsl") as logs:
                with main.diagnostic_step("simulated SDK startup", watch=True):
                    deadline = time.monotonic() + 3
                    while journal.tell() == 0 and time.monotonic() < deadline:
                        time.sleep(0.01)
            journal.seek(0)
            dump = journal.read().decode()
        self.assertIn("Timeout", dump)
        self.assertIn("test_stalled_step_emits_stack_and_can_still_finish", dump)
        self.assertIn("Completed simulated SDK startup", logs.output[-1])

    @patch.dict("os.environ", {"OPENAI_API_KEY": ""})
    def test_missing_api_key_reports_startup_error(self):
        with self.assertLogs("palmimo_jsl", level="INFO") as logs:
            self.assertEqual(main.main([]), 2)
        output = "\n".join(logs.output)
        self.assertIn("Starting Palmimo JSL", output)
        self.assertIn("OPENAI_API_KEY is missing", output)

    @patch.dict("os.environ", {"OPENAI_API_KEY": "test"})
    @patch("main.practise", side_effect=ValueError("unexpected camera failure"))
    def test_unexpected_runtime_error_reports_a_traceback(self, _practise):
        with self.assertLogs("palmimo_jsl", level="INFO") as logs:
            self.assertEqual(main.main([]), 1)
        output = "\n".join(logs.output)
        self.assertIn("Starting Palmimo JSL", output)
        self.assertIn("Traceback (most recent call last)", output)
        self.assertIn("ValueError: unexpected camera failure", output)

    @patch.dict("os.environ", {"OPENAI_API_KEY": "test"})
    def test_clip_mode_sends_ordered_samples_and_checks_expected_result(self):
        image = SimpleNamespace(shape=(480, 640, 3))
        capture = Mock()
        capture.get.side_effect = lambda prop: {1: 15, 2: 30}[prop]
        capture.retrieve.return_value = (True, image)
        jpeg = Mock()
        jpeg.tobytes.return_value = b"jpeg"
        cv2 = SimpleNamespace(
            VideoCapture=Mock(return_value=capture), CAP_PROP_FPS=1, CAP_PROP_FRAME_COUNT=2,
            IMWRITE_JPEG_QUALITY=3, imencode=Mock(return_value=(True, jpeg)),
        )
        checks = {sign: all_checks(sign, "absent") for sign in LESSONS}
        checks["考える"] = all_checks("考える", "present")
        with TemporaryDirectory() as directory:
            clip = Path(directory) / "clip.mp4"
            clip.touch()
            with patch.dict("sys.modules", {"cv2": cv2}):
                with patch("sign_recognition.request_checks", return_value=("gesture", checks)) as request:
                    with redirect_stdout(io.StringIO()) as output:
                        self.assertEqual(main.main([
                            "--lesson", "auto", "--video", str(clip), "--expect", "match", "--expect-sign", "考える",
                        ]), 0)

        content = request.call_args.args[0]
        self.assertEqual(len([item for item in content if item["type"] == "input_image"]), 16)
        self.assertEqual(content[1]["text"], "Learner attempt at 0.00s")
        self.assertEqual(content[-2]["text"], "Learner attempt at 1.93s")
        result = json.loads(output.getvalue())
        self.assertEqual(result["sign"], "考える")
        self.assertTrue(result["reply"].startswith("Thinking "))
        capture.release.assert_called_once()

    @patch.dict("os.environ", {"OPENAI_API_KEY": "test"})
    @patch("main.assess", return_value=Assessment("retry"))
    @patch("main.read_video", return_value=[])
    def test_recorded_attempt_reports_message_and_failed_expectation(self, _read, _assess):
        output = io.StringIO()
        with redirect_stdout(output), redirect_stderr(io.StringIO()), self.assertLogs("palmimo_jsl"):
            status = main.main(["--video", "clip.mp4", "--expect", "match"])
        self.assertEqual(status, 1)
        self.assertEqual(json.loads(output.getvalue())["reply"], main.FEEDBACK["retry"][0])

    @patch.dict("os.environ", {"OPENAI_API_KEY": " test-portal-key "})
    @patch("main.assess", return_value=Assessment("match", sign=DEFAULT_LESSON))
    def test_live_attempt_uses_the_portal_key_for_vision_and_openai_speech(self, assess_attempt):
        handle = Mock(error=None)
        robot_context = MagicMock()
        robot = robot_context.__enter__.return_value
        robot.say.return_value = handle
        sdk = SimpleNamespace(
            DynamixelDriver=Mock(), FaceDisplay=Mock(), HeadCamera=Mock(),
            OpenAiEngine=Mock(), Palmimo=Mock(return_value=robot_context), Speaker=Mock(), SpeakerConfig=Mock(),
        )
        with patch.dict("sys.modules", {"palmimo_sdk": sdk}):
            with patch("main.AttemptRecorder") as recorder:
                recorder.return_value.capture.side_effect = empty_capture
                with patch("main.choice", side_effect=lambda options: options[0]):
                    self.assertEqual(main.main(["--model", "test-model"]), 0)
        sdk.OpenAiEngine.assert_called_once_with(api_key_env="OPENAI_API_KEY")
        sdk.Speaker.assert_called_once_with(sdk.SpeakerConfig.return_value, engine=sdk.OpenAiEngine.return_value)
        assess_attempt.assert_called_once_with(
            [], api_key="test-portal-key", model="test-model", reference=[], lesson=DEFAULT_LESSON,
        )
        self.assertIn("この音声はAIが生成しています。", robot.say.call_args_list[0].args[0])
        self.assertEqual(robot.say.call_args_list[-2:], [
            call("Congratulations!", lang="en"), call("できたね！", lang="ja"),
        ])
        self.assertEqual(handle.join.call_count, 5)
        robot.wave_both.assert_called_once()
        self.assertEqual(robot.run.call_args_list, [call(seconds=4.0), call(seconds=3.0)])
        robot_context.__exit__.assert_called_once()

    def test_all_six_reactions_use_the_card_face_and_requested_motion(self):
        expected = (
            ("おめでとう", "Congratulations!", "EXCITED", "wave_both"),
            ("考える", "Thinking", "THINKING", "look"),
            ("うれしい", "Happy", "HAPPY", "perform_dance"),
            ("悲しい", "Sad", "SAD", "look"),
            ("怒る", "Angry", "ANGRY", "head_shake"),
            ("眠い", "Sleepy", "SLEEPY", "look"),
        )
        look_poses = set()
        for sign, english, expression, motion in expected:
            with self.subTest(sign=sign):
                robot = Mock()
                robot.say.return_value.error = None
                main.give_feedback(robot, Assessment("match", sign=sign))
                self.assertEqual(robot.say.call_args_list[0], call(english, lang="en"))
                self.assertIn(robot.say.call_args_list[1], [call(praise, lang="ja") for praise in main.FEEDBACK["match"]])
                self.assertEqual([call.args for call in robot.set_expression.call_args_list],
                                 [(expression,), ("IDLE",)])
                getattr(robot, motion).assert_called_once()
                if motion == "look":
                    look_poses.add(tuple(robot.look.call_args.kwargs.values()))
                    robot.look_center.assert_called_once()
                    robot.assert_has_calls([call.run(seconds=1.2), call.look_center(), call.return_to_neutral()])
                elif motion == "perform_dance":
                    robot.run.assert_not_called()
                else:
                    robot.run.assert_called_once_with(seconds=3.0)
                    robot.stop.assert_called_once()
        self.assertEqual(len(look_poses), 3)

    def test_mismatch_and_unclear_do_not_trigger_a_motion_or_expression(self):
        for verdict in ("retry", "unclear", "waiting"):
            with self.subTest(verdict=verdict):
                robot = Mock()
                robot.say.return_value.error = None
                main.give_feedback(robot, Assessment(verdict))
                self.assertEqual(robot.say.call_count, 1)
                self.assertIn(robot.say.call_args, [call(line, lang="ja") for line in main.FEEDBACK[verdict]])
                robot.set_expression.assert_not_called()
                robot.run.assert_not_called()
                robot.perform_dance.assert_not_called()

    def test_portal_session_retries_then_recognizes_and_recenters_before_next_capture(self):
        robot = Mock()
        robot.say.return_value.error = None
        camera = Mock()
        def open_robot(resources):
            resources.callback(robot.disconnect)
            return robot, camera
        grader = Mock(side_effect=[Assessment("unclear"), Assessment("match", sign="考える"),
                                   Assessment("match", sign="眠い"), KeyboardInterrupt()])
        with patch("main.open_hardware", side_effect=open_robot) as hardware, patch("main.AttemptRecorder") as recorder:
            recorder.return_value.capture.side_effect = empty_capture
            with self.assertRaises(KeyboardInterrupt):
                main.practise(4, grader, AUTO, continuous=True)
        hardware.assert_called_once()
        self.assertEqual(grader.call_count, 4)
        self.assertIn(call("Thinking", lang="en"), robot.say.call_args_list)
        self.assertIn(call("Sleepy", lang="en"), robot.say.call_args_list)
        self.assertEqual(robot.return_to_neutral.call_count, 2)
        self.assertEqual(robot.method_calls[-5:], [
            call.return_to_neutral(), call.set_expression("IDLE"),
            call.say("手を下ろしてね。さん、に、いち。", lang="ja"), call.run(seconds=4), call.disconnect(),
        ])

    def test_live_waiting_prompts_respect_cooldown_and_vary(self):
        robot_context = MagicMock()
        robot = robot_context.__enter__.return_value
        robot.say.return_value.error = None
        sdk = SimpleNamespace(
            DynamixelDriver=Mock(), FaceDisplay=Mock(), HeadCamera=Mock(),
            OpenAiEngine=Mock(), Palmimo=Mock(return_value=robot_context), Speaker=Mock(), SpeakerConfig=Mock(),
        )
        grader = Mock(side_effect=[Assessment("waiting")] * 4 + [Assessment("unclear")])
        with patch.dict("sys.modules", {"palmimo_sdk": sdk}):
            with patch("main.AttemptRecorder") as recorder:
                recorder.return_value.capture.side_effect = empty_capture
                with patch("main.time.monotonic", side_effect=[0.0, 3.0, 3.0, 6.0, 22.9, 23.0, 23.0]):
                    with patch("main.choice", side_effect=lambda options: options[0]):
                        main.practise(3.0, grader, AUTO)

        self.assertEqual(recorder.call_count, 1)
        self.assertEqual(recorder.return_value.capture.call_count, 5)
        self.assertEqual(robot.say.call_args_list[3:], [
            call("次は何かな？", lang="ja"), call("見せて！", lang="ja"), call("おしい！", lang="ja"),
        ])


if __name__ == "__main__":
    unittest.main()
