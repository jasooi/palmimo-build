import io
import os
import unittest
from contextlib import redirect_stdout
from unittest.mock import Mock, patch

import main
import webcam
from lessons import AUTO
from sign_recognition import Assessment


class WebcamTests(unittest.TestCase):
    @unittest.skipUnless(os.name == "posix", "requires a POSIX Terminal")
    def test_terminal_space_then_return_submits_two_attempts_with_preview_unfocused(self):
        import pty
        import termios

        master, slave = pty.openpty()
        self.addCleanup(os.close, master)
        terminal = os.fdopen(slave, "r")
        self.addCleanup(terminal.close)
        original = termios.tcgetattr(slave)
        cv2 = Mock()
        camera = cv2.VideoCapture.return_value
        camera.read.return_value = True, object()
        cv2.waitKey.return_value = -1
        cv2.flip.return_value.shape = (480, 640, 3)
        cv2.getWindowProperty.return_value = 1
        responses = [Assessment("retry"), Assessment("match", sign="考える")]
        grader = Mock(side_effect=responses)
        messages = io.StringIO()

        def log_and_press(message, **kwargs):
            print(message, file=messages)
            if message.startswith("Frame your face"):
                os.write(master, b" ")
            elif message.startswith("Ready for the next attempt"):
                os.write(master, b"\r" if grader.call_count == 1 else b"q")

        with patch.dict("sys.modules", cv2=cv2), patch("sys.stdin", terminal):
            with patch("webcam.print", side_effect=log_and_press):
                with patch.object(webcam.AttemptRecorder, "capture", side_effect=[["first"], ["second"]]):
                    webcam.run_webcam(0, 4, AUTO, grader, main.feedback_lines)

        self.assertEqual([c.args[0] for c in grader.call_args_list], [["first"], ["second"]])
        self.assertIn("retry |", messages.getvalue())
        self.assertIn("match | 考える", messages.getvalue())
        keyboard_flags = termios.ECHO | termios.ICANON | termios.ISIG
        self.assertEqual(termios.tcgetattr(slave)[3] & keyboard_flags, original[3] & keyboard_flags)
        camera.release.assert_called_once()

    def test_mac_waits_for_permission_before_reopening_same_camera(self):
        cv2 = Mock()
        pending, allowed = Mock(), Mock()
        pending.isOpened.return_value = False
        cv2.VideoCapture.side_effect = [pending, allowed]

        def approve(prompt):
            self.assertIn("Allow", prompt)
            pending.release.assert_called_once()
            cv2.VideoCapture.assert_called_once_with(1)
            return ""

        with patch("sys.platform", "darwin"), patch("sys.stdin.isatty", return_value=True):
            with patch("builtins.input", side_effect=approve) as prompt:
                self.assertIs(webcam.open_camera(cv2, 1), allowed)
        prompt.assert_called_once()
        self.assertEqual(cv2.VideoCapture.call_count, 2)
        self.assertEqual(cv2.VideoCapture.call_args.args, (1,))

    def test_camera_still_unavailable_after_retry_releases_second_handle(self):
        cv2 = Mock()
        cv2.VideoCapture.return_value.isOpened.return_value = False
        with patch("sys.platform", "darwin"), patch("sys.stdin.isatty", return_value=True):
            with patch("builtins.input", return_value=""), self.assertRaisesRegex(RuntimeError, "Camera"):
                webcam.open_camera(cv2, 0)
        self.assertEqual(cv2.VideoCapture.return_value.release.call_count, 2)

    @patch.dict("os.environ", OPENAI_API_KEY="")
    def test_preview_without_key_sends_nothing_and_releases_camera(self):
        cv2 = Mock()
        with patch.dict("sys.modules", cv2=cv2, palmimo_sdk=None):
            with patch("main.sys.stdin.isatty", return_value=False), patch("main.assess") as grade:
                with patch.object(webcam.WebcamPreview, "show", side_effect=[ord(" "), webcam.PreviewClosed]):
                    with redirect_stdout(io.StringIO()):
                        self.assertEqual(main.main(["--webcam", "--camera-index", "1"]), 0)
        grade.assert_not_called()
        cv2.VideoCapture.assert_called_once_with(1)
        cv2.VideoCapture.return_value.release.assert_called_once()
        cv2.destroyAllWindows.assert_called_once()

    @patch.dict("os.environ", OPENAI_API_KEY="sim-test")
    def test_space_grades_with_shared_grader_and_reports_simulated_reaction(self):
        cv2 = Mock()
        frames = [object()] * 4
        def show(status):
            if "SPACE: start" in status:
                return ord(" ")
            if "SPACE: again" in status:
                raise webcam.PreviewClosed
            return -1

        with patch.dict("sys.modules", cv2=cv2, palmimo_sdk=None):
            with patch.object(webcam.WebcamPreview, "show", side_effect=show):
                with patch.object(webcam.AttemptRecorder, "capture", return_value=frames):
                    with patch("main.assess", return_value=Assessment("match", sign="考える")) as grade:
                        with redirect_stdout(io.StringIO()) as output:
                            self.assertEqual(main.main(["--webcam", "--model", "test"]), 0)
        grade.assert_called_once_with(frames, api_key="sim-test", model="test", reference=[], lesson=AUTO)
        self.assertIn("match | 考える | Thinking", output.getvalue())
        self.assertIn("THINKING, look", output.getvalue())
        cv2.VideoCapture.return_value.release.assert_called_once()
