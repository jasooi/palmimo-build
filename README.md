# Palmimo 手話レッスン

Palmimo watches for a gesture and responds with a face, a motion, and speech.
For example, after recognizing 「うれしい」 it might say “Happy できたね！”,
show HAPPY, and perform a dance. It says the sign's name in English, then
chooses 「できたね！」, 「やったね！」, or 「すごいね！」 at random.
A clear mismatch gets 「また頑張ろうね。」. An ambiguous or obscured sign gets
「おしい！」 or 「もう一回！」.

## 6種類のPalmimoモーション比較

The grading cues follow the supplied lesson card.

| Lesson | What the learner does | Palmimo's face | Palmimo's motion |
| --- | --- | --- | --- |
| おめでとう | Open both gathered hands as they rise | EXCITED | `wave_both()` |
| 考える | Touch the temple with an index finger | THINKING | `look()` up and to Palmimo's right |
| うれしい | Alternate the hands up and down in front of the chest | HAPPY | `perform_dance()` |
| 悲しい | Trace a tear downward from below the eye | SAD | `look()` slightly down |
| 怒る | Pull both hands up toward the chest together | ANGRY | `head_shake()` |
| 眠い | Gently stroke or rub around an eye | SLEEPY | `look()` farther down |

The three look poses use normalized neck angles chosen for this app. The
camera stays still while Palmimo captures the attempt. On a match, the app
sets the face and runs the corresponding motion. The neck looks return to
center afterward. The [Palmimo API reference](https://docs.palmimo.dev/reference/api-reference/)
describes the motion calls and neck controls.

## Practise with a laptop webcam

For example, choose free practice, press Space, and point at your temple.
The laptop uses the same capture window, grader, and feedback phrases as the
robot. The preview shows the verdict. The terminal prints the Japanese reply,
the per-sign checks, and the expression and motion Palmimo would perform.

From the repository folder, set up the laptop environment once:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install 'opencv-python>=4,<5'
```

Then start the simulator:

```sh
.venv/bin/python main.py --webcam
```

The simulator reads `OPENAI_API_KEY` from your local environment or prompts
for it privately in Terminal. Press Enter with the prompt empty for local
preview only. A key attached in Palmimo Portal is separate from your laptop.

1. Allow camera access when prompted. If Terminal shows a retry prompt, click
   **Allow** in the macOS dialog, then press **Return** in Terminal. This retries
   the camera in the same session. On macOS, camera permission for Terminal
   or your IDE is under **System Settings → Privacy & Security → Camera**.
2. Click the preview and press **Space**. After the countdown, sign with your
   face, hands and chest in view. Each Space starts one attempt, and only
   captured attempts are sent to OpenAI for grading. Feedback is displayed as text.
3. After Terminal prints **Ready for the next attempt**, press **Space** or
   **Return** to start a fresh countdown. Both keys work in the preview and in
   the launching macOS Terminal. Each accepted press logs the attempt number.
   Press **Q** to close the camera.

Webcam mode defaults to `auto`. To practise a specific sign, add
`--lesson '考える'`. To use another webcam, add `--camera-index 1`.

## Run on Palmimo

1. Install the repository in Palmimo Portal. The app ID remains
   `jsl-omedetou` so the new lessons can update the existing app.
2. Set `OPENAI_API_KEY` in the app's environment settings. The same key
   authorizes gesture grading and speech synthesis.
3. Leave the lesson on `auto` to choose any of the six signs yourself. Select
   a specific word for guided practice. Wait for the countdown and perform
   one sign with your face and hands in frame.
4. The app keeps watching until it has an attempt to grade. When a capture
   shows no gesture, it chooses 「次は何かな？」, 「見せて！」, or 「準備いい？」.
   Waiting prompts are at least 20 seconds apart and skip the last phrase.
   After feedback, lower your hands and use the next countdown to try again.
   Portal keeps the robot connected between attempts. Press **Stop** to finish
   the session and let the SDK park and release the motors. The capture window
   defaults to four seconds and can be adjusted in Portal.

In `auto`, the grader compares the clip with all six forms. Palmimo names
the sign and reacts only when one candidate clearly matches and the other
candidates can be ruled out. A selected lesson grades the clip against that
one form. In either mode, a clear mismatch gets the same retry line.

To try a local checkout before publishing it, ZIP the runtime files and
upload the archive in Portal.

```sh
zip /tmp/jsl-omedetou.zip main.py lessons.py sign_recognition.py palmimo.toml pyproject.toml
```

The app samples up to 16 timestamped frames per capture window and up to four
from the last second of the countdown so it can see a gesture started on the
cue. When grading face-level signs, it also checks four timestamps for a single
face and includes a close-up when available. The grader can use a held index
finger at either temple for 「考える」. For 「悲しい」 and 「眠い」 it looks for the
downward trace or rubbing movement across frames. It sends the
images to OpenAI's Responses API, requests `store: false`, and keeps
live frames in memory. Use it with people who agree to have their images sent
to OpenAI. The app uses the camera, speaker, face display, and motors.
Palmimo uses the SDK's OpenAI speech engine for all spoken lines, including
English sign names and Japanese praise. The text of each utterance is sent
to OpenAI. The SDK's current engine uses `gpt-4o-mini-tts`; OpenAI has
announced a [January 6, 2027 shutdown for that endpoint's TTS models](https://developers.openai.com/api/docs/guides/text-to-speech).

## Troubleshooting

For a missed sign, check the `Preparing ... attempt frames`, `face detail
views`, and `Observed activity` lines alongside the per-sign checks. For
example, zero close-ups means the grader saw only the wide camera view.
Try 「考える」 in `auto` with your face and hands in frame and pause with
your finger at your temple. Then try 「眠い」. After the downward reaction,
look for `Completed return from look to neutral` and the next countdown.

In Palmimo Portal, open the app's **Logs** and select the latest launch.
Look for `Starting Palmimo JSL` and the process ID. For example, if
`Completed servo bus connection` is followed by `Starting robot wake`,
the SDK opened the bus and began the wake motion. Check for the matching
completion line or a `Failed during robot wake` traceback. An exception
in a traced device call is printed before the SDK starts its cleanup.

During hardware startup, the first camera frame, each spoken line, and
robot shutdown, a step taking over 10 seconds prints one `Timeout` stack
dump to stderr. The timer only takes a snapshot. The operation can still
finish. For a stall, include the full dump and any lines that follow it.
`Servo incidents will be written to ...` announces where the SDK will
save servo incident files.

If the log simply ends, check the service result on the robot before
starting the app again. For this installation, run:

```sh
unit=palmimo-app@jasooi.jsl-omedetou.service
systemctl show "$unit" -p ActiveState -p SubState -p Result -p ExecMainCode -p ExecMainStatus
journalctl -u "$unit" -b -n 200 --no-pager
```

A service result such as `signal` or `oom-kill` can explain an abrupt exit
that left no Python traceback. If you only have Portal access, ask the
robot operator for these two outputs from the same launch.

OpenAI vision HTTP errors include the request ID when available. If the startup
line is missing, check the Portal install or update job and whether the log
panel reports that it cannot read the journal.

## Check recorded attempts

Put clips in the ignored `recordings/` folder. The recorded-clip mode uses
the same grader with no robot connected. Set `OPENAI_API_KEY` in your shell.

```sh
uv run python main.py --lesson auto --video recordings/ureshii.mp4 --expect-sign 'うれしい'
uv run python main.py --lesson '考える' --video recordings/think.mp4 --expect match
uv run python main.py --lesson auto --video recordings/wrong-sign.mp4 --expect retry
uv run python main.py --lesson auto --video recordings/hand-out-of-frame.mp4 --expect unclear
uv run python main.py --lesson auto --video recordings/hands-at-rest.mp4 --expect waiting
```

With a specific lesson, `--reference recordings/instructor.mp4` adds an
instructor-approved example to the grading request. The command outputs the
verdict, recognized sign, observed checks, and spoken reply. An expectation
mismatch exits with status 1. Without a `--lesson` flag, the CLI uses
「おめでとう」.

For a first evaluation, record each correct sign, a similar movement that
should be rejected, and at least one difficult camera angle. Include multiple
signers and check misidentifications separately from uncertain attempts.
The default vision model is `gpt-5.4-mini`. The `--model` flag or
`PALMIMO_VISION_MODEL` can select another Responses API model that accepts
images and structured output.

## Run the local tests

```sh
python3 -m unittest discover -s tests -v
```

The tests simulate camera capture, OpenAI replies, and Palmimo reactions.
Live recognition and motion still need to be tested on actual clips and
hardware. Local live runs grade one attempt by default. Pass `--continuous`
to use the same repeated practice as Portal.
