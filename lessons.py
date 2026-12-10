"""The practice gestures and Palmimo reactions shown on the lesson card."""

from dataclasses import dataclass

AUTO = "auto"
DEFAULT_LESSON = "おめでとう"


@dataclass(frozen=True)
class Lesson:
    english_name: str
    instruction: str
    checks: dict[str, str]
    expression: str
    motion: str
    look_pose: tuple[float, float] | None = None  # normalized SDK pitch, yaw


LESSONS = {
    "おめでとう": Lesson(
        "Congratulations!",
        "両手をグーにして、パーに開きながら上にあげてね。",
        {
            "gathered_start": "Both hands start closed or with the fingers gathered.",
            "both_hands_rise": "Both hands move upward.",
            "both_hands_open_during_rise": "Both hands visibly open during the upward movement.",
        },
        "EXCITED",
        "wave_both",
    ),
    "考える": Lesson(
        "Thinking",
        "人差し指をこめかみにあててね。",
        {
            "index_finger": "One index finger points toward the signer's own temple. Either hand and a slightly bent index finger count.",
            "temple_contact": "The fingertip is held at or immediately beside the temple, on the outer side of the forehead above/beside the outer eyebrow. A clearly visible held pose counts even if the approach or exact skin contact is hidden by the camera angle.",
        },
        "THINKING",
        "look",
        (-0.25, 0.45),
    ),
    "うれしい": Lesson(
        "Happy",
        "両手を胸の前で、交互に上げたり下げたりしてね。",
        {
            "both_hands_at_chest": "Both hands are held in front of the chest.",
            "alternating_vertical_motion": "The two hands move up and down in alternation, with one rising as the other falls.",
        },
        "HAPPY",
        "perform_dance",
    ),
    "悲しい": Lesson(
        "Sad",
        "目の下から、涙が流れるように指を下に動かしてね。",
        {
            "finger_starts_below_eye": "At least one fingertip starts just below an eye.",
            "traces_down_from_eye": "That fingertip traces downward away from the eye, as if following a tear.",
        },
        "SAD",
        "look",
        (0.35, 0.0),
    ),
    "怒る": Lesson(
        "Angry",
        "両手を胸に向かって、ぐっと引き上げてね。",
        {
            "both_hands_start_below_chest": "Both hands are visibly below chest level at the start.",
            "both_hands_pull_up_toward_chest": "Both hands pull upward together toward the chest in a deliberate motion; they do not spread open overhead.",
        },
        "ANGRY",
        "head_shake",
    ),
    "眠い": Lesson(
        "Sleepy",
        "目のまわりを、指でやさしくなでるか、こすってね。",
        {
            "hand_at_eye_area": "At least one finger or hand reaches the area around an eye.",
            "eye_area_stroke_or_rub": "The hand gently strokes or rubs around the eye. The movement stays around the eye instead of following a tear down the cheek.",
        },
        "SLEEPY",
        "look",
        (0.60, 0.0),
    ),
}
