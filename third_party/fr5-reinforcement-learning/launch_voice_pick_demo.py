from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import numpy as np

from launch_pick_place_demo import run_pick_and_place_demo


ROOT = Path(__file__).resolve().parent
VOICE_SCRIPT = ROOT / "scripts" / "windows_voice_command.ps1"
NATURAL_TTS_SCRIPT = ROOT / "scripts" / "natural_tts.py"
DEFAULT_DELIVERY_POINT = np.array([0.0, 0.60, 0.035], dtype=float)
ACTION_KEYWORDS = ("水杯", "杯子")
ACTION_VERBS = ("拿", "过来")


def speak(text: str) -> None:
    natural = subprocess.run(
        [
            str(ROOT / ".venv" / "Scripts" / "python.exe"),
            str(NATURAL_TTS_SCRIPT),
            "--text",
            text,
        ],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if natural.returncode == 0:
        return

    subprocess.run(
        [
            "powershell",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(VOICE_SCRIPT),
            "-Mode",
            "speak",
            "-Text",
            text,
        ],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )


def _listen_once(wake_timeout: int, command_timeout: int) -> tuple[str | None, str | None]:
    result = subprocess.run(
        [
            "powershell",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(VOICE_SCRIPT),
            "-Mode",
            "listen",
            "-WakeTimeoutSeconds",
            str(wake_timeout),
            "-CommandTimeoutSeconds",
            str(command_timeout),
        ],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    wake_text = None
    command_text = None
    for raw_line in result.stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        print(line)
        if line.startswith("WAKE:"):
            wake_text = line.split(":", 1)[1]
        elif line.startswith("COMMAND:"):
            command_text = line.split(":", 1)[1]
    if result.returncode != 0 and command_text is None:
        stderr = result.stderr.strip()
        if stderr:
            print(stderr)
    return wake_text, command_text


def listen_for_command(wake_timeout: int, command_timeout: int, retries: int = 2) -> tuple[str | None, str | None]:
    total = max(1, retries)
    for attempt in range(1, total + 1):
        if attempt > 1:
            speak("我再听一次，你可以直接说完整指令。")
        print(f"LISTEN_ATTEMPT:{attempt}/{total}")
        wake_text, command_text = _listen_once(wake_timeout, command_timeout)
        if command_text:
            return wake_text, command_text
    return None, None


def is_pickup_command(text: str) -> bool:
    compact = text.replace("，", "").replace(",", "").replace("。", "").replace(" ", "")
    return any(keyword in compact for keyword in ACTION_KEYWORDS) and all(verb in compact for verb in ACTION_VERBS)


def execute_voice_command(
    recognized_command: str,
    *,
    pybullet_gui: bool,
    max_attempts: int,
    hold_seconds: float,
    delivery_point: np.ndarray,
    dry_run: bool = False,
) -> bool:
    if not recognized_command:
        print("No actionable voice command was recognized.")
        return False

    if not is_pickup_command(recognized_command):
        print(f"Recognized text is not a supported pickup command: {recognized_command}")
        speak("收到语音了，但这条指令我暂时还不会执行。")
        return False

    print(f"Accepted command: {recognized_command}")
    if dry_run:
        print("Dry run enabled. Skipping robot motion.")
        return True

    speak("收到，开始识别桌面上的水杯并执行抓取。")
    success = run_pick_and_place_demo(
        gui=pybullet_gui,
        max_attempts=max_attempts,
        place_center=delivery_point,
        hold_seconds=hold_seconds,
    )
    if success:
        speak("任务完成，我已经把水杯拿过来了。")
    else:
        speak("我已经尝试抓取，但这次没有成功。")
    return success


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gui", action="store_true", help="Open the PyBullet GUI window during execution.")
    parser.add_argument("--wake-timeout", type=int, default=12)
    parser.add_argument("--command-timeout", type=int, default=12)
    parser.add_argument("--listen-retries", type=int, default=2)
    parser.add_argument("--max-attempts", type=int, default=20)
    parser.add_argument("--hold-seconds", type=float, default=20.0)
    parser.add_argument("--delivery-x", type=float, default=float(DEFAULT_DELIVERY_POINT[0]))
    parser.add_argument("--delivery-y", type=float, default=float(DEFAULT_DELIVERY_POINT[1]))
    parser.add_argument("--delivery-z", type=float, default=float(DEFAULT_DELIVERY_POINT[2]))
    parser.add_argument("--text-command", type=str, default="", help="Bypass the microphone and inject a command string directly.")
    parser.add_argument("--dry-run", action="store_true", help="Only test the voice-command pipeline without moving the robot.")
    args = parser.parse_args()

    delivery_point = np.array([args.delivery_x, args.delivery_y, args.delivery_z], dtype=float)

    print("Voice-controlled pickup demo is ready.")
    print(f"Delivery point: {delivery_point.tolist()}")

    if args.text_command:
        recognized_command = args.text_command.strip()
        print(f"COMMAND:{recognized_command}")
    else:
        speak("我在，请下达指令。")
        _, recognized_command = listen_for_command(args.wake_timeout, args.command_timeout, retries=args.listen_retries)

    execute_voice_command(
        recognized_command,
        pybullet_gui=args.gui,
        max_attempts=args.max_attempts,
        hold_seconds=args.hold_seconds,
        delivery_point=delivery_point,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
