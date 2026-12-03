from __future__ import annotations

import argparse
import asyncio
import tempfile
import time
from pathlib import Path

import edge_tts
import pygame


DEFAULT_VOICE = "zh-CN-XiaoxiaoNeural"


async def synthesize_to_file(text: str, voice: str, rate: str, out_path: Path) -> None:
    communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate)
    await communicate.save(str(out_path))


def speak(text: str, voice: str = DEFAULT_VOICE, rate: str = "-5%") -> None:
    with tempfile.TemporaryDirectory(prefix="jarvis_tts_") as tmp_dir:
        mp3_path = Path(tmp_dir) / "speech.mp3"
        asyncio.run(synthesize_to_file(text=text, voice=voice, rate=rate, out_path=mp3_path))
        pygame.mixer.init()
        try:
            pygame.mixer.music.load(str(mp3_path))
            pygame.mixer.music.play()
            while pygame.mixer.music.get_busy():
                time.sleep(0.05)
        finally:
            pygame.mixer.music.stop()
            pygame.mixer.quit()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", required=True)
    parser.add_argument("--voice", default=DEFAULT_VOICE)
    parser.add_argument("--rate", default="-5%")
    args = parser.parse_args()
    speak(args.text, voice=args.voice, rate=args.rate)


if __name__ == "__main__":
    main()
