"""
Audio format converter using FFmpeg.
Handles OGG ↔ WAV and MP3 → OGG conversions needed for Telegram voice messages.
"""

import os
import subprocess

# Path to FFmpeg executable
# Using absolute path since FFmpeg is not in system PATH
FFMPEG_PATH = os.path.join(os.path.expanduser("~"), "Downloads", "ffmpeg.exe")

def _run_ffmpeg(args: list) -> bool:
    """
    Runs an FFmpeg command with the given arguments.
    Returns True on success, False on failure.
    """
    cmd = [FFMPEG_PATH, "-y"] + args  # -y to overwrite output files without asking
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            timeout=30  # 30 second timeout
        )
        if result.returncode != 0:
            print(f"FFmpeg error: {result.stderr.decode('utf-8', errors='replace')}")
            return False
        return True
    except FileNotFoundError:
        print(f"FFmpeg not found at: {FFMPEG_PATH}")
        print("Please ensure FFmpeg is installed in your Downloads folder.")
        return False
    except subprocess.TimeoutExpired:
        print("FFmpeg conversion timed out.")
        return False
    except Exception as e:
        print(f"FFmpeg error: {e}")
        return False


def ogg_to_wav(input_path: str, output_path: str) -> bool:
    """
    Converts an OGG/Opus file (Telegram voice message format) to WAV.
    WAV is needed for faster-whisper STT.
    
    Args:
        input_path: Path to the input .ogg file.
        output_path: Path for the output .wav file.
    
    Returns:
        True on success, False on failure.
    """
    args = [
        "-i", input_path,
        "-ar", "16000",    # 16kHz sample rate (what Whisper expects)
        "-ac", "1",        # Mono channel
        "-sample_fmt", "s16",  # 16-bit signed integer
        output_path
    ]
    return _run_ffmpeg(args)


def mp3_to_ogg(input_path: str, output_path: str) -> bool:
    """
    Converts an MP3 file (edge-tts output) to OGG/Opus format.
    OGG/Opus is required for Telegram voice messages.
    
    Args:
        input_path: Path to the input .mp3 file.
        output_path: Path for the output .ogg file.
    
    Returns:
        True on success, False on failure.
    """
    args = [
        "-i", input_path,
        "-c:a", "libopus",  # Opus codec (required by Telegram for voice messages)
        "-b:a", "64k",      # 64kbps bitrate (good quality for voice)
        output_path
    ]
    return _run_ffmpeg(args)


if __name__ == '__main__':
    print(f"FFmpeg path: {FFMPEG_PATH}")
    print(f"FFmpeg exists: {os.path.exists(FFMPEG_PATH)}")
    
    # Quick test: check FFmpeg version
    try:
        result = subprocess.run(
            [FFMPEG_PATH, "-version"],
            capture_output=True, timeout=10
        )
        first_line = result.stdout.decode().split('\n')[0]
        print(f"FFmpeg version: {first_line}")
        print("Audio converter is ready.")
    except Exception as e:
        print(f"Error: {e}")
