import os
import asyncio
import edge_tts
import pygame

async def _generate_speech_async(text: str, output_path: str, voice: str) -> None:
    """
    Asynchronous helper to query edge-tts and save output.
    """
    communicate = edge_tts.Communicate(text, voice)
    await communicate.save(output_path)

async def generate_speech_async(text: str, output_path: str = "response.mp3", voice: str = "en-US-AriaNeural") -> bool:
    """
    Async version of generate_speech. Use this when calling from an already-running
    event loop (e.g., inside Telegram bot handlers).
    """
    dir_name = os.path.dirname(output_path)
    if dir_name:
        os.makedirs(dir_name, exist_ok=True)

    try:
        await _generate_speech_async(text, output_path, voice)
        return True
    except Exception as e:
        print(f"Error generating TTS (async): {e}")
        return False


def generate_speech(text: str, output_path: str = "response.mp3", voice: str = "en-US-AriaNeural") -> bool:
    """
    Synchronously generates an MP3 file from text using edge-tts.
    NOTE: Do NOT call this from inside an async function — use generate_speech_async instead.
    """
    # Ensure output directory exists
    dir_name = os.path.dirname(output_path)
    if dir_name:
        os.makedirs(dir_name, exist_ok=True)
        
    try:
        # Run the asynchronous edge-tts communication inside a synchronous block
        asyncio.run(_generate_speech_async(text, output_path, voice))
        return True
    except Exception as e:
        print(f"Error generating TTS: {e}")
        return False

def play_audio(filepath: str):
    """
    Plays the given audio file using pygame.mixer.
    Blocks until audio playback is complete, then unloads the file to prevent locking.
    """
    if not os.path.exists(filepath):
        print(f"Error: Audio file not found at {filepath}")
        return

    try:
        # Initialize pygame mixer if not already done
        if not pygame.mixer.get_init():
            pygame.mixer.init()

        pygame.mixer.music.load(filepath)
        pygame.mixer.music.play()

        # Wait for audio to finish playing
        clock = pygame.time.Clock()
        while pygame.mixer.music.get_busy():
            clock.tick(10)  # Check 10 times a second

        # CRITICAL: Unload the music file so it is not locked by pygame.
        # This prevents PermissionError on subsequent turns when we try to overwrite it.
        pygame.mixer.music.unload()
    except Exception as e:
        print(f"Error during audio playback: {e}")

if __name__ == '__main__':
    # Simple self-test
    test_text = "Hello! This is a test response from your Telco Connect customer support bot."
    test_file = "test_response.mp3"
    print("Generating speech...")
    if generate_speech(test_text, test_file):
        print("Playing speech...")
        play_audio(test_file)
        # Clean up
        try:
            os.remove(test_file)
            print("Self-test completed successfully.")
        except Exception as e:
            print(f"Could not remove test file: {e}")
    else:
        print("TTS generation failed.")
