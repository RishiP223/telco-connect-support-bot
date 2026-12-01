import os
import time
import sounddevice as sd
import scipy.io.wavfile as wav

def record_audio(filepath, duration=10, sample_rate=16000):
    """
    Records audio from the default microphone and saves it as a WAV file.
    :param filepath: Path where the WAV file will be saved.
    :param duration: Recording duration in seconds.
    :param sample_rate: Sample rate for the recording (Whisper requires 16000).
    """
    print(f"\n---> Recording for {duration} seconds. Please speak now...")
    
    # Start the recording
    # channels=1 records mono audio, which is preferred for speech models
    recording = sd.rec(int(duration * sample_rate), samplerate=sample_rate, channels=1, dtype='float32')
    
    # Live visual countdown in the terminal
    for i in range(duration, 0, -1):
        print(f"[{i}s remaining...] ", end="\r", flush=True)
        time.sleep(1)
        
    sd.wait()  # Wait for the recording to complete
    print("[Recording completed!]      ")

    # Save to file using scipy.io.wavfile
    # Check if directory exists, if not, create it
    dir_name = os.path.dirname(filepath)
    if dir_name:
        os.makedirs(dir_name, exist_ok=True)
        
    wav.write(filepath, sample_rate, recording)
    print(f"Audio saved to: {filepath}")

if __name__ == '__main__':
    # Simple self-test
    project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    test_file = os.path.join(project_dir, 'temp_test.wav')
    try:
        record_audio(test_file, duration=5)
        print("Self-test completed. Please check if temp_test.wav is created.")
    except Exception as e:
        print(f"Error during recorder self-test: {e}")
