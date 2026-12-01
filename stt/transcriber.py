import os
import sys
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

try:
    from faster_whisper import WhisperModel
    _FASTER_WHISPER_ERROR = None
except (ImportError, OSError) as exc:
    WhisperModel = None
    _FASTER_WHISPER_ERROR = exc


def _load_wav_mono_16k(audio_path: str, target_sr: int = 16000) -> np.ndarray:
    """Load a WAV file as a mono float32 numpy array normalized to [-1, 1] at 16 kHz."""
    sample_rate, data = wavfile.read(audio_path)

    if np.issubdtype(data.dtype, np.integer):
        if data.dtype == np.uint8:
            audio = (data.astype(np.float32) - 128.0) / 128.0
        else:
            audio = data.astype(np.float32) / float(-np.iinfo(data.dtype).min)
    else:
        audio = data.astype(np.float32)

    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    if sample_rate != target_sr and len(audio) > 0:
        from math import gcd
        g = gcd(sample_rate, target_sr)
        audio = resample_poly(audio, target_sr // g, sample_rate // g).astype(np.float32)

    return audio


class Transcriber:
    def __init__(self, model_size="small", device="cpu", compute_type="int8"):
        """
        Initializes the speech-to-text model.
        Uses faster-whisper when available, and falls back to HuggingFace
        transformers Whisper if PyAV/faster-whisper DLL loading is blocked.
        """
        self.backend = None
        self.model = None
        self.asr_pipeline = None

        if WhisperModel is not None:
            try:
                print(f"Loading Whisper model '{model_size}' on {device} ({compute_type})...")
                self.model = WhisperModel(model_size, device=device, compute_type=compute_type)
                self.backend = "faster_whisper"
                print("Whisper model loaded successfully.")
                return
            except (ImportError, OSError) as exc:
                print(f"faster-whisper failed to load ({exc}). Falling back to transformers Whisper...")
        else:
            print(f"faster-whisper unavailable ({_FASTER_WHISPER_ERROR}). Falling back to transformers Whisper...")

        from transformers import pipeline

        hf_model = f"openai/whisper-{model_size}"
        print(f"Loading HuggingFace Whisper model '{hf_model}' on CPU...")
        self.asr_pipeline = pipeline(
            "automatic-speech-recognition",
            model=hf_model,
            device=-1,
        )
        self.backend = "transformers"
        print("Whisper model loaded successfully (transformers backend).")

    def transcribe(self, audio_path: str) -> str:
        """
        Transcribes the given audio file and returns the combined text output.
        """
        if not os.path.exists(audio_path):
            print(f"Error: Audio file not found at {audio_path}")
            return ""

        try:
            if self.backend == "faster_whisper":
                # beam_size=5 is standard for a good balance of accuracy and speed
                segments, info = self.model.transcribe(audio_path, beam_size=5, language="en")
                return "".join(segment.text for segment in segments).strip()

            audio = _load_wav_mono_16k(audio_path, target_sr=16000)
            if len(audio) == 0:
                return ""
            result = self.asr_pipeline(
                {"array": audio, "sampling_rate": 16000},
                return_timestamps=True,
                generate_kwargs={"num_beams": 5, "language": "english", "task": "transcribe"},
            )
            return result.get("text", "").strip()
        except Exception as e:
            print(f"Error during transcription: {e}")
            return ""

if __name__ == '__main__':
    # Simple self-test
    project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    test_file = os.path.join(project_dir, 'temp_test.wav')
    if not os.path.exists(test_file):
        print(f"To run self-test, please record audio first to: {test_file}")
    else:
        try:
            transcriber = Transcriber()
            print("Transcribing test file...")
            text = transcriber.transcribe(test_file)
            print(f"\nResult: '{text}'")
        except Exception as e:
            print(f"Error during transcriber self-test: {e}")
