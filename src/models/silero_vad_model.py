"""
Silero VAD (Voice Activity Detection) Model
Lightweight model for detecting speech segments in audio.
Useful for preprocessing before ASR.
"""
from typing import List, Tuple, Optional
import warnings
import os

warnings.filterwarnings('ignore', message='.*Triton kernels.*')


class SileroVAD:
    """
    Voice Activity Detection using Silero VAD.
    Fast and accurate speech detection.
    """

    def __init__(self, device: str = "auto"):
        """
        Initialize Silero VAD.

        Args:
            device: Device to run on (auto, cuda, cpu).
        """
        self.device = device
        self._model = None
        self._utils = None
        self._is_loaded = False

    def load_model(self) -> None:
        """Load Silero VAD model."""
        if self._is_loaded:
            return

        try:
            import torch
        except ImportError:
            raise ImportError("PyTorch not installed")

        # Determine device
        device = self.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"

        print(f"Loading Silero VAD model")
        print(f"Device: {device}")

        try:
            # Load from torch hub
            self._model, self._utils = torch.hub.load(
                repo_or_dir='snakers4/silero-vad',
                model='silero_vad',
                force_reload=False,
                onnx=False,
                trust_repo=True  # Suppress warning
            )

            self._model.to(device)
            self._model.eval()

            self._device = device
            self._is_loaded = True
            print("✅ Silero VAD loaded successfully")
        except Exception as e:
            print(f"❌ Failed to load Silero VAD: {e}")
            raise

    def unload_model(self) -> None:
        """Unload model from memory."""
        if self._model is not None:
            del self._model
            self._model = None

        if self._utils is not None:
            del self._utils
            self._utils = None

        self._is_loaded = False
        print("Silero VAD unloaded")

    def detect_speech(
        self,
        audio_path: str,
        threshold: float = 0.5,
        min_speech_duration_ms: int = 250,
        min_silence_duration_ms: int = 100,
    ) -> List[Tuple[float, float]]:
        """
        Detect speech segments in audio.

        Args:
            audio_path: Path to audio file.
            threshold: Speech probability threshold (0.0-1.0).
            min_speech_duration_ms: Minimum speech segment duration.
            min_silence_duration_ms: Minimum silence duration between segments.

        Returns:
            List of (start_time, end_time) tuples in seconds.
        """
        if not self._is_loaded:
            self.load_model()

        import torch
        import torchaudio

        print(f"Detecting speech in: {audio_path}")

        # Load audio
        waveform, sample_rate = torchaudio.load(audio_path)

        # Resample to 16kHz (Silero VAD expects 16kHz)
        if sample_rate != 16000:
            resampler = torchaudio.transforms.Resample(sample_rate, 16000)
            waveform = resampler(waveform)
            sample_rate = 16000

        # Convert to mono
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)

        # Move to device
        waveform = waveform.to(self._device)

        # Get speech timestamps using utils
        (get_speech_timestamps,
         save_audio,
         read_audio,
         VADIterator,
         collect_chunks) = self._utils

        speech_timestamps = get_speech_timestamps(
            waveform.squeeze(0),
            self._model,
            threshold=threshold,
            sampling_rate=sample_rate,
            min_speech_duration_ms=min_speech_duration_ms,
            min_silence_duration_ms=min_silence_duration_ms,
        )

        # Convert to seconds
        segments = [
            (ts['start'] / sample_rate, ts['end'] / sample_rate)
            for ts in speech_timestamps
        ]

        print(f"Found {len(segments)} speech segments")
        return segments

    def extract_speech(
        self,
        audio_path: str,
        output_path: str,
        **kwargs
    ) -> str:
        """
        Extract only speech segments from audio.

        Args:
            audio_path: Path to input audio.
            output_path: Path to save speech-only audio.
            **kwargs: Additional parameters for detect_speech.

        Returns:
            Path to output audio file.
        """
        if not self._is_loaded:
            self.load_model()

        import torch
        import torchaudio

        # Detect speech
        segments = self.detect_speech(audio_path, **kwargs)

        if not segments:
            print("No speech detected!")
            return None

        # Load audio
        waveform, sample_rate = torchaudio.load(audio_path)

        # Resample if needed
        if sample_rate != 16000:
            resampler = torchaudio.transforms.Resample(sample_rate, 16000)
            waveform = resampler(waveform)
            sample_rate = 16000

        # Extract speech chunks
        chunks = []
        for start, end in segments:
            start_sample = int(start * sample_rate)
            end_sample = int(end * sample_rate)
            chunks.append(waveform[:, start_sample:end_sample])

        # Concatenate chunks
        if chunks:
            speech_only = torch.cat(chunks, dim=1)

            # Save
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            torchaudio.save(output_path, speech_only, sample_rate)

            print(f"Speech-only audio saved to: {output_path}")
            return output_path

        return None

    def get_speech_probability(
        self,
        audio_path: str,
        window_size_samples: int = 512
    ) -> List[float]:
        """
        Get frame-by-frame speech probability.

        Args:
            audio_path: Path to audio file.
            window_size_samples: Window size for VAD (default 512 = 32ms at 16kHz).

        Returns:
            List of speech probabilities for each frame.
        """
        if not self._is_loaded:
            self.load_model()

        import torch
        import torchaudio

        # Load audio
        waveform, sample_rate = torchaudio.load(audio_path)

        # Resample to 16kHz
        if sample_rate != 16000:
            resampler = torchaudio.transforms.Resample(sample_rate, 16000)
            waveform = resampler(waveform)

        # Convert to mono
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)

        waveform = waveform.squeeze(0).to(self._device)

        # Get probabilities
        probabilities = []
        with torch.no_grad():
            for i in range(0, len(waveform), window_size_samples):
                chunk = waveform[i:i + window_size_samples]
                if len(chunk) < window_size_samples:
                    # Pad last chunk
                    chunk = torch.nn.functional.pad(
                        chunk,
                        (0, window_size_samples - len(chunk))
                    )

                prob = self._model(chunk, 16000).item()
                probabilities.append(prob)

        return probabilities

