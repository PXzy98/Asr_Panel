"""
Audio Enhancement Utilities
Provides audio preprocessing tools using Asteroid and Silero VAD.
"""
from typing import Optional, List, Tuple
import os


class AudioEnhancer:
    """
    Audio enhancement using source separation and VAD.
    """

    def __init__(self):
        self._separator = None
        self._vad = None

    def enhance_with_separation(
        self,
        audio_path: str,
        output_path: str,
        model_name: str = "convtasnet",
        device: str = "auto"
    ) -> str:
        """
        Enhance audio using source separation.

        Args:
            audio_path: Path to input audio.
            output_path: Path to save enhanced audio.
            model_name: Asteroid model to use (convtasnet, dprnn, sudormrf).
            device: Device to run on (auto, cuda, cpu).

        Returns:
            Path to enhanced audio file.
        """
        try:
            from src.models.asteroid_model import AsteroidSeparator

            if self._separator is None or self._separator.model_name != model_name:
                self._separator = AsteroidSeparator(model_name, device)

            self._separator.load_model()
            result = self._separator.enhance_speech(audio_path, output_path)

            return result
        except ImportError:
            print("⚠️  Asteroid not installed, skipping audio enhancement")
            # Copy original file
            import shutil
            shutil.copy2(audio_path, output_path)
            return output_path
        except Exception as e:
            print(f"❌ Audio enhancement failed: {e}")
            import shutil
            shutil.copy2(audio_path, output_path)
            return output_path

    def extract_speech_segments(
        self,
        audio_path: str,
        output_path: Optional[str] = None,
        threshold: float = 0.5,
        min_speech_duration_ms: int = 250,
        device: str = "auto"
    ) -> Tuple[str, List[Tuple[float, float]]]:
        """
        Extract speech segments using Silero VAD.

        Args:
            audio_path: Path to input audio.
            output_path: Path to save speech-only audio (optional).
            threshold: Speech probability threshold.
            min_speech_duration_ms: Minimum speech segment duration.
            device: Device to run on.

        Returns:
            Tuple of (output_path or None, list of (start, end) timestamps).
        """
        try:
            from src.models.silero_vad_model import SileroVAD

            if self._vad is None:
                self._vad = SileroVAD(device)

            self._vad.load_model()

            # Detect speech segments
            segments = self._vad.detect_speech(
                audio_path,
                threshold=threshold,
                min_speech_duration_ms=min_speech_duration_ms
            )

            # Extract speech if output path provided
            result_path = None
            if output_path:
                result_path = self._vad.extract_speech(
                    audio_path,
                    output_path,
                    threshold=threshold,
                    min_speech_duration_ms=min_speech_duration_ms
                )

            return result_path, segments
        except ImportError:
            print("⚠️  Silero VAD not installed, returning full audio")
            return None, []
        except Exception as e:
            print(f"❌ VAD processing failed: {e}")
            return None, []

    def preprocess_for_asr(
        self,
        audio_path: str,
        output_dir: str,
        use_separation: bool = False,
        use_vad: bool = True,
        device: str = "auto"
    ) -> str:
        """
        Preprocess audio for ASR with optional enhancement.

        Args:
            audio_path: Path to input audio.
            output_dir: Directory to save preprocessed audio.
            use_separation: Whether to use source separation.
            use_vad: Whether to use VAD to extract speech.
            device: Device to run on.

        Returns:
            Path to preprocessed audio file.
        """
        os.makedirs(output_dir, exist_ok=True)
        base_name = os.path.splitext(os.path.basename(audio_path))[0]

        current_path = audio_path

        # Step 1: Source separation (if enabled)
        if use_separation:
            print("🔧 Enhancing audio with source separation...")
            sep_path = os.path.join(output_dir, f"{base_name}_separated.wav")
            current_path = self.enhance_with_separation(
                current_path,
                sep_path,
                device=device
            )

        # Step 2: VAD (if enabled)
        if use_vad:
            print("🔧 Extracting speech segments with VAD...")
            vad_path = os.path.join(output_dir, f"{base_name}_speech.wav")
            result, segments = self.extract_speech_segments(
                current_path,
                vad_path,
                device=device
            )
            if result:
                current_path = result
                print(f"✅ Found {len(segments)} speech segments")

        return current_path

    def cleanup(self):
        """Cleanup loaded models."""
        if self._separator is not None:
            try:
                self._separator.unload_model()
            except Exception:
                pass
            self._separator = None

        if self._vad is not None:
            try:
                self._vad.unload_model()
            except Exception:
                pass
            self._vad = None

