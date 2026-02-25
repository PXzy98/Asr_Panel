"""
Standard Whisper Model Adapter
Uses OpenAI's original Whisper with PyTorch backend (supports ROCm/AMD GPUs).
"""
from typing import List, Optional, Dict
import os
import warnings

from .base_asr import (
    BaseASRModel, ASRConfig, TranscriptionResult,
    TranscriptionSegment, TranscriptionWord, Language
)

# Suppress known non-critical warnings
warnings.filterwarnings('ignore', message='.*Triton kernels.*')
warnings.filterwarnings('ignore', message='.*pkg_resources is deprecated.*')


class WhisperModel(BaseASRModel):
    """
    Standard OpenAI Whisper model adapter.
    Uses PyTorch backend which supports both NVIDIA CUDA and AMD ROCm.
    """

    MODEL_SIZES = ["tiny", "base", "small", "medium", "large-v2", "large-v3"]

    def __init__(self, config: Optional[ASRConfig] = None):
        super().__init__(config)
        self._device = "cpu"

    @property
    def name(self) -> str:
        return f"Whisper ({self.config.model_size})"

    def load_model(self) -> None:
        """Load Whisper model."""
        if self._is_loaded:
            return

        import whisper
        from src.utils.device import get_torch_device, is_rocm_available, is_directml_available

        # Set environment variable for ROCm experimental features
        # This enables Flash Attention and Mem Efficient attention on AMD GPUs
        os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")

        # Limit memory allocation on ROCm to prevent OOM/freeze
        if is_rocm_available():
            os.environ.setdefault("PYTORCH_HIP_ALLOC_CONF", "max_split_size_mb:512")

        device = get_torch_device(self.config.device)
        self._device = device
        print(f"Loading Whisper {self.config.model_size} on device: {device}")

        # Handle DirectML device
        if device == "dml":
            try:
                import torch_directml
                dml_device = torch_directml.device()
                print(f"DirectML device detected: {dml_device}")

                # Try loading on DirectML, but fall back to CPU if there are compatibility issues
                try:
                    # DirectML device needs special handling - use CPU for loading, then try to move to DirectML
                    self._model = whisper.load_model(
                        self.config.model_size,
                        device="cpu"  # Always load on CPU first for DirectML compatibility
                    )

                    # Try to move a small test tensor to DirectML to check compatibility
                    import torch
                    test_tensor = torch.randn(2, 2)
                    test_tensor = test_tensor.to(dml_device)

                    # If test succeeds, try moving model
                    self._model = self._model.to(dml_device)
                    print("Model successfully moved to DirectML device")
                except Exception as dml_error:
                    print(f"DirectML model transfer failed: {dml_error}")
                    print("Using CPU for computation, but DirectML is available")
                    # Keep model on CPU but maintain DirectML availability flag
                    self._model = whisper.load_model(
                        self.config.model_size,
                        device="cpu"
                    )

            except ImportError:
                print("DirectML not available, falling back to CPU")
                self._model = whisper.load_model(
                    self.config.model_size,
                    device="cpu"
                )
            except Exception as e:
                print(f"DirectML initialization error: {e}, falling back to CPU")
                self._model = whisper.load_model(
                    self.config.model_size,
                    device="cpu"
                )
        else:
            self._model = whisper.load_model(
                self.config.model_size,
                device=device
            )
        self._is_loaded = True

    def unload_model(self) -> None:
        """Unload model from memory."""
        print("Unloading Whisper model...")

        try:
            if self._model is not None:
                del self._model
                self._model = None
        except Exception as e:
            print(f"Warning: Error deleting Whisper model: {e}")
            self._model = None

        self._is_loaded = False

        # Clear GPU cache safely
        try:
            from src.utils.device import clear_gpu_cache
            clear_gpu_cache()
        except Exception as e:
            print(f"Warning: Error clearing GPU cache: {e}")

        # Force garbage collection
        try:
            import gc
            gc.collect()
        except Exception:
            pass

        print("Whisper model unloaded")

    def transcribe(self,
                   audio_path: str,
                   language: Optional[str] = None,
                   **kwargs) -> TranscriptionResult:
        """
        Transcribe audio using Whisper.

        Args:
            audio_path: Path to audio file.
            language: Language code (e.g., 'zh', 'en') or None for auto.
            **kwargs: Additional options.

        Returns:
            TranscriptionResult with segments.
        """
        if not self._is_loaded:
            self.load_model()

        from src.utils.device import is_rocm_available

        options = {
            "task": self.config.task,
            "beam_size": self.config.beam_size,
            "word_timestamps": self.config.word_timestamps,
        }
        if language:
            options["language"] = language

        # On ROCm/AMD GPUs, use fp32 to avoid potential fp16 issues that can cause freezes
        if is_rocm_available():
            options["fp16"] = False

        # For DirectML, also use fp32 for stability
        if self._device == "dml":
            options["fp16"] = False

        result = self._model.transcribe(audio_path, **options)
        return self._convert_result(result)

    def transcribe_with_diarization(self,
                                    audio_path: str,
                                    num_speakers: Optional[int] = None,
                                    diarization_backend: str = "auto",
                                    **kwargs) -> TranscriptionResult:
        """
        Transcribe with speaker diarization.
        Standard Whisper doesn't have built-in diarization,
        so we use external diarization and merge results.
        """
        # First transcribe
        result = self.transcribe(audio_path, **kwargs)

        # Try to add diarization using selected backend
        try:
            from src.core.diarization import SpeakerDiarizer, DiarizationBackend

            # Map string to enum
            backend_map = {
                "auto": DiarizationBackend.AUTO,
                "transformers_ecapa": DiarizationBackend.TRANSFORMERS_ECAPA,
                "speechbrain": DiarizationBackend.SPEECHBRAIN,
                "resemblyzer": DiarizationBackend.RESEMBLYZER,
                "pyannote": DiarizationBackend.PYANNOTE,
                "simple": DiarizationBackend.SIMPLE,
            }
            backend_enum = backend_map.get(diarization_backend.lower(), DiarizationBackend.AUTO)

            diarizer = SpeakerDiarizer(
                backend=backend_enum,
                device=self.config.device
            )
            speaker_segments = diarizer.diarize(audio_path, num_speakers=num_speakers)

            # Assign speakers to transcription segments
            result = self._assign_speakers(result, speaker_segments)

        except Exception as e:
            print(f"Diarization failed: {e}")
            import traceback
            traceback.print_exc()

        return result

    def _assign_speakers(self, result: TranscriptionResult, speaker_segments) -> TranscriptionResult:
        """Assign speaker labels to transcription segments."""
        for seg in result.segments:
            seg_mid = (seg.start + seg.end) / 2
            for spk_seg in speaker_segments:
                if spk_seg.start <= seg_mid <= spk_seg.end:
                    seg.speaker = spk_seg.speaker
                    break
        return result

    def _convert_result(self, result: Dict) -> TranscriptionResult:
        """Convert Whisper result to TranscriptionResult."""
        segments = []

        for seg in result.get("segments", []):
            words = []
            for word_info in seg.get("words", []):
                words.append(TranscriptionWord(
                    text=word_info.get("word", ""),
                    start=word_info.get("start", 0),
                    end=word_info.get("end", 0),
                    confidence=word_info.get("probability", 1.0)
                ))

            segment = TranscriptionSegment(
                text=seg.get("text", "").strip(),
                start=seg.get("start", 0),
                end=seg.get("end", 0),
                language=result.get("language"),
                words=words
            )
            segments.append(segment)

        return TranscriptionResult(
            segments=segments,
            text=result.get("text", "").strip(),
            language=result.get("language"),
            duration=segments[-1].end if segments else 0
        )

    def get_supported_languages(self) -> List[str]:
        """Return supported language codes."""
        return [
            "en", "zh", "de", "es", "ru", "ko", "fr", "ja", "pt", "tr",
            "pl", "ca", "nl", "ar", "sv", "it", "id", "hi", "fi", "vi",
            "he", "uk", "el", "ms", "cs", "ro", "da", "hu", "ta", "no",
            "th", "ur", "hr", "bg", "lt", "la", "mi", "ml", "cy", "sk",
            "te", "fa", "lv", "bn", "sr", "az", "sl", "kn", "et", "mk",
            "br", "eu", "is", "hy", "ne", "mn", "bs", "kk", "sq", "sw",
            "gl", "mr", "pa", "si", "km", "sn", "yo", "so", "af", "oc",
            "ka", "be", "tg", "sd", "gu", "am", "yi", "lo", "uz", "fo",
            "ht", "ps", "tk", "nn", "mt", "sa", "lb", "my", "bo", "tl",
            "mg", "as", "tt", "haw", "ln", "ha", "ba", "jw", "su", "yue"
        ]

