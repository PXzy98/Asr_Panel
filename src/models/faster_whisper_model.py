"""
Faster-Whisper Model Adapter
High-performance Whisper implementation using CTranslate2.
4-5x faster than original Whisper with similar accuracy.
"""
from typing import List, Optional
import warnings

from .base_asr import (
    BaseASRModel, ASRConfig, TranscriptionResult,
    TranscriptionSegment, TranscriptionWord, Language
)

warnings.filterwarnings('ignore', message='.*Triton kernels.*')


class FasterWhisperModel(BaseASRModel):
    """
    Faster-Whisper model using CTranslate2 backend.
    Significantly faster than standard Whisper.
    """

    MODEL_SIZES = ["tiny", "base", "small", "medium", "large-v2", "large-v3"]

    def __init__(self, config: Optional[ASRConfig] = None):
        super().__init__(config)

    @property
    def name(self) -> str:
        return f"Faster-Whisper ({self.config.model_size})"

    def load_model(self) -> None:
        """Load Faster-Whisper model."""
        if self._is_loaded:
            return

        try:
            from faster_whisper import WhisperModel
        except ImportError:
            raise ImportError(
                "faster-whisper not installed. "
                "Install with: pip install faster-whisper"
            )

        # Determine device and compute type
        device = self.config.device
        if device == "auto":
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"

        compute_type = self.config.compute_type
        if compute_type == "auto":
            compute_type = "float16" if device == "cuda" else "int8"

        print(f"Loading Faster-Whisper {self.config.model_size}")
        print(f"Device: {device}, Compute type: {compute_type}")

        try:
            self._model = WhisperModel(
                self.config.model_size,
                device=device,
                compute_type=compute_type,
            )
            self._is_loaded = True
            print("✅ Faster-Whisper loaded successfully")
        except Exception as e:
            print(f"❌ Faster-Whisper failed to load: {e}")
            print("Falling back to CPU with int8...")
            self._model = WhisperModel(
                self.config.model_size,
                device="cpu",
                compute_type="int8",
            )
            self._is_loaded = True

    def unload_model(self) -> None:
        """Unload model from memory."""
        if self._model is not None:
            del self._model
            self._model = None

        self._is_loaded = False
        print("Faster-Whisper unloaded")

    def transcribe(self,
                   audio_path: str,
                   language: Optional[str] = None,
                   **kwargs) -> TranscriptionResult:
        """
        Transcribe audio using Faster-Whisper.

        Args:
            audio_path: Path to audio file.
            language: Language code or None for auto-detect.
            **kwargs: Additional options.

        Returns:
            TranscriptionResult with segments.
        """
        if not self._is_loaded:
            self.load_model()

        print(f"Transcribing with Faster-Whisper: {audio_path}")

        # Transcribe
        segments_iter, info = self._model.transcribe(
            audio_path,
            language=language,
            beam_size=self.config.beam_size,
            vad_filter=self.config.vad_filter,
            word_timestamps=self.config.word_timestamps,
        )

        # Convert segments
        segments = []
        for seg in segments_iter:
            words = []
            if self.config.word_timestamps and hasattr(seg, 'words'):
                for word in seg.words:
                    words.append(TranscriptionWord(
                        text=word.word,
                        start=word.start,
                        end=word.end,
                        confidence=word.probability,
                    ))

            segment = TranscriptionSegment(
                text=seg.text,
                start=seg.start,
                end=seg.end,
                confidence=getattr(seg, 'avg_logprob', 1.0),
                words=words,
            )
            segments.append(segment)

        # Build full text
        full_text = " ".join(seg.text for seg in segments)

        return TranscriptionResult(
            segments=segments,
            text=full_text,
            language=info.language if hasattr(info, 'language') else language,
            duration=info.duration if hasattr(info, 'duration') else 0.0,
        )

    def get_supported_languages(self) -> List[str]:
        """Return list of supported language codes."""
        return [
            "zh", "en", "ja", "ko", "es", "fr", "de", "ru",
            "pt", "it", "nl", "pl", "tr", "ar", "hi", "th",
            "vi", "id", "ms", "uk", "cs", "ro", "el", "da",
            "fi", "sv", "no", "he", "fa", "bn", "ta"
        ]

