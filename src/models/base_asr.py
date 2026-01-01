"""
Base ASR Model Interface
Abstract base class for all ASR model adapters.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
from enum import Enum


class Language(Enum):
    """Supported languages."""
    CHINESE = "zh"
    ENGLISH = "en"
    JAPANESE = "ja"
    KOREAN = "ko"
    AUTO = "auto"  # Auto-detect


@dataclass
class TranscriptionWord:
    """Single word/token with timing."""
    text: str
    start: float  # seconds
    end: float    # seconds
    confidence: float = 1.0


@dataclass
class TranscriptionSegment:
    """A segment of transcription with timing and speaker info."""
    text: str
    start: float          # seconds
    end: float            # seconds
    speaker: Optional[str] = None  # Speaker ID if diarization enabled
    language: Optional[str] = None
    confidence: float = 1.0
    words: List[TranscriptionWord] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "start": self.start,
            "end": self.end,
            "speaker": self.speaker,
            "language": self.language,
            "confidence": self.confidence,
            "words": [{"text": w.text, "start": w.start, "end": w.end, "confidence": w.confidence}
                     for w in self.words]
        }


@dataclass
class TranscriptionResult:
    """Complete transcription result."""
    segments: List[TranscriptionSegment]
    text: str  # Full text without timing
    language: Optional[str] = None
    duration: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "language": self.language,
            "duration": self.duration,
            "segments": [seg.to_dict() for seg in self.segments]
        }

    def to_srt(self) -> str:
        """Convert to SRT subtitle format."""
        lines = []
        for i, seg in enumerate(self.segments, 1):
            start = self._format_srt_time(seg.start)
            end = self._format_srt_time(seg.end)
            text = seg.text.strip()
            if seg.speaker:
                text = f"[{seg.speaker}] {text}"
            lines.append(f"{i}\n{start} --> {end}\n{text}\n")
        return "\n".join(lines)

    def to_vtt(self) -> str:
        """Convert to WebVTT subtitle format."""
        lines = ["WEBVTT\n"]
        for seg in self.segments:
            start = self._format_vtt_time(seg.start)
            end = self._format_vtt_time(seg.end)
            text = seg.text.strip()
            if seg.speaker:
                text = f"<v {seg.speaker}>{text}"
            lines.append(f"{start} --> {end}\n{text}\n")
        return "\n".join(lines)

    @staticmethod
    def _format_srt_time(seconds: float) -> str:
        """Format time for SRT (HH:MM:SS,mmm)."""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        millis = int((seconds % 1) * 1000)
        return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"

    @staticmethod
    def _format_vtt_time(seconds: float) -> str:
        """Format time for VTT (HH:MM:SS.mmm)."""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        millis = int((seconds % 1) * 1000)
        return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"


@dataclass
class ASRConfig:
    """Configuration for ASR models."""
    language: Language = Language.AUTO
    task: str = "transcribe"  # transcribe or translate
    enable_diarization: bool = False
    num_speakers: Optional[int] = None  # None for auto-detect
    device: str = "auto"  # auto, cuda, xpu, dml, cpu (auto detects best available)
    compute_type: str = "auto"  # auto, float16, int8, float32
    batch_size: int = 16
    beam_size: int = 5
    vad_filter: bool = True
    word_timestamps: bool = True

    # Model-specific options
    model_size: str = "large-v3"  # tiny, base, small, medium, large-v2, large-v3
    extra_options: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        """Auto-detect device and compute type if set to 'auto'."""
        from src.utils.device import get_torch_device, get_optimal_compute_type

        if self.device == "auto":
            self.device = get_torch_device()

        # Normalize device names
        # Note: DirectML returns "dml" but some models may need "cpu" fallback
        if self.device == "dml":
            # Check if the model supports DirectML, otherwise fallback
            # Most whisper models work with DirectML via torch-directml
            pass

        if self.compute_type == "auto":
            self.compute_type = get_optimal_compute_type(self.device)


class BaseASRModel(ABC):
    """
    Abstract base class for ASR model adapters.
    All ASR models should inherit from this class.
    """

    def __init__(self, config: Optional[ASRConfig] = None):
        self.config = config or ASRConfig()
        self._model = None
        self._is_loaded = False

    @property
    def name(self) -> str:
        """Return model name."""
        return self.__class__.__name__

    @property
    def is_loaded(self) -> bool:
        """Check if model is loaded."""
        return self._is_loaded

    @abstractmethod
    def load_model(self) -> None:
        """Load the ASR model into memory."""
        pass

    @abstractmethod
    def unload_model(self) -> None:
        """Unload model from memory."""
        pass

    @abstractmethod
    def transcribe(self,
                   audio_path: str,
                   language: Optional[str] = None,
                   **kwargs) -> TranscriptionResult:
        """
        Transcribe audio file.

        Args:
            audio_path: Path to audio file.
            language: Language code or None for auto-detect.
            **kwargs: Additional model-specific options.

        Returns:
            TranscriptionResult with segments and full text.
        """
        pass

    def transcribe_with_diarization(self,
                                    audio_path: str,
                                    num_speakers: Optional[int] = None,
                                    diarization_backend: str = "auto",
                                    **kwargs) -> TranscriptionResult:
        """
        Transcribe with speaker diarization.
        Default implementation - subclasses can override for native support.

        Args:
            audio_path: Path to audio file.
            num_speakers: Expected number of speakers (None for auto).
            diarization_backend: Which backend to use (auto, speechbrain, resemblyzer, pyannote, simple).
            **kwargs: Additional options.

        Returns:
            TranscriptionResult with speaker labels.
        """
        # Default: just transcribe without diarization
        return self.transcribe(audio_path, **kwargs)

    @abstractmethod
    def get_supported_languages(self) -> List[str]:
        """Return list of supported language codes."""
        pass

    def __enter__(self):
        self.load_model()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.unload_model()

