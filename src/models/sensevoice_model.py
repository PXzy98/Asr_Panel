"""
SenseVoice Model Adapter
Dedicated wrapper for Alibaba's SenseVoice model with emotion recognition.
"""
from typing import List, Optional, Dict, Any
import re

from .base_asr import (
    BaseASRModel, ASRConfig, TranscriptionResult,
    TranscriptionSegment, TranscriptionWord, Language
)


class SenseVoiceModel(BaseASRModel):
    """
    SenseVoice ASR model adapter.
    Supports multi-language recognition with emotion and audio event detection.
    """

    MODEL_VARIANTS = {
        "small": "iic/SenseVoiceSmall",
        # Note: Large version not available in current FunASR/ModelScope
        # "large": "iic/SenseVoiceLarge",  # Not available
    }

    # SenseVoice special tags
    EMOTION_TAGS = ["HAPPY", "SAD", "ANGRY", "NEUTRAL", "FEARFUL", "DISGUSTED", "SURPRISED"]
    EVENT_TAGS = ["BGM", "Applause", "Laughter", "Speech", "Noise"]

    def __init__(self,
                 config: Optional[ASRConfig] = None,
                 model_variant: str = "small",
                 keep_emotions: bool = True,
                 keep_events: bool = True):
        """
        Initialize SenseVoice model.

        Args:
            config: ASR configuration.
            model_variant: Model size ('small' or 'large').
            keep_emotions: Whether to preserve emotion tags in output.
            keep_events: Whether to preserve event tags in output.
        """
        super().__init__(config)

        # Validate model variant and fallback if needed
        if model_variant not in self.MODEL_VARIANTS:
            print(f"Warning: SenseVoice variant '{model_variant}' not available, falling back to 'small'")
            model_variant = "small"

        self.model_variant = model_variant
        self.keep_emotions = keep_emotions
        self.keep_events = keep_events

    @property
    def name(self) -> str:
        return f"SenseVoice ({self.model_variant})"

    def load_model(self) -> None:
        """Load SenseVoice model."""
        if self._is_loaded:
            return

        from funasr import AutoModel

        model_id = self.MODEL_VARIANTS.get(self.model_variant, "iic/SenseVoiceSmall")

        device = self.config.device

        # SenseVoice (via FunASR) supports cuda and cpu
        # For other devices, fallback to cpu
        if device in ("xpu", "dml"):
            print(f"Note: SenseVoice doesn't support {device}, falling back to CPU")
            device = "cpu"
        elif device == "cuda":
            device = "cuda:0"

        try:
            self._model = AutoModel(
                model=model_id,
                trust_remote_code=True,
                device=device,
            )
            self._is_loaded = True
            print(f"SenseVoice model loaded: {model_id}")
        except Exception as e:
            print(f"Failed to load SenseVoice model {model_id}: {e}")
            # Fallback to small model if large fails
            if self.model_variant != "small":
                print("Attempting fallback to small variant...")
                self.model_variant = "small"
                model_id = "iic/SenseVoiceSmall"
                self._model = AutoModel(
                    model=model_id,
                    trust_remote_code=True,
                    device=device,
                )
                self._is_loaded = True
                print(f"Fallback successful: {model_id}")
            else:
                raise

    def unload_model(self) -> None:
        """Unload model from memory."""
        if self._model is not None:
            del self._model
            self._model = None

        self._is_loaded = False

        # Clear GPU cache (CUDA or ROCm)
        from src.utils.device import clear_gpu_cache
        clear_gpu_cache()

    def transcribe(self,
                   audio_path: str,
                   language: Optional[str] = None,
                   **kwargs) -> TranscriptionResult:
        """
        Transcribe audio using SenseVoice.

        Args:
            audio_path: Path to audio file.
            language: Language code or 'auto' for detection.
            **kwargs: Additional options including:
                - use_itn: Whether to use inverse text normalization (default True)
                - batch_size: Batch size for processing

        Returns:
            TranscriptionResult with segments and optional emotion/event info.
        """
        if not self._is_loaded:
            self.load_model()

        use_itn = kwargs.get("use_itn", True)

        result = self._model.generate(
            input=audio_path,
            cache={},
            language=language or "auto",
            use_itn=use_itn,
        )

        return self._convert_result(result, language)

    def transcribe_with_emotions(self,
                                 audio_path: str,
                                 language: Optional[str] = None) -> Dict[str, Any]:
        """
        Transcribe with emotion and event detection.

        Returns dict with:
            - result: TranscriptionResult
            - emotions: List of detected emotions per segment
            - events: List of detected events per segment
        """
        if not self._is_loaded:
            self.load_model()

        result = self._model.generate(
            input=audio_path,
            cache={},
            language=language or "auto",
            use_itn=True,
        )

        segments = []
        emotions_list = []
        events_list = []
        full_text_parts = []

        for item in result:
            raw_text = item.get("text", "")

            # Extract emotions and events
            emotions = self._extract_emotions(raw_text)
            events = self._extract_events(raw_text)

            # Clean text based on settings
            clean_text = self._process_text(raw_text)

            segment = TranscriptionSegment(
                text=clean_text,
                start=item.get("start", 0) / 1000 if "start" in item else 0,
                end=item.get("end", 0) / 1000 if "end" in item else 0,
                language=language or item.get("language"),
            )

            segments.append(segment)
            emotions_list.append(emotions)
            events_list.append(events)
            full_text_parts.append(clean_text)

        trans_result = TranscriptionResult(
            segments=segments,
            text=" ".join(full_text_parts),
            language=language,
            duration=segments[-1].end if segments else 0
        )

        return {
            "result": trans_result,
            "emotions": emotions_list,
            "events": events_list
        }

    def _extract_emotions(self, text: str) -> List[str]:
        """Extract emotion tags from text."""
        emotions = []
        for emotion in self.EMOTION_TAGS:
            if f"<|{emotion}|>" in text.upper():
                emotions.append(emotion)
        return emotions

    def _extract_events(self, text: str) -> List[str]:
        """Extract event tags from text."""
        events = []
        for event in self.EVENT_TAGS:
            if f"<|{event}|>" in text:
                events.append(event)
        return events

    def _process_text(self, text: str) -> str:
        """Process text based on keep_emotions and keep_events settings."""
        result = text

        if not self.keep_emotions:
            for emotion in self.EMOTION_TAGS:
                result = re.sub(f'<\\|{emotion}\\|>', '', result, flags=re.IGNORECASE)

        if not self.keep_events:
            for event in self.EVENT_TAGS:
                result = re.sub(f'<\\|{event}\\|>', '', result)

        # Clean up extra spaces
        result = re.sub(r'\s+', ' ', result).strip()
        return result

    def _convert_result(self,
                        result: List[Dict],
                        language: Optional[str]) -> TranscriptionResult:
        """Convert SenseVoice result to TranscriptionResult."""
        segments = []
        full_text_parts = []

        for item in result:
            raw_text = item.get("text", "")
            clean_text = self._process_text(raw_text)

            segment = TranscriptionSegment(
                text=clean_text,
                start=item.get("start", 0) / 1000 if "start" in item else 0,
                end=item.get("end", 0) / 1000 if "end" in item else 0,
                language=language or item.get("language"),
            )
            segments.append(segment)
            full_text_parts.append(clean_text)

        return TranscriptionResult(
            segments=segments,
            text=" ".join(full_text_parts),
            language=language,
            duration=segments[-1].end if segments else 0
        )

    def get_supported_languages(self) -> List[str]:
        """Return supported language codes."""
        return ["zh", "en", "ja", "ko", "yue", "auto"]

