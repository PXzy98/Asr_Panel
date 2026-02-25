"""
Transformers Whisper Model Adapter
Uses Hugging Face Transformers library for Whisper (Best AMD GPU compatibility).
"""
from typing import List, Optional
import warnings

from .base_asr import (
    BaseASRModel, ASRConfig, TranscriptionResult,
    TranscriptionSegment, Language
)

warnings.filterwarnings('ignore', message='.*Triton kernels.*')


class TransformersWhisperModel(BaseASRModel):
    """
    Whisper model using Hugging Face Transformers.
    Excellent AMD GPU (ROCm) compatibility with PyTorch 2.9+.
    No Hugging Face token required for public models.
    """

    MODEL_SIZES = {
        "tiny": "openai/whisper-tiny",
        "base": "openai/whisper-base",
        "small": "openai/whisper-small",
        "medium": "openai/whisper-medium",
        "large-v2": "openai/whisper-large-v2",
        "large-v3": "openai/whisper-large-v3",
    }

    def __init__(self, config: Optional[ASRConfig] = None):
        super().__init__(config)
        self._pipeline = None
        self._device = "cpu"

    @property
    def name(self) -> str:
        return f"Transformers Whisper ({self.config.model_size})"

    def load_model(self) -> None:
        """Load Whisper model using Transformers pipeline."""
        if self._is_loaded:
            return

        from transformers import pipeline
        import torch

        # Get model ID
        model_id = self.MODEL_SIZES.get(
            self.config.model_size,
            f"openai/whisper-{self.config.model_size}"
        )

        # Determine device
        resolved_device = self.config.device
        device = -1  # CPU by default
        if resolved_device.startswith("cuda") and torch.cuda.is_available():
            if ":" in resolved_device:
                try:
                    device = int(resolved_device.split(":", 1)[1])
                except Exception:
                    device = 0
            else:
                device = 0
            self._device = f"cuda:{device}"
        else:
            self._device = "cpu"

        torch_dtype = torch.float16 if device >= 0 else torch.float32

        print(f"Loading Transformers Whisper: {model_id}")
        print(f"Device: {self._device if device >= 0 else 'CPU'}")

        self._pipeline = pipeline(
            "automatic-speech-recognition",
            model=model_id,
            device=device,
            torch_dtype=torch_dtype,
        )

        self._is_loaded = True
        print("✅ Transformers Whisper loaded successfully")

    def unload_model(self) -> None:
        """Unload model from memory."""
        if self._pipeline is not None:
            del self._pipeline
            self._pipeline = None

        self._is_loaded = False

        # Clear GPU cache
        try:
            from src.utils.device import clear_gpu_cache
            clear_gpu_cache()
        except Exception:
            pass

        print("Transformers Whisper unloaded")

    def transcribe(self,
                   audio_path: str,
                   language: Optional[str] = None,
                   **kwargs) -> TranscriptionResult:
        """
        Transcribe audio using Transformers pipeline.

        Args:
            audio_path: Path to audio file.
            language: Language code or None for auto-detect.
            **kwargs: Additional options.

        Returns:
            TranscriptionResult with segments.
        """
        if not self._is_loaded:
            self.load_model()

        # Set generation kwargs
        generate_kwargs = {}
        if language:
            generate_kwargs["language"] = language
        if self.config.task:
            generate_kwargs["task"] = self.config.task

        print(f"Transcribing: {audio_path}")

        # Run pipeline
        result = self._pipeline(
            audio_path,
            return_timestamps=True,
            generate_kwargs=generate_kwargs,
        )

        # Convert to our format
        segments = []

        if "chunks" in result:
            # With timestamps
            for chunk in result["chunks"]:
                segment = TranscriptionSegment(
                    text=chunk["text"],
                    start=chunk["timestamp"][0] or 0.0,
                    end=chunk["timestamp"][1] or 0.0,
                )
                segments.append(segment)
        else:
            # No timestamps, single segment
            segment = TranscriptionSegment(
                text=result["text"],
                start=0.0,
                end=0.0,
            )
            segments.append(segment)

        full_text = result.get("text", "")

        return TranscriptionResult(
            segments=segments,
            text=full_text,
            language=language or "auto",
        )

    def get_supported_languages(self) -> List[str]:
        """Return list of supported language codes."""
        return [
            "zh", "en", "ja", "ko", "es", "fr", "de", "ru",
            "pt", "it", "nl", "pl", "tr", "ar", "hi"
        ]

