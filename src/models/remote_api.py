"""
Remote ASR API Adapters
Support for cloud-based ASR services.
"""
from typing import List, Optional, Dict, Any
import json
import time
import tempfile

from ..models.base_asr import (
    BaseASRModel, ASRConfig, TranscriptionResult,
    TranscriptionSegment, TranscriptionWord
)


def _get_api_config():
    """Get API configuration from config file."""
    try:
        from src.utils.config import get_config
        return get_config().api_keys
    except Exception:
        return None


class RemoteASRModel(BaseASRModel):
    """Base class for remote/API-based ASR models."""

    def __init__(self, config: Optional[ASRConfig] = None, api_key: Optional[str] = None):
        super().__init__(config)
        self.api_key = api_key

    def load_model(self) -> None:
        """No model loading needed for API-based models."""
        self._is_loaded = True

    def unload_model(self) -> None:
        """No model unloading needed for API-based models."""
        self._is_loaded = False


class OpenAIWhisperAPI(RemoteASRModel):
    """
    OpenAI Whisper API adapter.
    Uses OpenAI's cloud-based Whisper service.
    """

    def __init__(self,
                 config: Optional[ASRConfig] = None,
                 api_key: Optional[str] = None,
                 base_url: Optional[str] = None):
        """
        Initialize OpenAI Whisper API.

        Args:
            config: ASR configuration.
            api_key: OpenAI API key. Falls back to OPENAI_API_KEY env var.
            base_url: Custom API base URL (for compatible APIs).
        """
        super().__init__(config, api_key)
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.base_url = base_url
        self._client = None

    @property
    def name(self) -> str:
        return "OpenAI Whisper API"

    def load_model(self) -> None:
        """Initialize OpenAI client."""
        if self._is_loaded:
            return

        try:
            from openai import OpenAI

            kwargs = {"api_key": self.api_key}
            if self.base_url:
                kwargs["base_url"] = self.base_url

            self._client = OpenAI(**kwargs)
            self._is_loaded = True
        except ImportError:
            raise ImportError("openai package required. Install with: pip install openai")

    def transcribe(self,
                   audio_path: str,
                   language: Optional[str] = None,
                   **kwargs) -> TranscriptionResult:
        """
        Transcribe using OpenAI Whisper API.

        Args:
            audio_path: Path to audio file.
            language: Language code (e.g., 'zh', 'en').
            **kwargs: Additional options:
                - response_format: 'json', 'verbose_json', 'srt', 'vtt', 'text'
                - temperature: Sampling temperature (0-1)
                - prompt: Optional text to guide transcription

        Returns:
            TranscriptionResult with segments.
        """
        if not self._is_loaded:
            self.load_model()

        response_format = kwargs.get("response_format", "verbose_json")
        temperature = kwargs.get("temperature", 0)
        prompt = kwargs.get("prompt")

        with open(audio_path, "rb") as audio_file:
            params = {
                "model": "whisper-1",
                "file": audio_file,
                "response_format": response_format,
                "temperature": temperature,
            }

            if language:
                params["language"] = language
            if prompt:
                params["prompt"] = prompt

            response = self._client.audio.transcriptions.create(**params)

        return self._convert_response(response, response_format)

    def _convert_response(self, response, response_format: str) -> TranscriptionResult:
        """Convert API response to TranscriptionResult."""
        if response_format == "verbose_json":
            segments = []
            for seg in response.segments:
                words = []
                if hasattr(seg, 'words') and seg.words:
                    for word in seg.words:
                        words.append(TranscriptionWord(
                            text=word.word,
                            start=word.start,
                            end=word.end
                        ))

                segments.append(TranscriptionSegment(
                    text=seg.text,
                    start=seg.start,
                    end=seg.end,
                    language=response.language,
                    words=words
                ))

            return TranscriptionResult(
                segments=segments,
                text=response.text,
                language=response.language,
                duration=response.duration
            )
        else:
            # Simple text response
            return TranscriptionResult(
                segments=[TranscriptionSegment(
                    text=str(response),
                    start=0,
                    end=0
                )],
                text=str(response),
                language=None,
                duration=0
            )

    def get_supported_languages(self) -> List[str]:
        """Whisper API supports many languages."""
        return [
            "en", "zh", "de", "es", "ru", "ko", "fr", "ja", "pt", "tr",
            "pl", "ca", "nl", "ar", "sv", "it", "id", "hi", "fi", "vi",
            "he", "uk", "el", "ms", "cs", "ro", "da", "hu", "ta", "no", "th"
        ]


class GroqWhisperAPI(RemoteASRModel):
    """
    Groq Whisper API adapter.
    Fast inference using Groq's LPU.
    """

    def __init__(self,
                 config: Optional[ASRConfig] = None,
                 api_key: Optional[str] = None):
        super().__init__(config, api_key)
        self.api_key = api_key or os.environ.get("GROQ_API_KEY")
        self._client = None

    @property
    def name(self) -> str:
        return "Groq Whisper API"

    def load_model(self) -> None:
        """Initialize Groq client."""
        if self._is_loaded:
            return

        try:
            from groq import Groq
            self._client = Groq(api_key=self.api_key)
            self._is_loaded = True
        except ImportError:
            # Fall back to httpx
            import httpx
            self._client = httpx.Client(
                base_url="https://api.groq.com/openai/v1",
                headers={"Authorization": f"Bearer {self.api_key}"}
            )
            self._is_loaded = True

    def transcribe(self,
                   audio_path: str,
                   language: Optional[str] = None,
                   **kwargs) -> TranscriptionResult:
        """Transcribe using Groq Whisper API."""
        if not self._is_loaded:
            self.load_model()

        model = kwargs.get("model", "whisper-large-v3")

        with open(audio_path, "rb") as audio_file:
            # Use Groq SDK if available
            if hasattr(self._client, 'audio'):
                response = self._client.audio.transcriptions.create(
                    model=model,
                    file=audio_file,
                    response_format="verbose_json",
                    language=language
                )
            else:
                # Use httpx fallback
                files = {"file": audio_file}
                data = {
                    "model": model,
                    "response_format": "verbose_json"
                }
                if language:
                    data["language"] = language

                resp = self._client.post("/audio/transcriptions", files=files, data=data)
                response = resp.json()

        return self._convert_response(response)

    def _convert_response(self, response) -> TranscriptionResult:
        """Convert Groq response to TranscriptionResult."""
        if isinstance(response, dict):
            segments = []
            for seg in response.get("segments", []):
                segments.append(TranscriptionSegment(
                    text=seg.get("text", ""),
                    start=seg.get("start", 0),
                    end=seg.get("end", 0),
                    language=response.get("language")
                ))

            return TranscriptionResult(
                segments=segments,
                text=response.get("text", ""),
                language=response.get("language"),
                duration=response.get("duration", 0)
            )
        else:
            # SDK response object
            segments = []
            for seg in getattr(response, 'segments', []):
                segments.append(TranscriptionSegment(
                    text=seg.text,
                    start=seg.start,
                    end=seg.end,
                    language=response.language
                ))

            return TranscriptionResult(
                segments=segments,
                text=response.text,
                language=response.language,
                duration=response.duration
            )

    def get_supported_languages(self) -> List[str]:
        return ["en", "zh", "de", "es", "ru", "ko", "fr", "ja", "pt", "tr"]


class AzureWhisperAPI(RemoteASRModel):
    """
    Azure OpenAI Whisper API adapter.
    """

    def __init__(self,
                 config: Optional[ASRConfig] = None,
                 api_key: Optional[str] = None,
                 endpoint: Optional[str] = None,
                 deployment_name: str = "whisper"):
        super().__init__(config, api_key)
        self.api_key = api_key or os.environ.get("AZURE_OPENAI_API_KEY")
        self.endpoint = endpoint or os.environ.get("AZURE_OPENAI_ENDPOINT")
        self.deployment_name = deployment_name
        self._client = None

    @property
    def name(self) -> str:
        return "Azure Whisper API"

    def load_model(self) -> None:
        """Initialize Azure OpenAI client."""
        if self._is_loaded:
            return

        try:
            from openai import AzureOpenAI

            self._client = AzureOpenAI(
                api_key=self.api_key,
                azure_endpoint=self.endpoint,
                api_version="2024-02-01"
            )
            self._is_loaded = True
        except ImportError:
            raise ImportError("openai package required. Install with: pip install openai")

    def transcribe(self,
                   audio_path: str,
                   language: Optional[str] = None,
                   **kwargs) -> TranscriptionResult:
        """Transcribe using Azure Whisper API."""
        if not self._is_loaded:
            self.load_model()

        with open(audio_path, "rb") as audio_file:
            response = self._client.audio.transcriptions.create(
                model=self.deployment_name,
                file=audio_file,
                response_format="verbose_json",
                language=language
            )

        segments = []
        for seg in response.segments:
            segments.append(TranscriptionSegment(
                text=seg.text,
                start=seg.start,
                end=seg.end,
                language=response.language
            ))

        return TranscriptionResult(
            segments=segments,
            text=response.text,
            language=response.language,
            duration=response.duration
        )

    def get_supported_languages(self) -> List[str]:
        return ["en", "zh", "de", "es", "ru", "ko", "fr", "ja", "pt", "tr"]


class CustomAPIModel(RemoteASRModel):
    """
    Custom HTTP API adapter.
    For self-hosted or custom ASR services.
    """

    def __init__(self,
                 config: Optional[ASRConfig] = None,
                 api_url: str = "http://localhost:8000/transcribe",
                 api_key: Optional[str] = None,
                 headers: Optional[Dict[str, str]] = None):
        """
        Initialize custom API adapter.

        Args:
            config: ASR configuration.
            api_url: Full URL to transcription endpoint.
            api_key: API key if required.
            headers: Additional headers to send.
        """
        super().__init__(config, api_key)
        self.api_url = api_url
        self.headers = headers or {}
        if api_key:
            self.headers["Authorization"] = f"Bearer {api_key}"

    @property
    def name(self) -> str:
        return "Custom API"

    def load_model(self) -> None:
        self._is_loaded = True

    def transcribe(self,
                   audio_path: str,
                   language: Optional[str] = None,
                   **kwargs) -> TranscriptionResult:
        """Transcribe using custom API."""
        import httpx

        with open(audio_path, "rb") as audio_file:
            files = {"file": audio_file}
            data = {}
            if language:
                data["language"] = language
            data.update(kwargs)

            response = httpx.post(
                self.api_url,
                files=files,
                data=data,
                headers=self.headers,
                timeout=300.0
            )
            response.raise_for_status()
            result = response.json()

        return self._convert_response(result)

    def _convert_response(self, result: Dict) -> TranscriptionResult:
        """Convert API response. Expects standard format."""
        segments = []
        for seg in result.get("segments", []):
            segments.append(TranscriptionSegment(
                text=seg.get("text", ""),
                start=seg.get("start", 0),
                end=seg.get("end", 0),
                speaker=seg.get("speaker"),
                language=seg.get("language")
            ))

        if not segments and "text" in result:
            segments = [TranscriptionSegment(
                text=result["text"],
                start=0,
                end=result.get("duration", 0)
            )]

        return TranscriptionResult(
            segments=segments,
            text=result.get("text", ""),
            language=result.get("language"),
            duration=result.get("duration", 0)
        )

    def get_supported_languages(self) -> List[str]:
        return ["auto"]


def get_remote_model(model_name: str, **kwargs) -> RemoteASRModel:
    """
    Factory function to get remote ASR model.

    Args:
        model_name: Model identifier:
            - "openai" or "openai-whisper": OpenAI Whisper API
            - "groq" or "groq-whisper": Groq Whisper API
            - "azure" or "azure-whisper": Azure OpenAI Whisper
            - "custom": Custom HTTP API
        **kwargs: Additional arguments for the model.

    Returns:
        RemoteASRModel instance.
    """
    model_name = model_name.lower()

    if model_name in ("openai", "openai-whisper"):
        return OpenAIWhisperAPI(**kwargs)
    elif model_name in ("groq", "groq-whisper"):
        return GroqWhisperAPI(**kwargs)
    elif model_name in ("azure", "azure-whisper"):
        return AzureWhisperAPI(**kwargs)
    elif model_name == "custom":
        return CustomAPIModel(**kwargs)
    else:
        raise ValueError(f"Unknown remote model: {model_name}")

