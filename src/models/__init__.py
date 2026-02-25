# ASR model adapters

from .base_asr import (
    BaseASRModel,
    ASRConfig,
    TranscriptionResult,
    TranscriptionSegment,
    TranscriptionWord,
    Language,
)

# Import all model implementations
from .whisper_model import WhisperModel
from .transformers_whisper_model import TransformersWhisperModel

# Optional models (may not be installed)
try:
    from .whisperx_model import WhisperXModel
except ImportError:
    WhisperXModel = None

try:
    from .funasr_model import FunASRModel
except ImportError:
    FunASRModel = None

try:
    from .sensevoice_model import SenseVoiceModel
except ImportError:
    SenseVoiceModel = None

try:
    from .qwen3_asr_model import Qwen3ASRModel
except ImportError:
    Qwen3ASRModel = None

try:
    from .vibevoice_asr_model import VibeVoiceASRModel
except ImportError:
    VibeVoiceASRModel = None


# Audio separation utilities (替代 SpeechBrain)
from .asteroid_model import AsteroidSeparator
from .silero_vad_model import SileroVAD

__all__ = [
    # Base classes
    "BaseASRModel",
    "ASRConfig",
    "TranscriptionResult",
    "TranscriptionSegment",
    "TranscriptionWord",
    "Language",
    # Whisper variants
    "WhisperModel",
    "TransformersWhisperModel",
    "WhisperXModel",
    # Other ASR models
    "FunASRModel",
    "SenseVoiceModel",
    "Qwen3ASRModel",
    "VibeVoiceASRModel",
    # Audio utilities (人声分离替代方案)
    "AsteroidSeparator",
    "SileroVAD",
]




