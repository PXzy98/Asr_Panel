"""
Application Controller
Manages the application logic and coordinates between UI and core modules.
"""
from typing import Optional, Dict

from PyQt6.QtCore import QObject, pyqtSignal

from src.core.audio_processor import AudioProcessor
from src.core.task_manager import TaskManager
from src.models.base_asr import ASRConfig
from src.utils.config import get_config, get_config_manager


class AppController(QObject):
    """
    Application controller.
    Coordinates between UI and core processing modules.
    """

    # Signals for UI updates
    task_started = pyqtSignal(str)
    task_progress = pyqtSignal(str, int, int, str)  # task_id, current, total, message
    task_completed = pyqtSignal(str, object)  # task_id, result
    task_failed = pyqtSignal(str, str)  # task_id, error
    task_cancelled = pyqtSignal(str)

    def __init__(self):
        super().__init__()

        # Load configuration from config.yaml
        self.config = get_config()
        self.config_manager = get_config_manager()

        # Initialize audio processor
        temp_dir = self.config.app.temp_dir or None
        self.audio_processor = AudioProcessor(
            temp_dir=temp_dir,
            sample_rate=self.config.audio.sample_rate,
            mono=self.config.audio.mono
        )

        # Initialize task manager with model factory
        self.task_manager = TaskManager(self._create_model)

        # Connect task manager signals
        self.task_manager.task_started.connect(self.task_started)
        self.task_manager.task_progress.connect(self.task_progress)
        self.task_manager.task_completed.connect(self._on_task_completed)
        self.task_manager.task_failed.connect(self.task_failed)
        self.task_manager.task_cancelled.connect(self.task_cancelled)

        # Current task tracking
        self._current_task_id: Optional[str] = None
        self._models_cache: Dict[str, object] = {}

    def _create_model(self, model_name: str):
        """
        Factory function to create ASR model instances.

        Args:
            model_name: Model identifier string.
                Local models: whisperx-*, funasr-*, sensevoice-*
                Remote APIs: openai-api, groq-api, azure-api, custom-api

        Returns:
            ASR model instance.
        """
        # Load settings from config file
        whisper_cfg = self.config.models.whisper

        config = ASRConfig(
            device=whisper_cfg.device,
            compute_type=whisper_cfg.compute_type,
            batch_size=whisper_cfg.batch_size,
            beam_size=whisper_cfg.beam_size,
            word_timestamps=whisper_cfg.word_timestamps,
            vad_filter=whisper_cfg.vad_filter
        )

        # Remote API models
        if model_name.endswith("-api") or model_name.startswith("api-"):
            from src.models.remote_api import get_remote_model

            api_name = model_name.replace("-api", "").replace("api-", "")
            api_keys = self.config.api_keys

            # Get appropriate API key from config
            api_key = None
            kwargs = {"config": config}

            if api_name == "openai":
                api_key = api_keys.openai_api_key
                if api_keys.openai_base_url:
                    kwargs["base_url"] = api_keys.openai_base_url
            elif api_name == "groq":
                api_key = api_keys.groq_api_key
            elif api_name == "azure":
                api_key = api_keys.azure_api_key
                kwargs["endpoint"] = api_keys.azure_endpoint
                kwargs["deployment_name"] = api_keys.azure_deployment_name
            elif api_name == "custom":
                api_key = api_keys.custom_api_key
                kwargs["api_url"] = api_keys.custom_api_url

            kwargs["api_key"] = api_key or None
            return get_remote_model(api_name, **kwargs)

        # Local models
        # AMD GPU optimized Whisper (using Transformers)
        if model_name.startswith("transformers-whisper"):
            from src.models.transformers_whisper_model import TransformersWhisperModel

            # Parse model size from name
            if "large-v3" in model_name:
                config.model_size = "large-v3"
            elif "large-v2" in model_name:
                config.model_size = "large-v2"
            elif "medium" in model_name:
                config.model_size = "medium"
            elif "small" in model_name:
                config.model_size = "small"
            elif "base" in model_name:
                config.model_size = "base"
            elif "tiny" in model_name:
                config.model_size = "tiny"
            else:
                config.model_size = "medium"

            return TransformersWhisperModel(config)

        elif model_name.startswith("whisperx"):
            from src.models.whisperx_model import WhisperXModel

            # Parse model size from name
            if "large-v3" in model_name:
                config.model_size = "large-v3"
            elif "large-v2" in model_name:
                config.model_size = "large-v2"
            elif "medium" in model_name:
                config.model_size = "medium"
            elif "small" in model_name:
                config.model_size = "small"
            elif "base" in model_name:
                config.model_size = "base"
            elif "tiny" in model_name:
                config.model_size = "tiny"
            else:
                config.model_size = whisper_cfg.model_size

            return WhisperXModel(config)

        elif model_name.startswith("whisper-"):
            # Standard Whisper (PyTorch/ROCm compatible)
            from src.models.whisper_model import WhisperModel

            # Parse model size from name
            if "large-v3" in model_name:
                config.model_size = "large-v3"
            elif "large-v2" in model_name:
                config.model_size = "large-v2"
            elif "medium" in model_name:
                config.model_size = "medium"
            elif "small" in model_name:
                config.model_size = "small"
            elif "base" in model_name:
                config.model_size = "base"
            elif "tiny" in model_name:
                config.model_size = "tiny"
            else:
                config.model_size = whisper_cfg.model_size

            return WhisperModel(config)

        elif model_name.startswith("funasr"):
            from src.models.funasr_model import FunASRModel

            funasr_cfg = self.config.models.funasr
            model_type = funasr_cfg.model_type
            if "en" in model_name:
                model_type = "paraformer-en"

            return FunASRModel(
                config,
                model_type=model_type,
                gpu_memory_fraction=funasr_cfg.gpu_memory_fraction
            )

        elif model_name.startswith("sensevoice"):
            from src.models.sensevoice_model import SenseVoiceModel

            sv_cfg = self.config.models.sensevoice
            variant = sv_cfg.model_variant
            if "large" in model_name:
                # Large variant not available, fallback to small
                print("Note: SenseVoice Large not available, using Small variant")
                variant = "small"

            return SenseVoiceModel(
                config,
                model_variant=variant,
                keep_emotions=sv_cfg.keep_emotions,
                keep_events=sv_cfg.keep_events
            )

        else:
            # Default to WhisperX
            from src.models.whisperx_model import WhisperXModel
            return WhisperXModel(config)

    def get_media_duration(self, file_path: str) -> float:
        """Get duration of media file."""
        return self.audio_processor.get_media_duration(file_path)

    def start_transcription(self,
                            file_path: str,
                            model_name: str,
                            language: Optional[str] = None,
                            enable_diarization: bool = False,
                            num_speakers: Optional[int] = None,
                            diarization_backend: str = "auto",
                            use_segmentation: bool = True,
                            separate_vocals: bool = False,
                            streaming_output_path: str = None,
                            streaming_format: str = 'txt'):
        """
        Start a transcription task.

        Args:
            file_path: Path to audio/video file.
            model_name: Name of ASR model to use.
            language: Language code or None for auto-detect.
            enable_diarization: Whether to enable speaker diarization.
            num_speakers: Expected number of speakers (None for auto).
            diarization_backend: Which diarization backend to use (auto, speechbrain, resemblyzer, pyannote, simple).
            use_segmentation: Whether to segment long audio.
            separate_vocals: Whether to separate vocals from music.
            streaming_output_path: Path to write streaming output (optional).
            streaming_format: Format for streaming output ('txt', 'srt', 'vtt', 'json').
        """
        # Preprocess if needed
        audio_path = file_path

        # Extract audio from video if needed
        if self.audio_processor.is_video_file(file_path):
            audio_path = self.audio_processor.extract_audio(file_path)

        # Separate vocals if requested
        if separate_vocals:
            vocals_path, _ = self.audio_processor.separate_vocals(audio_path)
            audio_path = vocals_path

        # Create task
        task_id = self.task_manager.create_task(
            audio_path=audio_path,
            model_name=model_name,
            language=language,
            enable_diarization=enable_diarization,
            num_speakers=num_speakers,
            diarization_backend=diarization_backend
        )

        self._current_task_id = task_id

        # Determine if we should use segmentation
        try:
            duration = self.get_media_duration(audio_path)
            # Use segmentation for files longer than 60 seconds
            should_segment = use_segmentation and duration > 60
        except Exception:
            should_segment = use_segmentation

        seg_cfg = self.config.audio.segmentation
        segment_duration = seg_cfg.target_duration

        # Start task with streaming output support
        self.task_manager.start_task(
            task_id,
            use_segmentation=should_segment,
            audio_processor=self.audio_processor if should_segment else None,
            segment_duration=float(segment_duration),
            streaming_output_path=streaming_output_path,
            streaming_format=streaming_format,
            config=self.config
        )

    def cancel_current_task(self):
        """Cancel the current running task."""
        if self._current_task_id:
            self.task_manager.cancel_task(self._current_task_id)

    def _on_task_completed(self, task_id: str, result):
        """Handle task completion."""
        self.task_completed.emit(task_id, result)

    def cleanup(self):
        """Cleanup resources."""
        if self.config.app.cleanup_temp:
            self.audio_processor.cleanup()

    def save_config(self):
        """Save current configuration to file."""
        self.config_manager.save()

    def get_hf_token(self) -> str:
        """Get HuggingFace token from config."""
        return self.config.api_keys.huggingface_token

