"""
Configuration Manager
Handles loading and saving application configuration from YAML file.
"""
import os
from pathlib import Path
from typing import Any, Optional, Dict
from dataclasses import dataclass, field
import shutil


# Default config file paths
CONFIG_DIR = Path(__file__).parent.parent.parent  # Project root
CONFIG_FILE = CONFIG_DIR / "config.yaml"
CONFIG_EXAMPLE = CONFIG_DIR / "config.example.yaml"


@dataclass
class APIKeysConfig:
    """API keys configuration (only HuggingFace token for diarization)."""
    huggingface_token: str = ""


@dataclass
class WhisperConfig:
    """Whisper model configuration."""
    model_size: str = "large-v3"
    device: str = "auto"  # auto, cuda, cpu (auto detects CUDA/ROCm)
    compute_type: str = "auto"  # auto, float16, int8, float32
    batch_size: int = 16
    beam_size: int = 5
    word_timestamps: bool = True
    vad_filter: bool = True


@dataclass
class FunASRConfig:
    """FunASR model configuration."""
    model_type: str = "paraformer"
    enable_punctuation: bool = True
    enable_vad: bool = True
    gpu_memory_fraction: float = 0.9  # Limit GPU memory to prevent system freeze


@dataclass
class SenseVoiceConfig:
    """SenseVoice model configuration."""
    model_variant: str = "small"
    keep_emotions: bool = True
    keep_events: bool = True


@dataclass
class Qwen3Config:
    """Qwen3 ASR model configuration."""
    model_variant: str = "1.7b"  # 0.6b, 1.7b
    enable_force_alignment: bool = False  # Enable word-level timestamps via Qwen3-ForcedAligner
    gpu_memory_fraction: float = 0.9


@dataclass
class VibeVoiceConfig:
    """VibeVoice ASR model configuration."""
    hotwords: str = ""  # Custom hotwords for better recognition (names, terms)
    gpu_memory_fraction: float = 0.9


@dataclass
class ModelsConfig:
    """Models configuration."""
    default_model: str = "whisperx-large-v3"
    whisper: WhisperConfig = field(default_factory=WhisperConfig)
    funasr: FunASRConfig = field(default_factory=FunASRConfig)
    sensevoice: SenseVoiceConfig = field(default_factory=SenseVoiceConfig)
    qwen3: Qwen3Config = field(default_factory=Qwen3Config)
    vibevoice: VibeVoiceConfig = field(default_factory=VibeVoiceConfig)


@dataclass
class DiarizationConfig:
    """Speaker diarization configuration."""
    default_backend: str = "auto"
    max_speakers: int = 10
    merge_gap_threshold: float = 0.5


@dataclass
class SegmentationConfig:
    """Audio segmentation configuration."""
    strategy: str = "hybrid"
    target_duration: float = 30.0
    min_segment_length: float = 5.0
    max_segment_length: float = 60.0
    overlap: float = 0.5
    silence_threshold: float = -40.0
    min_silence_duration: float = 0.3


@dataclass
class VocalSeparationConfig:
    """Vocal separation configuration."""
    enabled: bool = False
    model: str = "htdemucs"


@dataclass
class AudioConfig:
    """Audio processing configuration."""
    sample_rate: int = 16000
    mono: bool = True
    segmentation: SegmentationConfig = field(default_factory=SegmentationConfig)
    vocal_separation: VocalSeparationConfig = field(default_factory=VocalSeparationConfig)


@dataclass
class OutputConfig:
    """Output configuration."""
    output_dir: str = "output"  # Default to 'output' folder in project root
    default_format: str = "srt"
    auto_save: bool = False
    include_speakers: bool = True


@dataclass
class AppConfig:
    """Application configuration."""
    temp_dir: str = ""
    cleanup_temp: bool = True
    language: str = "en"
    theme: str = "system"
    check_updates: bool = False


@dataclass
class LoggingConfig:
    """Logging configuration."""
    level: str = "INFO"
    log_dir: str = ""
    max_file_size: int = 10
    backup_count: int = 5


@dataclass
class Config:
    """Root configuration class."""
    api_keys: APIKeysConfig = field(default_factory=APIKeysConfig)
    models: ModelsConfig = field(default_factory=ModelsConfig)
    diarization: DiarizationConfig = field(default_factory=DiarizationConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    app: AppConfig = field(default_factory=AppConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)


class ConfigManager:
    """
    Configuration manager for loading and saving YAML config.
    """

    _instance: Optional['ConfigManager'] = None
    _config: Optional[Config] = None

    def __new__(cls):
        """Singleton pattern."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        if self._config is None:
            self.load()

    @property
    def config(self) -> Config:
        """Get current configuration."""
        if self._config is None:
            self.load()
        return self._config

    def load(self, config_path: Optional[Path] = None) -> Config:
        """
        Load configuration from YAML file.

        Args:
            config_path: Path to config file. Uses default if None.

        Returns:
            Config object.
        """
        config_path = config_path or CONFIG_FILE

        # Create config from example if not exists
        if not config_path.exists():
            if CONFIG_EXAMPLE.exists():
                shutil.copy(CONFIG_EXAMPLE, config_path)
            else:
                # Create default config
                self._config = Config()
                self.save(config_path)
                return self._config

        try:
            import yaml

            with open(config_path, 'r', encoding='utf-8') as f:
                data = yaml.safe_load(f) or {}

            self._config = self._dict_to_config(data)

        except ImportError:
            # PyYAML not installed, use defaults
            self._config = Config()
        except Exception as e:
            print(f"Error loading config: {e}, using defaults")
            self._config = Config()

        return self._config

    def save(self, config_path: Optional[Path] = None) -> None:
        """
        Save configuration to YAML file.

        Args:
            config_path: Path to config file. Uses default if None.
        """
        config_path = config_path or CONFIG_FILE

        try:
            import yaml

            data = self._config_to_dict(self._config)

            with open(config_path, 'w', encoding='utf-8') as f:
                yaml.dump(data, f, default_flow_style=False, allow_unicode=True, sort_keys=False)

        except ImportError:
            print("PyYAML not installed, cannot save config")
        except Exception as e:
            print(f"Error saving config: {e}")

    def _dict_to_config(self, data: Dict) -> Config:
        """Convert dictionary to Config object."""
        config = Config()

        # API Keys (only HuggingFace token)
        if 'api_keys' in data:
            ak = data['api_keys']
            config.api_keys = APIKeysConfig(
                huggingface_token=ak.get('huggingface_token', ''),
            )

        # Models
        if 'models' in data:
            m = data['models']
            config.models.default_model = m.get('default_model', 'whisperx-large-v3')

            if 'whisper' in m:
                w = m['whisper']
                config.models.whisper = WhisperConfig(
                    model_size=w.get('model_size', 'large-v3'),
                    device=w.get('device', 'auto'),
                    compute_type=w.get('compute_type', 'auto'),
                    batch_size=w.get('batch_size', 16),
                    beam_size=w.get('beam_size', 5),
                    word_timestamps=w.get('word_timestamps', True),
                    vad_filter=w.get('vad_filter', True),
                )

            if 'funasr' in m:
                f = m['funasr']
                config.models.funasr = FunASRConfig(
                    model_type=f.get('model_type', 'paraformer'),
                    enable_punctuation=f.get('enable_punctuation', True),
                    enable_vad=f.get('enable_vad', True),
                )

            if 'sensevoice' in m:
                s = m['sensevoice']
                config.models.sensevoice = SenseVoiceConfig(
                    model_variant=s.get('model_variant', 'small'),
                    keep_emotions=s.get('keep_emotions', True),
                    keep_events=s.get('keep_events', True),
                )

            if 'qwen3' in m:
                q = m['qwen3']
                config.models.qwen3 = Qwen3Config(
                    model_variant=q.get('model_variant', 'turbo'),
                    enable_force_alignment=q.get('enable_force_alignment', False),
                    gpu_memory_fraction=q.get('gpu_memory_fraction', 0.9),
                )

            if 'vibevoice' in m:
                v = m['vibevoice']
                config.models.vibevoice = VibeVoiceConfig(
                    hotwords=v.get('hotwords', ''),
                    gpu_memory_fraction=v.get('gpu_memory_fraction', 0.9),
                )

        # Diarization
        if 'diarization' in data:
            d = data['diarization']
            config.diarization = DiarizationConfig(
                default_backend=d.get('default_backend', 'auto'),
                max_speakers=d.get('max_speakers', 10),
                merge_gap_threshold=d.get('merge_gap_threshold', 0.5),
            )

        # Audio
        if 'audio' in data:
            a = data['audio']
            config.audio.sample_rate = a.get('sample_rate', 16000)
            config.audio.mono = a.get('mono', True)

            if 'segmentation' in a:
                seg = a['segmentation']
                config.audio.segmentation = SegmentationConfig(
                    strategy=seg.get('strategy', 'hybrid'),
                    target_duration=seg.get('target_duration', 30.0),
                    min_segment_length=seg.get('min_segment_length', 5.0),
                    max_segment_length=seg.get('max_segment_length', 60.0),
                    overlap=seg.get('overlap', 0.5),
                    silence_threshold=seg.get('silence_threshold', -40.0),
                    min_silence_duration=seg.get('min_silence_duration', 0.3),
                )

            if 'vocal_separation' in a:
                vs = a['vocal_separation']
                config.audio.vocal_separation = VocalSeparationConfig(
                    enabled=vs.get('enabled', False),
                    model=vs.get('model', 'htdemucs'),
                )

        # Output
        if 'output' in data:
            o = data['output']
            config.output = OutputConfig(
                output_dir=o.get('output_dir', ''),
                default_format=o.get('default_format', 'srt'),
                auto_save=o.get('auto_save', False),
                include_speakers=o.get('include_speakers', True),
            )

        # App
        if 'app' in data:
            ap = data['app']
            config.app = AppConfig(
                temp_dir=ap.get('temp_dir', ''),
                cleanup_temp=ap.get('cleanup_temp', True),
                language=ap.get('language', 'en'),
                theme=ap.get('theme', 'system'),
                check_updates=ap.get('check_updates', False),
            )

        # Logging
        if 'logging' in data:
            lg = data['logging']
            config.logging = LoggingConfig(
                level=lg.get('level', 'INFO'),
                log_dir=lg.get('log_dir', ''),
                max_file_size=lg.get('max_file_size', 10),
                backup_count=lg.get('backup_count', 5),
            )

        return config

    def _config_to_dict(self, config: Config) -> Dict:
        """Convert Config object to dictionary."""
        return {
            'api_keys': {
                'huggingface_token': config.api_keys.huggingface_token,
            },
            'models': {
                'default_model': config.models.default_model,
                'whisper': {
                    'model_size': config.models.whisper.model_size,
                    'device': config.models.whisper.device,
                    'compute_type': config.models.whisper.compute_type,
                    'batch_size': config.models.whisper.batch_size,
                    'beam_size': config.models.whisper.beam_size,
                    'word_timestamps': config.models.whisper.word_timestamps,
                    'vad_filter': config.models.whisper.vad_filter,
                },
                'funasr': {
                    'model_type': config.models.funasr.model_type,
                    'enable_punctuation': config.models.funasr.enable_punctuation,
                    'enable_vad': config.models.funasr.enable_vad,
                },
                'sensevoice': {
                    'model_variant': config.models.sensevoice.model_variant,
                    'keep_emotions': config.models.sensevoice.keep_emotions,
                    'keep_events': config.models.sensevoice.keep_events,
                },
                'qwen3': {
                    'model_variant': config.models.qwen3.model_variant,
                    'enable_force_alignment': config.models.qwen3.enable_force_alignment,
                    'gpu_memory_fraction': config.models.qwen3.gpu_memory_fraction,
                },
                'vibevoice': {
                    'hotwords': config.models.vibevoice.hotwords,
                    'gpu_memory_fraction': config.models.vibevoice.gpu_memory_fraction,
                },
            },
            'diarization': {
                'default_backend': config.diarization.default_backend,
                'max_speakers': config.diarization.max_speakers,
                'merge_gap_threshold': config.diarization.merge_gap_threshold,
            },
            'audio': {
                'sample_rate': config.audio.sample_rate,
                'mono': config.audio.mono,
                'segmentation': {
                    'strategy': config.audio.segmentation.strategy,
                    'target_duration': config.audio.segmentation.target_duration,
                    'min_segment_length': config.audio.segmentation.min_segment_length,
                    'max_segment_length': config.audio.segmentation.max_segment_length,
                    'overlap': config.audio.segmentation.overlap,
                    'silence_threshold': config.audio.segmentation.silence_threshold,
                    'min_silence_duration': config.audio.segmentation.min_silence_duration,
                },
                'vocal_separation': {
                    'enabled': config.audio.vocal_separation.enabled,
                    'model': config.audio.vocal_separation.model,
                },
            },
            'output': {
                'output_dir': config.output.output_dir,
                'default_format': config.output.default_format,
                'auto_save': config.output.auto_save,
                'include_speakers': config.output.include_speakers,
            },
            'app': {
                'temp_dir': config.app.temp_dir,
                'cleanup_temp': config.app.cleanup_temp,
                'language': config.app.language,
                'theme': config.app.theme,
                'check_updates': config.app.check_updates,
            },
            'logging': {
                'level': config.logging.level,
                'log_dir': config.logging.log_dir,
                'max_file_size': config.logging.max_file_size,
                'backup_count': config.logging.backup_count,
            },
        }

    def get(self, key: str, default: Any = None) -> Any:
        """
        Get config value by dot-notation key.

        Example: config.get('api_keys.openai_api_key')
        """
        keys = key.split('.')
        value = self._config

        for k in keys:
            if hasattr(value, k):
                value = getattr(value, k)
            else:
                return default

        return value

    def set(self, key: str, value: Any) -> None:
        """
        Set config value by dot-notation key.

        Example: config.set('api_keys.openai_api_key', 'sk-xxx')
        """
        keys = key.split('.')
        obj = self._config

        for k in keys[:-1]:
            if hasattr(obj, k):
                obj = getattr(obj, k)
            else:
                return

        if hasattr(obj, keys[-1]):
            setattr(obj, keys[-1], value)


# Global config instance
_config_manager: Optional[ConfigManager] = None


def get_config() -> Config:
    """Get the global configuration object."""
    global _config_manager
    if _config_manager is None:
        _config_manager = ConfigManager()
    return _config_manager.config


def get_config_manager() -> ConfigManager:
    """Get the global configuration manager."""
    global _config_manager
    if _config_manager is None:
        _config_manager = ConfigManager()
    return _config_manager


def reload_config() -> Config:
    """Reload configuration from file."""
    global _config_manager
    _config_manager = ConfigManager()
    _config_manager.load()
    return _config_manager.config

