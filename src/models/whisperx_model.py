"""
WhisperX Model Adapter
Wraps faster-whisper/whisperx for transcription with word-level timestamps and diarization.
"""
from typing import List, Optional, Dict, Any
import numpy as np
import warnings

from .base_asr import (
    BaseASRModel, ASRConfig, TranscriptionResult,
    TranscriptionSegment, TranscriptionWord, Language
)

# Suppress known non-critical warnings
warnings.filterwarnings('ignore', message='.*Triton kernels.*')
warnings.filterwarnings('ignore', message='.*pkg_resources is deprecated.*')


def _get_hf_token() -> Optional[str]:
    """Get HuggingFace token from config file."""
    try:
        from src.utils.config import get_config
        return get_config().api_keys.huggingface_token or None
    except Exception:
        return None


class WhisperXModel(BaseASRModel):
    """
    WhisperX ASR model adapter.
    Uses faster-whisper for efficient transcription with optional speaker diarization.
    Falls back to standard OpenAI Whisper on ROCm/AMD GPUs.
    """

    MODEL_SIZES = ["tiny", "base", "small", "medium", "large-v2", "large-v3"]

    def __init__(self, config: Optional[ASRConfig] = None):
        super().__init__(config)
        self._align_model = None
        self._diarize_model = None
        self._metadata = None
        self._use_standard_whisper = False  # Flag for ROCm fallback
        self._device = "cpu"
        self._device_index = 0

    def _resolve_whisperx_device(self) -> tuple[str, int]:
        """
        Resolve runtime device for whisperx APIs.

        whisperx APIs generally expect "cuda"/"cpu"; for multi-GPU we set CUDA current device.
        """
        if self._device.startswith("cuda"):
            idx = 0
            if ":" in self._device:
                try:
                    idx = int(self._device.split(":", 1)[1])
                except Exception:
                    idx = 0
            return "cuda", idx
        return "cpu", 0

    @property
    def name(self) -> str:
        return f"WhisperX ({self.config.model_size})"

    def load_model(self) -> None:
        """Load WhisperX model."""
        if self._is_loaded:
            return

        try:
            import whisperx
            from src.utils.device import is_rocm_available, is_cuda_available

            device = self.config.device
            compute_type = self.config.compute_type
            self._device = device
            device_index = 0
            whisperx_device = device

            # Handle different device types
            # WhisperX/faster-whisper uses ctranslate2 which only supports NVIDIA CUDA, not ROCm or DirectML
            if device.startswith("cuda"):
                if is_rocm_available():
                    # ROCm detected - ctranslate2 doesn't support ROCm
                    # Fallback to standard whisper which uses PyTorch (ROCm compatible)
                    print("Note: WhisperX/faster-whisper doesn't support ROCm, using standard Whisper with PyTorch")
                    self._load_standard_whisper()
                    return
                elif not is_cuda_available():
                    # No NVIDIA CUDA available
                    print("Note: CUDA not available, falling back to CPU")
                    device = "cpu"
                    compute_type = "int8"
                else:
                    whisperx_device = "cuda"
                    if ":" in device:
                        try:
                            device_index = int(device.split(":", 1)[1])
                        except Exception:
                            device_index = 0
                    self._device = f"cuda:{device_index}"
                    self._device_index = device_index

            # Handle DirectML and other unsupported devices
            if device.startswith("xpu") or device == "dml":
                # WhisperX doesn't natively support Intel XPU or DirectML
                # Fall back to standard Whisper which supports DirectML via torch-directml
                print(f"Note: WhisperX doesn't support {device}, using standard Whisper with DirectML/PyTorch")
                self._load_standard_whisper()
                return

            # Adjust compute type for CPU
            if device == "cpu" and compute_type == "float16":
                compute_type = "int8"
                self._device = "cpu"
                self._device_index = 0

            load_kwargs = {
                "compute_type": compute_type,
                "language": self.config.language.value if self.config.language != Language.AUTO else None
            }
            if whisperx_device == "cuda":
                load_kwargs["device_index"] = device_index

            try:
                self._model = whisperx.load_model(
                    self.config.model_size,
                    device=whisperx_device,
                    **load_kwargs
                )
            except TypeError:
                # Backward compatibility for whisperx versions without `device_index`.
                load_kwargs.pop("device_index", None)
                if whisperx_device == "cuda":
                    try:
                        import torch
                        torch.cuda.set_device(device_index)
                    except Exception:
                        pass
                self._model = whisperx.load_model(
                    self.config.model_size,
                    device=whisperx_device,
                    **load_kwargs
                )

            self._is_loaded = True

        except ImportError:
            # Fallback to standard whisper
            self._load_standard_whisper()
        except RuntimeError as e:
            # Handle CUDA/ROCm runtime errors
            error_msg = str(e).lower()
            if "cuda" in error_msg or "driver" in error_msg:
                print(f"CUDA error detected: {e}")
                print("Falling back to standard Whisper with PyTorch...")
                self._load_standard_whisper()
            else:
                raise

    def _load_standard_whisper(self) -> None:
        """Fallback to standard OpenAI whisper (uses PyTorch, supports ROCm and DirectML)."""
        import os
        import whisper
        from src.utils.device import get_torch_device, is_rocm_available, is_directml_available

        # Set ROCm optimization environment variables
        if is_rocm_available():
            os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
            # Limit memory to prevent OOM on AMD GPUs
            os.environ.setdefault("PYTORCH_HIP_ALLOC_CONF", "max_split_size_mb:512")

        # Use PyTorch device detection which properly handles ROCm and DirectML
        device = get_torch_device(self.config.device)
        self._device = device

        print(f"Loading standard Whisper on device: {device}")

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
        self._use_standard_whisper = True  # Flag to use different transcribe method

    def unload_model(self) -> None:
        """Unload model from memory."""
        print("Unloading WhisperX model...")

        try:
            if self._model is not None:
                del self._model
                self._model = None
        except Exception as e:
            print(f"Warning: Error deleting WhisperX model: {e}")
            self._model = None

        try:
            if self._align_model is not None:
                del self._align_model
                self._align_model = None
        except Exception as e:
            print(f"Warning: Error deleting align model: {e}")
            self._align_model = None

        try:
            if self._diarize_model is not None:
                del self._diarize_model
                self._diarize_model = None
        except Exception as e:
            print(f"Warning: Error deleting diarize model: {e}")
            self._diarize_model = None

        self._is_loaded = False

        # Clear GPU cache safely (CUDA or ROCm)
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

        print("WhisperX model unloaded")

    def transcribe(self,
                   audio_path: str,
                   language: Optional[str] = None,
                   **kwargs) -> TranscriptionResult:
        """
        Transcribe audio using WhisperX.

        Args:
            audio_path: Path to audio file.
            language: Language code (e.g., 'zh', 'en') or None for auto.
            **kwargs: Additional options.

        Returns:
            TranscriptionResult with segments.
        """
        if not self._is_loaded:
            self.load_model()

        # Use standard whisper transcribe if we fell back to it (ROCm/AMD)
        if self._use_standard_whisper:
            return self._transcribe_standard(audio_path, language)

        try:
            import whisperx

            # Load audio
            audio = whisperx.load_audio(audio_path)

            # Transcribe
            result = self._model.transcribe(
                audio,
                batch_size=self.config.batch_size,
                language=language
            )

            detected_language = result.get("language", language)

            # Align whisper output for word-level timestamps
            if self.config.word_timestamps:
                result = self._align_transcription(audio, result, detected_language)

            return self._convert_result(result, detected_language)

        except ImportError:
            # Standard whisper fallback
            return self._transcribe_standard(audio_path, language)

    def _align_transcription(self, audio: np.ndarray, result: Dict, language: str) -> Dict:
        """Align transcription for word-level timestamps."""
        try:
            import whisperx
            runtime_device, runtime_idx = self._resolve_whisperx_device()
            if runtime_device == "cuda":
                try:
                    import torch
                    torch.cuda.set_device(runtime_idx)
                except Exception:
                    pass

            if self._align_model is None or self._metadata is None:
                self._align_model, self._metadata = whisperx.load_align_model(
                    language_code=language,
                    device=runtime_device
                )

            result = whisperx.align(
                result["segments"],
                self._align_model,
                self._metadata,
                audio,
                runtime_device,
                return_char_alignments=False
            )
            return result
        except Exception:
            return result

    def _transcribe_standard(self, audio_path: str, language: Optional[str]) -> TranscriptionResult:
        """Transcribe using standard whisper."""
        from src.utils.device import is_rocm_available

        options = {
            "task": self.config.task,
            "beam_size": self.config.beam_size,
            "word_timestamps": self.config.word_timestamps
        }
        if language:
            options["language"] = language

        # On ROCm/AMD GPUs, use fp32 to avoid potential fp16 issues
        if is_rocm_available():
            options["fp16"] = False

        result = self._model.transcribe(audio_path, **options)
        return self._convert_whisper_result(result)

    def transcribe_with_diarization(self,
                                    audio_path: str,
                                    num_speakers: Optional[int] = None,
                                    diarization_backend: str = "auto",
                                    hf_token: Optional[str] = None,
                                    **kwargs) -> TranscriptionResult:
        """
        Transcribe with speaker diarization.

        Args:
            audio_path: Path to audio file.
            num_speakers: Expected number of speakers.
            diarization_backend: Which backend to use (auto uses WhisperX's pyannote if available).
            hf_token: HuggingFace token for pyannote models.
            **kwargs: Additional options.

        Returns:
            TranscriptionResult with speaker labels.
        """
        if not self._is_loaded:
            self.load_model()

        # Try WhisperX native diarization first if backend is auto or pyannote
        if diarization_backend.lower() in ["auto", "pyannote"]:
            try:
                import whisperx

                # Get HF token from config if not provided
                hf_token = hf_token or _get_hf_token()

                # Load audio
                audio = whisperx.load_audio(audio_path)

                # Transcribe
                result = self._model.transcribe(
                    audio,
                    batch_size=self.config.batch_size,
                    language=kwargs.get("language")
                )

                detected_language = result.get("language")

                # Align for word-level timestamps (required for diarization)
                result = self._align_transcription(audio, result, detected_language)

                # Load diarization model
                if self._diarize_model is None:
                    runtime_device, runtime_idx = self._resolve_whisperx_device()
                    if runtime_device == "cuda":
                        try:
                            import torch
                            torch.cuda.set_device(runtime_idx)
                        except Exception:
                            pass
                    self._diarize_model = whisperx.DiarizationPipeline(
                        use_auth_token=hf_token,
                        device=runtime_device
                    )

                # Run diarization
                diarize_segments = self._diarize_model(
                    audio_path,
                    min_speakers=num_speakers,
                    max_speakers=num_speakers
                )

                # Assign speakers to words/segments
                result = whisperx.assign_word_speakers(diarize_segments, result)

                return self._convert_result(result, detected_language, include_speakers=True)

            except Exception as e:
                print(f"WhisperX native diarization failed: {e}")
                # Fall through to external diarization

        # Use external diarization backend
        result = self.transcribe(audio_path, **kwargs)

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
            print(f"External diarization failed: {e}")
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

    def _convert_result(self,
                        result: Dict,
                        language: Optional[str],
                        include_speakers: bool = False) -> TranscriptionResult:
        """Convert WhisperX result to TranscriptionResult."""
        segments = []
        full_text_parts = []

        for seg in result.get("segments", []):
            words = []
            for word_info in seg.get("words", []):
                words.append(TranscriptionWord(
                    text=word_info.get("word", ""),
                    start=word_info.get("start", 0),
                    end=word_info.get("end", 0),
                    confidence=word_info.get("score", 1.0)
                ))

            segment = TranscriptionSegment(
                text=seg.get("text", "").strip(),
                start=seg.get("start", 0),
                end=seg.get("end", 0),
                speaker=seg.get("speaker") if include_speakers else None,
                language=language,
                words=words
            )
            segments.append(segment)
            full_text_parts.append(segment.text)

        return TranscriptionResult(
            segments=segments,
            text=" ".join(full_text_parts),
            language=language,
            duration=segments[-1].end if segments else 0
        )

    def _convert_whisper_result(self, result: Dict) -> TranscriptionResult:
        """Convert standard Whisper result to TranscriptionResult."""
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

