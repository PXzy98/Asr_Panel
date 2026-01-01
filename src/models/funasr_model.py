"""
FunASR Model Adapter
Wraps Alibaba's FunASR for transcription with punctuation and speaker diarization.
"""
import gc
from typing import List, Optional, Dict, Any

from .base_asr import (
    BaseASRModel, ASRConfig, TranscriptionResult,
    TranscriptionSegment, TranscriptionWord, Language
)


def _limit_gpu_memory(device: str, fraction: float = 0.7):
    """
    Limit GPU memory usage to prevent system freeze.

    Args:
        device: Device string like "cuda:0"
        fraction: Fraction of GPU memory to use (0.0-1.0)
    """
    try:
        import torch
        if torch.cuda.is_available() and device.startswith("cuda"):
            device_id = int(device.split(":")[-1]) if ":" in device else 0
            # Set memory fraction
            torch.cuda.set_per_process_memory_fraction(fraction, device_id)
            # Empty cache before loading
            torch.cuda.empty_cache()
            gc.collect()
    except Exception as e:
        print(f"Warning: Could not limit GPU memory: {e}")


def _clear_memory():
    """Clear GPU and CPU memory."""
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
    except Exception:
        pass


class FunASRModel(BaseASRModel):
    """
    FunASR model adapter.
    Supports Paraformer, SenseVoice, and other FunASR models.
    """

    # Available FunASR model types
    MODEL_TYPES = {
        "paraformer": "paraformer-zh",
        "paraformer-en": "paraformer-en",
        "sensevoice": "iic/SenseVoiceSmall",
        # Note: Large version not available in current ModelScope
        # "sensevoice-large": "iic/SenseVoiceLarge",  # Not available
    }

    def __init__(self,
                 config: Optional[ASRConfig] = None,
                 model_type: str = "paraformer",
                 gpu_memory_fraction: float = 0.9):
        """
        Initialize FunASR model.

        Args:
            config: ASR configuration
            model_type: Type of FunASR model
            gpu_memory_fraction: Fraction of GPU memory to use (0.0-1.0)
        """
        super().__init__(config)
        self.model_type = model_type
        self._vad_model = None
        self._punc_model = None
        self._device = "cpu"
        self._gpu_memory_fraction = gpu_memory_fraction
        self._vad_loaded = False
        self._punc_loaded = False

    @property
    def name(self) -> str:
        return f"FunASR ({self.model_type})"

    def load_model(self) -> None:
        """Load FunASR model with memory management."""
        if self._is_loaded:
            return

        from funasr import AutoModel

        model_name = self.MODEL_TYPES.get(self.model_type, self.model_type)

        # Determine device
        device = self.config.device
        self._device = device

        # FunASR supports cuda and cpu
        # For other devices, fallback to cpu
        if device in ("xpu", "dml"):
            print(f"Note: FunASR doesn't support {device}, falling back to CPU")
            device = "cpu"
            self._device = device
        elif device == "cuda":
            device = "cuda:0"
            self._device = device

        # Limit GPU memory to prevent system freeze
        if device.startswith("cuda"):
            print(f"Limiting GPU memory to {self._gpu_memory_fraction * 100:.0f}%...")
            _limit_gpu_memory(device, self._gpu_memory_fraction)

        print(f"Loading FunASR model: {model_name} on {device}...")

        try:
            # Load main ASR model
            if "sensevoice" in self.model_type.lower():
                # SenseVoice model configuration
                self._model = AutoModel(
                    model=model_name,
                    trust_remote_code=True,
                    device=device,
                )
            else:
                # Paraformer model configuration
                self._model = AutoModel(
                    model=model_name,
                    device=device,
                )

            # Note: VAD and punctuation models are loaded lazily on first use
            # to reduce initial memory usage
            self._is_loaded = True
            print(f"FunASR model loaded successfully on {device}")

        except RuntimeError as e:
            if "out of memory" in str(e).lower() or "CUDA" in str(e):
                print(f"GPU memory error, falling back to CPU...")
                _clear_memory()
                self._device = "cpu"

                if "sensevoice" in self.model_type.lower():
                    self._model = AutoModel(
                        model=model_name,
                        trust_remote_code=True,
                        device="cpu",
                    )
                else:
                    self._model = AutoModel(
                        model=model_name,
                        device="cpu",
                    )
                self._is_loaded = True
                print("FunASR model loaded on CPU (fallback)")
            else:
                raise

    def _load_vad_model(self):
        """Lazy load VAD model when needed."""
        if self._vad_loaded or self._vad_model is not None:
            return

        if not self.config.vad_filter:
            return

        try:
            from funasr import AutoModel
            print("Loading VAD model...")
            self._vad_model = AutoModel(model="fsmn-vad", device=self._device)
            self._vad_loaded = True
        except Exception as e:
            print(f"Warning: Could not load VAD model: {e}")
            self._vad_model = None

    def _load_punc_model(self):
        """Lazy load punctuation model when needed."""
        if self._punc_loaded or self._punc_model is not None:
            return

        try:
            from funasr import AutoModel
            print("Loading punctuation model...")
            self._punc_model = AutoModel(model="ct-punc", device=self._device)
            self._punc_loaded = True
        except Exception as e:
            print(f"Warning: Could not load punctuation model: {e}")
            self._punc_model = None

    def unload_model(self) -> None:
        """Unload model from memory."""
        print("Unloading FunASR models...")

        try:
            if self._model is not None:
                del self._model
                self._model = None
        except Exception as e:
            print(f"Warning: Error deleting main model: {e}")
            self._model = None

        try:
            if self._vad_model is not None:
                del self._vad_model
                self._vad_model = None
        except Exception as e:
            print(f"Warning: Error deleting VAD model: {e}")
            self._vad_model = None

        try:
            if self._punc_model is not None:
                del self._punc_model
                self._punc_model = None
        except Exception as e:
            print(f"Warning: Error deleting punctuation model: {e}")
            self._punc_model = None

        self._is_loaded = False
        self._vad_loaded = False
        self._punc_loaded = False

        # Clear GPU cache safely
        try:
            _clear_memory()
        except Exception as e:
            print(f"Warning: Error clearing memory: {e}")

        # Additional cleanup
        try:
            from src.utils.device import clear_gpu_cache
            clear_gpu_cache()
        except Exception as e:
            print(f"Warning: Error clearing GPU cache: {e}")

        print("FunASR models unloaded")

    def transcribe(self,
                   audio_path: str,
                   language: Optional[str] = None,
                   **kwargs) -> TranscriptionResult:
        """
        Transcribe audio using FunASR.

        Args:
            audio_path: Path to audio file.
            language: Language code ('zh', 'en', etc.).
            **kwargs: Additional options.

        Returns:
            TranscriptionResult with segments.
        """
        if not self._is_loaded:
            self.load_model()

        if "sensevoice" in self.model_type.lower():
            return self._transcribe_sensevoice(audio_path, language)
        else:
            return self._transcribe_paraformer(audio_path, language)

    def _transcribe_sensevoice(self,
                                audio_path: str,
                                language: Optional[str]) -> TranscriptionResult:
        """Transcribe using SenseVoice model."""
        # SenseVoice supports auto language detection
        result = self._model.generate(
            input=audio_path,
            cache={},
            language=language or "auto",
            use_itn=True,  # Inverse text normalization
        )

        return self._convert_sensevoice_result(result, language)

    def _transcribe_paraformer(self,
                                audio_path: str,
                                language: Optional[str]) -> TranscriptionResult:
        """Transcribe using Paraformer model."""
        # Lazy load VAD if enabled
        if self.config.vad_filter and not self._vad_loaded:
            self._load_vad_model()

        # Run VAD first if enabled and available
        if self._vad_model and self.config.vad_filter:
            vad_result = self._vad_model.generate(input=audio_path)
            # Use VAD segments for transcription
            result = self._model.generate(
                input=audio_path,
                vad_result=vad_result,
            )
        else:
            result = self._model.generate(input=audio_path)

        # Lazy load punctuation model and add punctuation
        if not self._punc_loaded:
            self._load_punc_model()
        if self._punc_model:
            result = self._add_punctuation(result)

        return self._convert_paraformer_result(result, language)

    def _add_punctuation(self, result: List[Dict]) -> List[Dict]:
        """Add punctuation to transcription result."""
        try:
            for item in result:
                if "text" in item:
                    # Add try-catch to handle tensor type errors
                    try:
                        punc_result = self._punc_model.generate(input=item["text"])
                        if punc_result and len(punc_result) > 0:
                            item["text"] = punc_result[0].get("text", item["text"])
                    except RuntimeError as e:
                        if "Expected tensor" in str(e) or "DoubleTensor" in str(e):
                            # Skip punctuation for this item due to tensor type error
                            print(f"Warning: Skipping punctuation due to tensor type error: {e}")
                            continue
                        else:
                            raise
        except Exception as e:
            print(f"Warning: Punctuation failed, continuing without punctuation: {e}")
        return result

    def _convert_sensevoice_result(self,
                                    result: List[Dict],
                                    language: Optional[str]) -> TranscriptionResult:
        """Convert SenseVoice result to TranscriptionResult."""
        segments = []
        full_text_parts = []

        for item in result:
            text = item.get("text", "")

            # SenseVoice may include emotion/event tags like <|HAPPY|>
            # Clean them or keep them based on preference
            clean_text = self._clean_sensevoice_text(text)

            segment = TranscriptionSegment(
                text=clean_text,
                start=item.get("start", 0) / 1000 if "start" in item else 0,  # ms to sec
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

    def _clean_sensevoice_text(self, text: str) -> str:
        """Remove or process SenseVoice special tags."""
        import re
        # Remove emotion/event tags like <|HAPPY|>, <|BGM|>, etc.
        # Keep them if you want emotion recognition
        clean = re.sub(r'<\|[^|]+\|>', '', text)
        return clean.strip()

    def _convert_paraformer_result(self,
                                    result: List[Dict],
                                    language: Optional[str]) -> TranscriptionResult:
        """Convert Paraformer result to TranscriptionResult."""
        segments = []
        full_text_parts = []

        for item in result:
            text = item.get("text", "")

            # Extract word-level timestamps if available
            words = []
            if "timestamp" in item:
                timestamps = item["timestamp"]
                text_chars = list(text.replace(" ", ""))
                for i, (start_ms, end_ms) in enumerate(timestamps):
                    if i < len(text_chars):
                        words.append(TranscriptionWord(
                            text=text_chars[i],
                            start=start_ms / 1000,
                            end=end_ms / 1000
                        ))

            segment = TranscriptionSegment(
                text=text,
                start=item.get("start", 0) / 1000 if "start" in item else 0,
                end=item.get("end", 0) / 1000 if "end" in item else 0,
                language=language,
                words=words
            )
            segments.append(segment)
            full_text_parts.append(text)

        return TranscriptionResult(
            segments=segments,
            text="".join(full_text_parts),
            language=language,
            duration=segments[-1].end if segments else 0
        )

    def transcribe_with_diarization(self,
                                    audio_path: str,
                                    num_speakers: Optional[int] = None,
                                    diarization_backend: str = "auto",
                                    **kwargs) -> TranscriptionResult:
        """
        Transcribe with speaker diarization.

        Args:
            audio_path: Path to audio file.
            num_speakers: Expected number of speakers.
            diarization_backend: Which backend to use (auto, speechbrain, resemblyzer, pyannote, simple).
            **kwargs: Additional options.

        Returns:
            TranscriptionResult with speaker labels.
        """
        if not self._is_loaded:
            self.load_model()

        # Use external diarization backends instead of FunASR's built-in
        # (FunASR's diarization model is often not available)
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

    def _merge_diarization(self,
                           trans_result: TranscriptionResult,
                           diar_result: List) -> TranscriptionResult:
        """Merge speaker diarization with transcription."""
        # Parse diarization result
        speaker_segments = []
        if diar_result and len(diar_result) > 0:
            for item in diar_result:
                if "segments" in item:
                    speaker_segments = item["segments"]
                    break

        # Assign speakers to transcription segments
        for seg in trans_result.segments:
            seg_mid = (seg.start + seg.end) / 2
            for spk_seg in speaker_segments:
                spk_start = spk_seg.get("start", 0) / 1000
                spk_end = spk_seg.get("end", 0) / 1000
                if spk_start <= seg_mid <= spk_end:
                    seg.speaker = f"Speaker_{spk_seg.get('speaker', 0)}"
                    break

        return trans_result

    def get_supported_languages(self) -> List[str]:
        """Return supported language codes."""
        if "sensevoice" in self.model_type.lower():
            # SenseVoice supports more languages
            return ["zh", "en", "ja", "ko", "yue"]
        else:
            # Paraformer models are language-specific
            if "en" in self.model_type:
                return ["en"]
            return ["zh"]

