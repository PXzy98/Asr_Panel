"""
Speaker Diarization Module
Multiple open-source speaker diarization backends.

Supported backends:
1. SpeechBrain - Fully open source, no API key needed
2. Resemblyzer + Spectral Clustering - Simple and effective
3. Pyannote - Open source but requires HuggingFace token
4. Simple Energy-based VAD + Clustering - Lightweight fallback
5. Transformers ECAPA-TDNN - HuggingFace Transformers, PyTorch 2.9+ compatible
"""
from typing import List, Optional, Dict, Tuple, Union
from dataclasses import dataclass
from enum import Enum
from abc import ABC, abstractmethod
import numpy as np
import warnings

# Suppress known non-critical warnings
warnings.filterwarnings('ignore', message='.*pkg_resources is deprecated.*')
warnings.filterwarnings('ignore', message='.*Triton kernels.*')


def _normalize_cuda_device(device: str) -> Tuple[str, int]:
    """Normalize device string for libraries that expect plain 'cuda' plus index."""
    if not device or not device.startswith("cuda"):
        return device, 0
    if ":" not in device:
        return "cuda", 0
    try:
        return "cuda", int(device.split(":", 1)[1])
    except Exception:
        return "cuda", 0


def _get_hf_token() -> Optional[str]:
    """Get HuggingFace token from config file."""
    try:
        from src.utils.config import get_config
        return get_config().api_keys.huggingface_token or None
    except Exception:
        return None


class DiarizationBackend(Enum):
    """Available diarization backends."""
    SPEECHBRAIN = "speechbrain"
    RESEMBLYZER = "resemblyzer"
    PYANNOTE = "pyannote"
    SIMPLE = "simple"  # Energy-based VAD + clustering
    TRANSFORMERS_ECAPA = "transformers_ecapa"  # HuggingFace Transformers ECAPA-TDNN
    AUTO = "auto"  # Auto-select best available


@dataclass
class SpeakerSegment:
    """A segment of audio with speaker identification."""
    speaker: str
    start: float  # seconds
    end: float    # seconds
    confidence: float = 1.0

    @property
    def duration(self) -> float:
        return self.end - self.start


class BaseDiarizer(ABC):
    """Abstract base class for diarization backends."""

    @abstractmethod
    def diarize(self, audio_path: str, num_speakers: Optional[int] = None) -> List[SpeakerSegment]:
        """Perform speaker diarization."""
        pass

    @abstractmethod
    def is_available(self) -> bool:
        """Check if this backend is available."""
        pass


class SpeechBrainDiarizer(BaseDiarizer):
    """
    SpeechBrain-based speaker diarization.
    Fully open source, no API key required.
    Uses ECAPA-TDNN for speaker embeddings.
    """

    def __init__(self, device: str = "cuda"):
        self.device = device
        self._embedding_model = None
        self._vad_model = None
        self._is_loaded = False

    def is_available(self) -> bool:
        try:
            # Try to import and check for compatibility issues
            import speechbrain
            import torchaudio

            # Try importing the main module that causes the error
            try:
                from speechbrain.inference.speaker import EncoderClassifier
                return True
            except AttributeError as e:
                # Catch the specific torchaudio compatibility error
                if "list_audio_backends" in str(e):
                    return False
                raise
        except (ImportError, AttributeError) as e:
            return False

    def load(self):
        """Load SpeechBrain models."""
        if self._is_loaded:
            return

        try:
            from speechbrain.inference.speaker import EncoderClassifier
            from speechbrain.inference.VAD import VAD
            runtime_device = self.device
            if runtime_device.startswith("cuda"):
                runtime_device, runtime_idx = _normalize_cuda_device(runtime_device)
                try:
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.set_device(runtime_idx)
                except Exception:
                    pass

            # Load speaker embedding model (ECAPA-TDNN)
            self._embedding_model = EncoderClassifier.from_hparams(
                source="speechbrain/spkrec-ecapa-voxceleb",
                savedir="pretrained_models/spkrec-ecapa-voxceleb",
                run_opts={"device": runtime_device}
            )

            # Load VAD model
            try:
                self._vad_model = VAD.from_hparams(
                    source="speechbrain/vad-crdnn-libriparty",
                    savedir="pretrained_models/vad-crdnn-libriparty",
                    run_opts={"device": runtime_device}
                )
            except Exception:
                self._vad_model = None

            self._is_loaded = True

        except AttributeError as e:
            if "list_audio_backends" in str(e):
                raise RuntimeError(
                    "SpeechBrain is incompatible with your torchaudio version. "
                    "Please try another diarization backend (Resemblyzer or Pyannote). "
                    "Or downgrade torchaudio: pip install torchaudio==2.0.2"
                ) from e
            raise

    def diarize(self, audio_path: str, num_speakers: Optional[int] = None) -> List[SpeakerSegment]:
        """Perform diarization using SpeechBrain."""
        if not self._is_loaded:
            self.load()

        import torchaudio
        from sklearn.cluster import AgglomerativeClustering

        # Load audio
        waveform, sample_rate = torchaudio.load(audio_path)
        if sample_rate != 16000:
            waveform = torchaudio.functional.resample(waveform, sample_rate, 16000)
            sample_rate = 16000

        # Convert to mono if needed
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        # Segment audio using VAD or fixed windows
        segments = self._get_speech_segments(waveform, sample_rate)

        if not segments:
            return []

        # Extract embeddings for each segment
        embeddings = []
        for start_sample, end_sample in segments:
            segment_audio = waveform[:, start_sample:end_sample]
            if segment_audio.shape[1] < 1600:  # Too short
                continue
            embedding = self._embedding_model.encode_batch(segment_audio)
            embeddings.append(embedding.squeeze().cpu().numpy())

        if len(embeddings) < 2:
            return [SpeakerSegment(
                speaker="SPEAKER_00",
                start=0,
                end=waveform.shape[1] / sample_rate
            )]

        embeddings = np.array(embeddings)

        # Cluster embeddings
        if num_speakers:
            # Use AgglomerativeClustering when num_speakers is specified
            clustering = AgglomerativeClustering(
                n_clusters=num_speakers,
                metric='cosine',
                linkage='average'
            )
            labels = clustering.fit_predict(embeddings)
        else:
            # Use HDBSCAN for automatic speaker detection (sklearn >= 1.3.0)
            labels = self._cluster_with_hdbscan(embeddings)

        # Create speaker segments
        speaker_segments = []
        valid_segment_idx = 0
        for i, (start_sample, end_sample) in enumerate(segments):
            segment_audio = waveform[:, start_sample:end_sample]
            if segment_audio.shape[1] < 1600:
                continue

            speaker_segments.append(SpeakerSegment(
                speaker=f"SPEAKER_{labels[valid_segment_idx]:02d}",
                start=start_sample / sample_rate,
                end=end_sample / sample_rate
            ))
            valid_segment_idx += 1

        return merge_adjacent_speaker_segments(speaker_segments)

    def _get_speech_segments(self, waveform, sample_rate: int,
                              window_sec: float = 1.5,
                              hop_sec: float = 0.75) -> List[Tuple[int, int]]:
        """Get speech segments using VAD or sliding window."""
        segments = []
        window_samples = int(window_sec * sample_rate)
        hop_samples = int(hop_sec * sample_rate)

        total_samples = waveform.shape[1]

        start = 0
        while start < total_samples:
            end = min(start + window_samples, total_samples)
            if end - start >= int(0.5 * sample_rate):  # Min 0.5 sec
                segments.append((start, end))
            start += hop_samples

        return segments

    def _cluster_with_hdbscan(self, embeddings: np.ndarray) -> np.ndarray:
        """
        Cluster embeddings using HDBSCAN (sklearn >= 1.3.0).
        Falls back to AgglomerativeClustering if HDBSCAN fails.

        Args:
            embeddings: Speaker embeddings array.

        Returns:
            Cluster labels array.
        """
        try:
            # Use sklearn's built-in HDBSCAN (available since sklearn 1.3.0)
            from sklearn.cluster import HDBSCAN

            clusterer = HDBSCAN(
                min_cluster_size=2,
                min_samples=1,
                metric='euclidean',  # HDBSCAN works better with euclidean on normalized embeddings
                cluster_selection_method='eom'
            )

            # Normalize embeddings for better clustering
            from sklearn.preprocessing import normalize
            normalized_embeddings = normalize(embeddings)

            labels = clusterer.fit_predict(normalized_embeddings)

            # Handle noise points (labeled as -1)
            # Assign them to nearest cluster
            if -1 in labels:
                labels = self._assign_noise_points(normalized_embeddings, labels)

            return labels

        except ImportError:
            # Fallback if HDBSCAN not available (sklearn < 1.3.0)
            print("Warning: HDBSCAN not available, using silhouette-based estimation")
            n_clusters = self._estimate_num_speakers(embeddings, max_speakers=10)
            from sklearn.cluster import AgglomerativeClustering
            clustering = AgglomerativeClustering(
                n_clusters=n_clusters,
                metric='cosine',
                linkage='average'
            )
            return clustering.fit_predict(embeddings)
        except Exception as e:
            # Fallback for any other error
            print(f"Warning: HDBSCAN failed ({e}), using fallback")
            n_clusters = self._estimate_num_speakers(embeddings, max_speakers=10)
            from sklearn.cluster import AgglomerativeClustering
            clustering = AgglomerativeClustering(
                n_clusters=n_clusters,
                metric='cosine',
                linkage='average'
            )
            return clustering.fit_predict(embeddings)

    def _assign_noise_points(self, embeddings: np.ndarray, labels: np.ndarray) -> np.ndarray:
        """Assign noise points (label=-1) to nearest cluster."""
        from sklearn.metrics.pairwise import cosine_distances

        labels = labels.copy()
        noise_mask = labels == -1

        if not noise_mask.any() or noise_mask.all():
            # No noise or all noise - assign all to cluster 0
            labels[noise_mask] = 0
            return labels

        # Get cluster centers
        unique_labels = set(labels) - {-1}
        centers = {}
        for label in unique_labels:
            mask = labels == label
            centers[label] = embeddings[mask].mean(axis=0)

        # Assign noise points to nearest center
        for i in np.where(noise_mask)[0]:
            min_dist = float('inf')
            best_label = 0
            for label, center in centers.items():
                dist = cosine_distances([embeddings[i]], [center])[0, 0]
                if dist < min_dist:
                    min_dist = dist
                    best_label = label
            labels[i] = best_label

        return labels

    def _estimate_num_speakers(self, embeddings: np.ndarray, max_speakers: int = 10) -> int:
        """Estimate optimal number of speakers using silhouette score."""
        from sklearn.metrics import silhouette_score
        from sklearn.cluster import AgglomerativeClustering

        best_score = -1
        best_k = 2

        for k in range(2, min(max_speakers + 1, len(embeddings))):
            clustering = AgglomerativeClustering(
                n_clusters=k,
                metric='cosine',
                linkage='average'
            )
            labels = clustering.fit_predict(embeddings)

            if len(set(labels)) < 2:
                continue

            score = silhouette_score(embeddings, labels, metric='cosine')
            if score > best_score:
                best_score = score
                best_k = k

        return best_k


class ResemblyzerDiarizer(BaseDiarizer):
    """
    Resemblyzer-based speaker diarization.
    Uses d-vector embeddings with spectral clustering.
    Lightweight and easy to use.
    """

    def __init__(self, device: str = "cuda"):
        self.device = device
        self._encoder = None
        self._is_loaded = False

    def is_available(self) -> bool:
        try:
            from resemblyzer import VoiceEncoder
            return True
        except ImportError:
            return False

    def load(self):
        """Load Resemblyzer encoder."""
        if self._is_loaded:
            return

        from resemblyzer import VoiceEncoder
        runtime_device = self.device
        if runtime_device.startswith("cuda"):
            runtime_device, runtime_idx = _normalize_cuda_device(runtime_device)
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.set_device(runtime_idx)
            except Exception:
                pass
        self._encoder = VoiceEncoder(device=runtime_device)
        self._is_loaded = True

    def diarize(self, audio_path: str, num_speakers: Optional[int] = None) -> List[SpeakerSegment]:
        """Perform diarization using Resemblyzer."""
        if not self._is_loaded:
            self.load()

        from resemblyzer import preprocess_wav
        from spectralcluster import SpectralClusterer
        import librosa

        # Load and preprocess audio
        wav, sr = librosa.load(audio_path, sr=16000, mono=True)
        wav = preprocess_wav(wav)

        # Segment audio
        segment_duration = 1.5  # seconds
        hop_duration = 0.75

        segment_samples = int(segment_duration * 16000)
        hop_samples = int(hop_duration * 16000)

        segments = []
        embeddings = []

        start = 0
        while start < len(wav):
            end = min(start + segment_samples, len(wav))
            if end - start < int(0.5 * 16000):  # Min 0.5 sec
                break

            segment_wav = wav[start:end]
            embedding = self._encoder.embed_utterance(segment_wav)

            segments.append((start / 16000, end / 16000))
            embeddings.append(embedding)

            start += hop_samples

        if len(embeddings) < 2:
            return [SpeakerSegment(
                speaker="SPEAKER_00",
                start=0,
                end=len(wav) / 16000
            )]

        embeddings = np.array(embeddings)

        # Cluster using spectral clustering
        clusterer = SpectralClusterer(
            min_clusters=2 if num_speakers is None else num_speakers,
            max_clusters=10 if num_speakers is None else num_speakers,
        )
        labels = clusterer.predict(embeddings)

        # Create speaker segments
        speaker_segments = []
        for i, (start_time, end_time) in enumerate(segments):
            speaker_segments.append(SpeakerSegment(
                speaker=f"SPEAKER_{labels[i]:02d}",
                start=start_time,
                end=end_time
            ))

        return merge_adjacent_speaker_segments(speaker_segments)


class PyAnnoteDiarizer(BaseDiarizer):
    """
    Pyannote-based speaker diarization.
    Open source but requires HuggingFace token for model access.
    State-of-the-art performance.
    """

    def __init__(self, device: str = "cuda", hf_token: Optional[str] = None):
        self.device = device
        self.hf_token = hf_token or _get_hf_token()
        self._pipeline = None
        self._is_loaded = False

    def is_available(self) -> bool:
        try:
            from pyannote.audio import Pipeline
            return self.hf_token is not None and self.hf_token != ""
        except ImportError:
            return False

    def load(self):
        """Load pyannote pipeline."""
        if self._is_loaded:
            return

        from pyannote.audio import Pipeline
        import torch

        from src.utils.device import get_torch_device

        self._pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1",
            use_auth_token=self.hf_token
        )

        # Use GPU if available (CUDA or ROCm)
        # Pyannote only supports CUDA, not XPU or DirectML
        actual_device = get_torch_device(self.device)
        if actual_device.startswith("cuda"):
            self._pipeline.to(torch.device(actual_device))
        elif self.device.startswith("xpu") or self.device == "dml":
            # Pyannote doesn't support Intel XPU or DirectML
            # Keep on CPU
            print(f"Note: Pyannote diarization doesn't support {self.device}, using CPU")

        self._is_loaded = True

    def diarize(self, audio_path: str, num_speakers: Optional[int] = None) -> List[SpeakerSegment]:
        """Perform diarization using pyannote."""
        if not self._is_loaded:
            self.load()

        params = {}
        if num_speakers:
            params["num_speakers"] = num_speakers

        diarization = self._pipeline(audio_path, **params)

        segments = []
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            segments.append(SpeakerSegment(
                speaker=speaker,
                start=turn.start,
                end=turn.end
            ))

        return segments


class SimpleDiarizer(BaseDiarizer):
    """
    Simple energy-based VAD + clustering diarization.
    Lightweight fallback when no ML models available.
    Uses MFCC features for speaker clustering.
    """

    def __init__(self):
        pass

    def is_available(self) -> bool:
        try:
            import librosa
            from sklearn.cluster import KMeans
            return True
        except ImportError:
            return False

    def diarize(self, audio_path: str, num_speakers: Optional[int] = None) -> List[SpeakerSegment]:
        """Perform simple diarization using MFCC + clustering."""
        import librosa
        from sklearn.cluster import KMeans, AgglomerativeClustering

        # Load audio
        y, sr = librosa.load(audio_path, sr=16000, mono=True)

        # Extract MFCC features for segments
        segment_duration = 2.0  # seconds
        hop_duration = 1.0

        segment_samples = int(segment_duration * sr)
        hop_samples = int(hop_duration * sr)

        segments = []
        features = []

        start = 0
        while start < len(y):
            end = min(start + segment_samples, len(y))
            if end - start < sr:  # Min 1 sec
                break

            segment = y[start:end]

            # Check if segment has speech (energy-based)
            energy = np.mean(segment ** 2)
            if energy < 1e-6:  # Skip silence
                start += hop_samples
                continue

            # Extract MFCC features
            mfcc = librosa.feature.mfcc(y=segment, sr=sr, n_mfcc=20)
            mfcc_mean = np.mean(mfcc, axis=1)
            mfcc_std = np.std(mfcc, axis=1)
            feature = np.concatenate([mfcc_mean, mfcc_std])

            segments.append((start / sr, end / sr))
            features.append(feature)

            start += hop_samples

        if len(features) < 2:
            return [SpeakerSegment(
                speaker="SPEAKER_00",
                start=0,
                end=len(y) / sr
            )]

        features = np.array(features)

        # Cluster
        n_clusters = num_speakers if num_speakers else min(3, len(features))

        clustering = AgglomerativeClustering(n_clusters=n_clusters)
        labels = clustering.fit_predict(features)

        # Create speaker segments
        speaker_segments = []
        for i, (start_time, end_time) in enumerate(segments):
            speaker_segments.append(SpeakerSegment(
                speaker=f"SPEAKER_{labels[i]:02d}",
                start=start_time,
                end=end_time
            ))

        return merge_adjacent_speaker_segments(speaker_segments)


class TransformersEcapaDiarizer(BaseDiarizer):
    """
    Transformers-based ECAPA-TDNN speaker diarization.
    Uses HuggingFace Transformers library directly, compatible with PyTorch 2.9+.
    Does not depend on torchaudio's deprecated APIs.

    Models supported:
    - microsoft/wavlm-base-plus-sv (default, good balance)
    - nvidia/speakerverification_en_titanet_large (high accuracy)
    - Wespeaker/wespeaker-voxceleb-resnet34 (lightweight)
    """

    # Available models with their embedding dimensions
    SUPPORTED_MODELS = {
        "microsoft/wavlm-base-plus-sv": 512,
        "nvidia/speakerverification_en_titanet_large": 192,
        "Wespeaker/wespeaker-voxceleb-resnet34": 256,
        "speechbrain/spkrec-ecapa-voxceleb": 192,  # Via transformers if available
    }

    DEFAULT_MODEL = "microsoft/wavlm-base-plus-sv"

    def __init__(self, device: str = "cuda", model_name: Optional[str] = None):
        """
        Initialize Transformers ECAPA diarizer.

        Args:
            device: Device for inference ('cuda', 'cpu', 'rocm').
            model_name: HuggingFace model name. Defaults to wavlm-base-plus-sv.
        """
        self.device = device
        self.model_name = model_name or self.DEFAULT_MODEL
        self._model = None
        self._processor = None
        self._is_loaded = False
        self._runtime_device = device
        self._runtime_device_index = 0

    def is_available(self) -> bool:
        """Check if transformers with audio support is available."""
        try:
            import transformers
            import torch
            import librosa
            from sklearn.cluster import AgglomerativeClustering
            # Check transformers version supports audio models
            version = transformers.__version__
            major, minor = map(int, version.split('.')[:2])
            return major >= 4 and minor >= 35
        except ImportError:
            return False

    def load(self):
        """Load the speaker embedding model."""
        if self._is_loaded:
            return

        import torch
        from transformers import AutoFeatureExtractor, AutoModel

        print(f"Loading speaker embedding model: {self.model_name}")
        runtime_device = self.device
        if runtime_device.startswith("cuda"):
            runtime_device, runtime_idx = _normalize_cuda_device(runtime_device)
            self._runtime_device = runtime_device
            self._runtime_device_index = runtime_idx
            try:
                if torch.cuda.is_available():
                    torch.cuda.set_device(runtime_idx)
            except Exception:
                pass
        else:
            self._runtime_device = runtime_device
            self._runtime_device_index = 0

        try:
            # Try loading as a standard transformers model
            self._processor = AutoFeatureExtractor.from_pretrained(
                self.model_name,
                trust_remote_code=True
            )
            self._model = AutoModel.from_pretrained(
                self.model_name,
                trust_remote_code=True
            )

            # Move to device
            if self._runtime_device == "cuda" and torch.cuda.is_available():
                self._model = self._model.cuda()
            elif self._runtime_device == "rocm" and torch.cuda.is_available():
                # ROCm uses cuda API
                self._model = self._model.cuda()

            self._model.eval()
            self._is_loaded = True
            print(f"✓ Loaded {self.model_name} on {self.device}")

        except Exception as e:
            print(f"Failed to load {self.model_name}: {e}")
            # Fallback to a simpler approach using wav2vec2
            self._load_fallback_model()

    def _load_fallback_model(self):
        """Load a fallback model if primary model fails."""
        import torch
        from transformers import Wav2Vec2Model, Wav2Vec2FeatureExtractor

        print("Loading fallback model: facebook/wav2vec2-base")

        self._processor = Wav2Vec2FeatureExtractor.from_pretrained(
            "facebook/wav2vec2-base"
        )
        self._model = Wav2Vec2Model.from_pretrained(
            "facebook/wav2vec2-base"
        )

        if self._runtime_device in ("cuda", "rocm") and torch.cuda.is_available():
            self._model = self._model.cuda()

        self._model.eval()
        self._is_loaded = True
        self.model_name = "facebook/wav2vec2-base"
        print(f"✓ Loaded fallback model on {self.device}")

    def _extract_embedding(self, audio_segment: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
        """Extract speaker embedding from audio segment."""
        import torch

        # Preprocess audio
        inputs = self._processor(
            audio_segment,
            sampling_rate=sample_rate,
            return_tensors="pt",
            padding=True
        )

        # Move to device
        if self._runtime_device in ("cuda", "rocm") and torch.cuda.is_available():
            if self._runtime_device == "cuda":
                try:
                    torch.cuda.set_device(self._runtime_device_index)
                except Exception:
                    pass
            inputs = {k: v.cuda() for k, v in inputs.items()}

        # Extract features
        with torch.no_grad():
            outputs = self._model(**inputs)

            # Get embeddings - different models have different output formats
            if hasattr(outputs, 'embeddings'):
                # Models like titanet have direct embeddings
                embedding = outputs.embeddings
            elif hasattr(outputs, 'last_hidden_state'):
                # Models like wav2vec2/wavlm - use mean pooling
                hidden_states = outputs.last_hidden_state
                embedding = hidden_states.mean(dim=1)
            else:
                # Fallback - try to get any tensor output
                embedding = outputs[0].mean(dim=1)

        return embedding.cpu().numpy().flatten()

    def diarize(self, audio_path: str, num_speakers: Optional[int] = None) -> List[SpeakerSegment]:
        """Perform diarization using Transformers ECAPA-TDNN."""
        if not self._is_loaded:
            self.load()

        import librosa
        from sklearn.cluster import AgglomerativeClustering

        # Load audio
        y, sr = librosa.load(audio_path, sr=16000, mono=True)

        # Segment audio using sliding window
        segment_duration = 1.5  # seconds
        hop_duration = 0.75

        segment_samples = int(segment_duration * 16000)
        hop_samples = int(hop_duration * 16000)

        segments = []
        embeddings = []

        start = 0
        while start < len(y):
            end = min(start + segment_samples, len(y))
            if end - start < int(0.5 * 16000):  # Min 0.5 sec
                break

            segment_audio = y[start:end]

            # Skip silent segments
            energy = np.mean(segment_audio ** 2)
            if energy < 1e-6:
                start += hop_samples
                continue

            # Extract embedding
            try:
                embedding = self._extract_embedding(segment_audio)
                segments.append((start / 16000, end / 16000))
                embeddings.append(embedding)
            except Exception as e:
                print(f"Warning: Failed to extract embedding for segment: {e}")

            start += hop_samples

        if len(embeddings) < 2:
            return [SpeakerSegment(
                speaker="SPEAKER_00",
                start=0,
                end=len(y) / 16000
            )]

        embeddings = np.array(embeddings)

        # Normalize embeddings for better clustering
        from sklearn.preprocessing import normalize
        embeddings = normalize(embeddings)

        # Cluster embeddings
        if num_speakers:
            n_clusters = num_speakers
        else:
            # Estimate number of speakers using silhouette score
            n_clusters = self._estimate_num_speakers(embeddings)

        clustering = AgglomerativeClustering(
            n_clusters=n_clusters,
            metric='cosine',
            linkage='average'
        )
        labels = clustering.fit_predict(embeddings)

        # Create speaker segments
        speaker_segments = []
        for i, (start_time, end_time) in enumerate(segments):
            speaker_segments.append(SpeakerSegment(
                speaker=f"SPEAKER_{labels[i]:02d}",
                start=start_time,
                end=end_time
            ))

        return merge_adjacent_speaker_segments(speaker_segments)

    def _estimate_num_speakers(self, embeddings: np.ndarray, max_speakers: int = 10) -> int:
        """Estimate optimal number of speakers using silhouette score."""
        from sklearn.metrics import silhouette_score
        from sklearn.cluster import AgglomerativeClustering

        if len(embeddings) < 3:
            return 2

        best_score = -1
        best_k = 2

        for k in range(2, min(max_speakers + 1, len(embeddings))):
            try:
                clustering = AgglomerativeClustering(
                    n_clusters=k,
                    metric='cosine',
                    linkage='average'
                )
                labels = clustering.fit_predict(embeddings)

                if len(set(labels)) < 2:
                    continue

                score = silhouette_score(embeddings, labels, metric='cosine')
                if score > best_score:
                    best_score = score
                    best_k = k
            except Exception:
                continue

        return best_k


class SpeakerDiarizer:
    """
    Unified speaker diarization interface.
    Automatically selects the best available backend.
    """

    def __init__(self,
                 backend: DiarizationBackend = DiarizationBackend.AUTO,
                 device: str = "cuda",
                 hf_token: Optional[str] = None):
        """
        Initialize diarizer.

        Args:
            backend: Which backend to use.
            device: Device for inference ('cuda' or 'cpu').
            hf_token: HuggingFace token (only for pyannote).
        """
        self.device = device
        self.hf_token = hf_token or _get_hf_token()
        self.backend = backend
        self._diarizer: Optional[BaseDiarizer] = None

        self._init_backend()

    def _init_backend(self):
        """Initialize the selected or best available backend."""
        if self.backend == DiarizationBackend.AUTO:
            # Try backends in order of preference
            # TransformersEcapa is preferred for PyTorch 2.9+ compatibility
            backends_to_try = [
                (DiarizationBackend.TRANSFORMERS_ECAPA, TransformersEcapaDiarizer(self.device), "Transformers ECAPA"),
                (DiarizationBackend.SPEECHBRAIN, SpeechBrainDiarizer(self.device), "SpeechBrain"),
                (DiarizationBackend.RESEMBLYZER, ResemblyzerDiarizer(self.device), "Resemblyzer"),
                (DiarizationBackend.PYANNOTE, PyAnnoteDiarizer(self.device, self.hf_token), "Pyannote"),
                (DiarizationBackend.SIMPLE, SimpleDiarizer(), "Simple"),
            ]

            for backend_type, diarizer, name in backends_to_try:
                try:
                    if diarizer.is_available():
                        self._diarizer = diarizer
                        self.backend = backend_type
                        print(f"✓ Selected diarization backend: {name}")
                        break
                    else:
                        print(f"✗ {name} backend not available")
                except Exception as e:
                    print(f"✗ {name} backend failed availability check: {e}")
                    continue
        else:
            backend_map = {
                DiarizationBackend.TRANSFORMERS_ECAPA: TransformersEcapaDiarizer(self.device),
                DiarizationBackend.SPEECHBRAIN: SpeechBrainDiarizer(self.device),
                DiarizationBackend.RESEMBLYZER: ResemblyzerDiarizer(self.device),
                DiarizationBackend.PYANNOTE: PyAnnoteDiarizer(self.device, self.hf_token),
                DiarizationBackend.SIMPLE: SimpleDiarizer(),
            }
            self._diarizer = backend_map.get(self.backend)

        if self._diarizer is None:
            raise RuntimeError("No diarization backend available. Install transformers or resemblyzer.")

    def diarize(self,
                audio_path: str,
                num_speakers: Optional[int] = None,
                min_speakers: Optional[int] = None,
                max_speakers: Optional[int] = None) -> List[SpeakerSegment]:
        """
        Perform speaker diarization.

        Args:
            audio_path: Path to audio file.
            num_speakers: Exact number of speakers (if known).
            min_speakers: Minimum number of speakers.
            max_speakers: Maximum number of speakers.

        Returns:
            List of SpeakerSegment with speaker labels and timing.
        """
        # Use num_speakers if provided, otherwise estimate
        return self._diarizer.diarize(audio_path, num_speakers)

    def get_speaker_timeline(self,
                             segments: List[SpeakerSegment]) -> Dict[str, List[Tuple[float, float]]]:
        """Get timeline of each speaker's segments."""
        timeline = {}
        for seg in segments:
            if seg.speaker not in timeline:
                timeline[seg.speaker] = []
            timeline[seg.speaker].append((seg.start, seg.end))
        return timeline

    def get_speaker_stats(self,
                          segments: List[SpeakerSegment]) -> Dict[str, Dict]:
        """Get statistics for each speaker."""
        stats = {}
        for seg in segments:
            if seg.speaker not in stats:
                stats[seg.speaker] = {
                    "total_time": 0.0,
                    "segment_count": 0,
                }
            stats[seg.speaker]["total_time"] += seg.duration
            stats[seg.speaker]["segment_count"] += 1

        for speaker in stats:
            count = stats[speaker]["segment_count"]
            if count > 0:
                stats[speaker]["avg_segment_duration"] = stats[speaker]["total_time"] / count

        return stats

    def assign_speakers_to_transcription(self,
                                         transcription_segments: List,
                                         diarization_segments: List[SpeakerSegment]) -> List:
        """Assign speaker labels to transcription segments."""
        for trans_seg in transcription_segments:
            best_speaker = None
            best_overlap = 0

            for diar_seg in diarization_segments:
                overlap_start = max(trans_seg.start, diar_seg.start)
                overlap_end = min(trans_seg.end, diar_seg.end)
                overlap = max(0, overlap_end - overlap_start)

                if overlap > best_overlap:
                    best_overlap = overlap
                    best_speaker = diar_seg.speaker

            if best_speaker:
                trans_seg.speaker = best_speaker

        return transcription_segments


def merge_adjacent_speaker_segments(segments: List[SpeakerSegment],
                                     gap_threshold: float = 0.5) -> List[SpeakerSegment]:
    """
    Merge adjacent segments from the same speaker.

    Args:
        segments: List of SpeakerSegment.
        gap_threshold: Maximum gap between segments to merge (seconds).

    Returns:
        Merged list of SpeakerSegment.
    """
    if not segments:
        return []

    sorted_segs = sorted(segments, key=lambda s: s.start)
    merged = [sorted_segs[0]]

    for seg in sorted_segs[1:]:
        last = merged[-1]

        if (seg.speaker == last.speaker and
            seg.start - last.end <= gap_threshold):
            merged[-1] = SpeakerSegment(
                speaker=last.speaker,
                start=last.start,
                end=seg.end
            )
        else:
            merged.append(seg)

    return merged


def get_available_backends() -> List[DiarizationBackend]:
    """Get list of available diarization backends."""
    available = []

    # Check Transformers ECAPA (preferred for PyTorch 2.9+)
    try:
        import transformers
        import librosa
        from sklearn.cluster import AgglomerativeClustering
        version = transformers.__version__
        major, minor = map(int, version.split('.')[:2])
        if major >= 4 and minor >= 35:
            available.append(DiarizationBackend.TRANSFORMERS_ECAPA)
    except (ImportError, ValueError, AttributeError):
        pass

    # Check SpeechBrain (may have torchaudio compatibility issues)
    try:
        import speechbrain
        # Also check if it's actually usable (torchaudio compatibility)
        from speechbrain.inference.speaker import EncoderClassifier
        available.append(DiarizationBackend.SPEECHBRAIN)
    except (ImportError, AttributeError):
        # AttributeError catches torchaudio.list_audio_backends issue
        pass

    try:
        from resemblyzer import VoiceEncoder
        available.append(DiarizationBackend.RESEMBLYZER)
    except ImportError:
        pass

    # Check Pyannote (may have torchaudio compatibility issues)
    try:
        from pyannote.audio import Pipeline
        hf_token = _get_hf_token()
        if hf_token:
            available.append(DiarizationBackend.PYANNOTE)
    except (ImportError, AttributeError):
        # AttributeError catches torchaudio.AudioMetaData issue
        pass

    try:
        import librosa
        from sklearn.cluster import KMeans
        available.append(DiarizationBackend.SIMPLE)
    except ImportError:
        pass

    return available

