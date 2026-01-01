"""
Asteroid Audio Source Separation Model
Separates mixed audio into individual sources (e.g., speech, music, noise).
"""
from typing import List, Optional, Dict
import warnings
import os

warnings.filterwarnings('ignore', message='.*Triton kernels.*')


class AsteroidSeparator:
    """
    Audio source separation using Asteroid models.
    Useful for cleaning noisy audio before ASR.
    """

    AVAILABLE_MODELS = {
        "convtasnet": "JorisCos/ConvTasNet_Libri2Mix_sepclean_16k",
        "dprnn": "JorisCos/DPRNNTasNet_Libri2Mix_sepclean_16k",
        "sudormrf": "JorisCos/SuDORMRF_Libri2Mix_sepnoisy_16k",
    }

    def __init__(self, model_name: str = "convtasnet", device: str = "auto"):
        """
        Initialize Asteroid separator.

        Args:
            model_name: Model type (convtasnet, dprnn, sudormrf).
            device: Device to run on (auto, cuda, cpu).
        """
        self.model_name = model_name
        self.device = device
        self._model = None
        self._is_loaded = False

    def load_model(self) -> None:
        """Load Asteroid model."""
        if self._is_loaded:
            return

        try:
            from asteroid.models import BaseModel
            import torch
        except ImportError:
            raise ImportError(
                "Asteroid not installed. "
                "Install with: pip install asteroid"
            )

        # Get model ID
        model_id = self.AVAILABLE_MODELS.get(
            self.model_name,
            self.AVAILABLE_MODELS["convtasnet"]
        )

        # Determine device
        device = self.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"

        print(f"Loading Asteroid model: {self.model_name}")
        print(f"Device: {device}")

        self._model = BaseModel.from_pretrained(model_id)
        self._model.to(device)
        self._model.eval()

        self._is_loaded = True
        self._device = device
        print("✅ Asteroid model loaded successfully")

    def unload_model(self) -> None:
        """Unload model from memory."""
        if self._model is not None:
            del self._model
            self._model = None

        self._is_loaded = False
        print("Asteroid model unloaded")

    def separate(self, audio_path: str, output_dir: Optional[str] = None) -> Dict[str, str]:
        """
        Separate audio sources.

        Args:
            audio_path: Path to input audio file.
            output_dir: Directory to save separated sources (optional).

        Returns:
            Dict mapping source names to file paths.
        """
        if not self._is_loaded:
            self.load_model()

        import torch
        import torchaudio
        import numpy as np

        print(f"Separating audio: {audio_path}")

        # Load audio
        waveform, sample_rate = torchaudio.load(audio_path)

        # Resample to 16kHz if needed (most Asteroid models expect 16kHz)
        if sample_rate != 16000:
            resampler = torchaudio.transforms.Resample(sample_rate, 16000)
            waveform = resampler(waveform)
            sample_rate = 16000

        # Convert to mono if stereo
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)

        # Move to device
        waveform = waveform.to(self._device)

        # Separate
        with torch.no_grad():
            separated = self._model(waveform.unsqueeze(0))

        # Move back to CPU
        separated = separated.squeeze(0).cpu()

        # Save separated sources
        output_files = {}
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            base_name = os.path.splitext(os.path.basename(audio_path))[0]

            for i in range(separated.shape[0]):
                source_path = os.path.join(
                    output_dir,
                    f"{base_name}_source{i+1}.wav"
                )
                torchaudio.save(
                    source_path,
                    separated[i:i+1],
                    sample_rate
                )
                output_files[f"source_{i+1}"] = source_path

            print(f"Separated {len(output_files)} sources")

        return output_files

    def enhance_speech(self, audio_path: str, output_path: str) -> str:
        """
        Enhance speech by separating and selecting the best source.

        Args:
            audio_path: Path to input audio.
            output_path: Path to save enhanced audio.

        Returns:
            Path to enhanced audio file.
        """
        if not self._is_loaded:
            self.load_model()

        import torch
        import torchaudio

        # Load and preprocess
        waveform, sample_rate = torchaudio.load(audio_path)

        if sample_rate != 16000:
            resampler = torchaudio.transforms.Resample(sample_rate, 16000)
            waveform = resampler(waveform)
            sample_rate = 16000

        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)

        waveform = waveform.to(self._device)

        # Separate
        with torch.no_grad():
            separated = self._model(waveform.unsqueeze(0))

        # Use first source (typically the dominant one)
        enhanced = separated[0, 0:1].cpu()

        # Save
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        torchaudio.save(output_path, enhanced, sample_rate)

        print(f"Enhanced speech saved to: {output_path}")
        return output_path

