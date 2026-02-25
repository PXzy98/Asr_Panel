"""
Audio Processor Module
Handles audio/video file processing, extraction, segmentation, and vocal separation.
"""
import os
import subprocess
import tempfile
from pathlib import Path
from typing import List, Tuple, Optional, Callable
from dataclasses import dataclass
import numpy as np


@dataclass
class AudioSegment:
    """Represents a segment of audio with timing information."""
    start_time: float  # seconds
    end_time: float    # seconds
    audio_path: str    # path to segment file
    duration: float    # duration in seconds

    @property
    def time_range(self) -> Tuple[float, float]:
        return (self.start_time, self.end_time)


class AudioProcessor:
    """
    Core audio processing class.
    Handles extraction, segmentation, and preprocessing of audio from media files.
    """

    SUPPORTED_AUDIO_FORMATS = {'.mp3', '.wav', '.flac', '.m4a', '.aac', '.ogg', '.wma'}
    SUPPORTED_VIDEO_FORMATS = {'.mp4', '.mkv', '.avi', '.mov', '.wmv', '.flv', '.webm'}

    def __init__(self,
                 temp_dir: Optional[str] = None,
                 sample_rate: int = 16000,
                 mono: bool = True):
        """
        Initialize AudioProcessor.

        Args:
            temp_dir: Directory for temporary files. Uses system temp if None.
            sample_rate: Target sample rate for audio processing (default 16kHz for ASR).
            mono: Convert to mono audio if True.
        """
        self.temp_dir = temp_dir or tempfile.mkdtemp(prefix="asr_dashboard_")
        self.sample_rate = sample_rate
        self.mono = mono

        # Ensure temp directory exists
        os.makedirs(self.temp_dir, exist_ok=True)

    def is_video_file(self, file_path: str) -> bool:
        """Check if file is a video format."""
        return Path(file_path).suffix.lower() in self.SUPPORTED_VIDEO_FORMATS

    def is_audio_file(self, file_path: str) -> bool:
        """Check if file is an audio format."""
        return Path(file_path).suffix.lower() in self.SUPPORTED_AUDIO_FORMATS

    def get_media_duration(self, file_path: str) -> float:
        """
        Get duration of media file in seconds using ffprobe.

        Args:
            file_path: Path to media file.

        Returns:
            Duration in seconds.
        """
        cmd = [
            'ffprobe', '-v', 'error',
            '-show_entries', 'format=duration',
            '-of', 'default=noprint_wrappers=1:nokey=1',
            file_path
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        return float(result.stdout.strip())

    def extract_audio(self,
                      input_path: str,
                      output_path: Optional[str] = None,
                      start_time: Optional[float] = None,
                      end_time: Optional[float] = None) -> str:
        """
        Extract audio from video or convert audio to standard format.

        Args:
            input_path: Path to input media file.
            output_path: Path for output audio file. Auto-generated if None.
            start_time: Start time in seconds for extraction.
            end_time: End time in seconds for extraction.

        Returns:
            Path to extracted audio file.
        """
        if output_path is None:
            base_name = Path(input_path).stem
            output_path = os.path.join(self.temp_dir, f"{base_name}_extracted.wav")

        cmd = ['ffmpeg', '-y', '-i', input_path]

        # Add time range if specified
        if start_time is not None:
            cmd.extend(['-ss', str(start_time)])
        if end_time is not None:
            cmd.extend(['-to', str(end_time)])

        # Audio processing options
        cmd.extend([
            '-vn',  # No video
            '-acodec', 'pcm_s16le',  # PCM 16-bit
            '-ar', str(self.sample_rate),  # Sample rate
        ])

        if self.mono:
            cmd.extend(['-ac', '1'])  # Mono

        cmd.append(output_path)

        subprocess.run(cmd, capture_output=True, check=True)
        return output_path

    def segment_by_duration(self,
                            audio_path: str,
                            segment_duration: float = 30.0,
                            overlap: float = 0.5) -> List[AudioSegment]:
        """
        Split audio into fixed-duration segments.

        Args:
            audio_path: Path to audio file.
            segment_duration: Duration of each segment in seconds.
            overlap: Overlap between segments in seconds.

        Returns:
            List of AudioSegment objects.
        """
        if segment_duration <= 0:
            raise ValueError("segment_duration must be > 0")
        if overlap < 0:
            raise ValueError("overlap must be >= 0")
        if overlap >= segment_duration:
            raise ValueError(
                f"overlap ({overlap}) must be smaller than segment_duration ({segment_duration})"
            )

        total_duration = self.get_media_duration(audio_path)
        segments = []

        start = 0.0
        segment_idx = 0

        while start < total_duration:
            end = min(start + segment_duration, total_duration)

            # Extract segment
            segment_path = os.path.join(
                self.temp_dir,
                f"{Path(audio_path).stem}_seg{segment_idx:04d}.wav"
            )
            self.extract_audio(audio_path, segment_path, start, end)

            segment = AudioSegment(
                start_time=start,
                end_time=end,
                audio_path=segment_path,
                duration=end - start
            )
            segments.append(segment)

            start = end - overlap
            if start >= total_duration - 1.0:  # Avoid tiny final segments
                break
            segment_idx += 1

        return segments

    def segment_by_vad(self,
                       audio_path: str,
                       min_segment_length: float = 1.0,
                       max_segment_length: float = 30.0,
                       silence_threshold: float = -40.0,
                       min_silence_duration: float = 0.5) -> List[AudioSegment]:
        """
        Split audio using Voice Activity Detection (silence-based segmentation).

        Args:
            audio_path: Path to audio file.
            min_segment_length: Minimum segment duration in seconds.
            max_segment_length: Maximum segment duration in seconds.
            silence_threshold: Silence threshold in dB.
            min_silence_duration: Minimum silence duration to split on.

        Returns:
            List of AudioSegment objects.
        """
        try:
            from pydub import AudioSegment as PydubSegment
            from pydub.silence import detect_silence
        except ImportError:
            # Fallback to duration-based segmentation
            return self.segment_by_duration(audio_path, max_segment_length)

        audio = PydubSegment.from_file(audio_path)

        # Detect silent regions
        silence_ranges = detect_silence(
            audio,
            min_silence_len=int(min_silence_duration * 1000),
            silence_thresh=silence_threshold
        )

        # Convert to split points (middle of silence regions)
        split_points = [0]
        for start_ms, end_ms in silence_ranges:
            mid_point = (start_ms + end_ms) / 2 / 1000  # Convert to seconds
            split_points.append(mid_point)
        split_points.append(len(audio) / 1000)  # Total duration in seconds

        # Merge segments that are too short, split those too long
        segments = []
        segment_idx = 0
        current_start = 0.0

        for i in range(1, len(split_points)):
            current_end = split_points[i]
            duration = current_end - current_start

            if duration >= min_segment_length:
                # If segment is too long, split it
                if duration > max_segment_length:
                    sub_segments = self._split_long_segment(
                        audio_path, current_start, current_end,
                        max_segment_length, segment_idx
                    )
                    segments.extend(sub_segments)
                    segment_idx += len(sub_segments)
                else:
                    segment_path = os.path.join(
                        self.temp_dir,
                        f"{Path(audio_path).stem}_vad{segment_idx:04d}.wav"
                    )
                    self.extract_audio(audio_path, segment_path, current_start, current_end)

                    segment = AudioSegment(
                        start_time=current_start,
                        end_time=current_end,
                        audio_path=segment_path,
                        duration=duration
                    )
                    segments.append(segment)
                    segment_idx += 1

                current_start = current_end

        return segments

    def segment_hybrid(self,
                       audio_path: str,
                       target_duration: float = 30.0,
                       min_segment_length: float = 5.0,
                       max_segment_length: float = 60.0,
                       silence_threshold: float = -40.0,
                       min_silence_duration: float = 0.3) -> List[AudioSegment]:
        """
        Hybrid segmentation: combines fixed duration with VAD-based boundary detection.

        First divides audio into rough chunks by target duration, then adjusts
        boundaries to align with silence/speech transitions.

        Args:
            audio_path: Path to audio file.
            target_duration: Target segment duration in seconds.
            min_segment_length: Minimum segment duration in seconds.
            max_segment_length: Maximum segment duration in seconds.
            silence_threshold: Silence threshold in dB.
            min_silence_duration: Minimum silence duration to consider as boundary.

        Returns:
            List of AudioSegment objects.
        """
        try:
            from pydub import AudioSegment as PydubSegment
            from pydub.silence import detect_silence
        except ImportError:
            return self.segment_by_duration(audio_path, target_duration)

        audio = PydubSegment.from_file(audio_path)
        total_duration = len(audio) / 1000.0  # seconds

        # Detect all silence regions
        silence_ranges = detect_silence(
            audio,
            min_silence_len=int(min_silence_duration * 1000),
            silence_thresh=silence_threshold
        )

        # Convert to list of silence midpoints (potential split points)
        silence_midpoints = []
        for start_ms, end_ms in silence_ranges:
            mid = (start_ms + end_ms) / 2 / 1000.0
            silence_midpoints.append(mid)

        # Generate initial split points based on target duration
        initial_splits = []
        current = 0.0
        while current < total_duration:
            next_point = current + target_duration
            if next_point >= total_duration:
                break
            initial_splits.append(next_point)
            current = next_point

        # Adjust each split point to nearest silence
        adjusted_splits = [0.0]
        search_window = target_duration * 0.3  # Search within 30% of target

        for split in initial_splits:
            # Find silence point closest to this split within window
            best_point = split
            min_distance = float('inf')

            for silence_pt in silence_midpoints:
                distance = abs(silence_pt - split)
                if distance < min_distance and distance < search_window:
                    # Check segment length constraints
                    prev_split = adjusted_splits[-1]
                    new_duration = silence_pt - prev_split
                    if min_segment_length <= new_duration <= max_segment_length:
                        min_distance = distance
                        best_point = silence_pt

            # Only add if it creates valid segment
            prev_split = adjusted_splits[-1]
            new_duration = best_point - prev_split
            if new_duration >= min_segment_length:
                adjusted_splits.append(best_point)

        adjusted_splits.append(total_duration)

        # Create segments
        segments = []
        segment_idx = 0

        for i in range(len(adjusted_splits) - 1):
            start = adjusted_splits[i]
            end = adjusted_splits[i + 1]
            duration = end - start

            # If segment is too long, split it further
            if duration > max_segment_length:
                sub_segs = self._split_long_segment(
                    audio_path, start, end, max_segment_length, segment_idx
                )
                segments.extend(sub_segs)
                segment_idx += len(sub_segs)
            elif duration >= min_segment_length:
                segment_path = os.path.join(
                    self.temp_dir,
                    f"{Path(audio_path).stem}_hyb{segment_idx:04d}.wav"
                )
                self.extract_audio(audio_path, segment_path, start, end)

                segment = AudioSegment(
                    start_time=start,
                    end_time=end,
                    audio_path=segment_path,
                    duration=duration
                )
                segments.append(segment)
                segment_idx += 1

        return segments

    def _split_long_segment(self,
                            audio_path: str,
                            start: float,
                            end: float,
                            max_duration: float,
                            start_idx: int) -> List[AudioSegment]:
        """Split a long segment into smaller chunks."""
        segments = []
        current = start
        idx = start_idx

        while current < end:
            seg_end = min(current + max_duration, end)
            segment_path = os.path.join(
                self.temp_dir,
                f"{Path(audio_path).stem}_vad{idx:04d}.wav"
            )
            self.extract_audio(audio_path, segment_path, current, seg_end)

            segment = AudioSegment(
                start_time=current,
                end_time=seg_end,
                audio_path=segment_path,
                duration=seg_end - current
            )
            segments.append(segment)

            current = seg_end
            idx += 1

        return segments

    def separate_vocals(self,
                        audio_path: str,
                        output_dir: Optional[str] = None,
                        model: str = "htdemucs") -> Tuple[str, str]:
        """
        Separate vocals from music/background using Demucs.

        Args:
            audio_path: Path to input audio file.
            output_dir: Directory for output files.
            model: Demucs model to use (htdemucs, htdemucs_ft, mdx_extra).

        Returns:
            Tuple of (vocals_path, accompaniment_path).
        """
        output_dir = output_dir or self.temp_dir

        try:
            import demucs.separate

            # Run separation
            demucs.separate.main([
                "-n", model,
                "--two-stems", "vocals",
                "-o", output_dir,
                audio_path
            ])

            # Find output files
            base_name = Path(audio_path).stem
            vocals_path = os.path.join(output_dir, model, base_name, "vocals.wav")
            no_vocals_path = os.path.join(output_dir, model, base_name, "no_vocals.wav")

            return vocals_path, no_vocals_path

        except ImportError:
            # If demucs not available, return original audio
            return audio_path, audio_path

    def load_audio_array(self, audio_path: str) -> Tuple[np.ndarray, int]:
        """
        Load audio file as numpy array.

        Args:
            audio_path: Path to audio file.

        Returns:
            Tuple of (audio_array, sample_rate).
        """
        try:
            import librosa
            audio, sr = librosa.load(audio_path, sr=self.sample_rate, mono=self.mono)
            return audio, sr
        except ImportError:
            import soundfile as sf
            audio, sr = sf.read(audio_path)
            if self.mono and len(audio.shape) > 1:
                audio = audio.mean(axis=1)
            return audio, sr

    def cleanup(self):
        """Remove temporary files."""
        import shutil
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)

    def segment_audio(self,
                      audio_path: str,
                      strategy: str = "hybrid",
                      target_duration: float = 30.0,
                      min_segment_length: float = 5.0,
                      max_segment_length: float = 60.0,
                      overlap: float = 0.5,
                      silence_threshold: float = -40.0,
                      min_silence_duration: float = 0.3) -> List[AudioSegment]:
        """
        Segment audio using the specified strategy.

        Args:
            audio_path: Path to audio file.
            strategy: Segmentation strategy ('hybrid', 'vad', 'duration').
            target_duration: Target segment duration (for hybrid/duration).
            min_segment_length: Minimum segment length.
            max_segment_length: Maximum segment length.
            overlap: Overlap between segments (for duration strategy).
            silence_threshold: Silence threshold in dB (for vad/hybrid).
            min_silence_duration: Minimum silence duration (for vad/hybrid).

        Returns:
            List of AudioSegment objects.
        """
        print(f"🎵 Audio segmentation: Using '{strategy}' strategy")
        print(f"   Target duration: {target_duration}s")
        print(f"   Min/Max segment length: {min_segment_length}s / {max_segment_length}s")

        if strategy == "hybrid":
            print("   📊 Hybrid segmentation: Combining duration-based and VAD-based boundaries")
            return self.segment_hybrid(
                audio_path=audio_path,
                target_duration=target_duration,
                min_segment_length=min_segment_length,
                max_segment_length=max_segment_length,
                silence_threshold=silence_threshold,
                min_silence_duration=min_silence_duration
            )
        elif strategy == "vad":
            print("   🎤 VAD segmentation: Using Voice Activity Detection for boundaries")
            return self.segment_by_vad(
                audio_path=audio_path,
                min_segment_length=min_segment_length,
                max_segment_length=max_segment_length,
                silence_threshold=silence_threshold,
                min_silence_duration=min_silence_duration
            )
        elif strategy == "duration":
            print("   ⏱️  Duration segmentation: Using fixed duration boundaries")
            return self.segment_by_duration(
                audio_path=audio_path,
                segment_duration=target_duration,
                overlap=overlap
            )
        else:
            print(f"   ⚠️  Unknown strategy '{strategy}', falling back to 'hybrid'")
            return self.segment_hybrid(
                audio_path=audio_path,
                target_duration=target_duration,
                min_segment_length=min_segment_length,
                max_segment_length=max_segment_length,
                silence_threshold=silence_threshold,
                min_silence_duration=min_silence_duration
            )
