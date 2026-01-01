"""
Task Manager Module
Handles asynchronous transcription tasks with Qt threading.
"""
from typing import Optional, Callable, Dict, Any, List
from dataclasses import dataclass, field
from enum import Enum
import time
import traceback

from PyQt6.QtCore import QObject, QThread, pyqtSignal, QMutex, QMutexLocker


class TaskStatus(Enum):
    """Task execution status."""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    PAUSED = "paused"


@dataclass
class TaskProgress:
    """Progress information for a task."""
    current: int = 0
    total: int = 100
    message: str = ""

    @property
    def percentage(self) -> float:
        if self.total == 0:
            return 0
        return (self.current / self.total) * 100


@dataclass
class TranscriptionTask:
    """Represents a transcription task."""
    task_id: str
    audio_path: str
    model_name: str
    language: Optional[str] = None
    enable_diarization: bool = False
    num_speakers: Optional[int] = None
    diarization_backend: str = "auto"
    options: Dict[str, Any] = field(default_factory=dict)

    # Runtime state
    status: TaskStatus = TaskStatus.PENDING
    progress: TaskProgress = field(default_factory=TaskProgress)
    result: Any = None
    error: Optional[str] = None
    start_time: Optional[float] = None
    end_time: Optional[float] = None

    # Detailed timing breakdown
    model_load_time: Optional[float] = None  # Time to load model
    segmentation_time: Optional[float] = None  # Time for audio segmentation
    transcription_time: Optional[float] = None  # Time for actual transcription
    diarization_time: Optional[float] = None  # Time for speaker diarization

    @property
    def elapsed_time(self) -> float:
        if self.start_time is None:
            return 0
        end = self.end_time or time.time()
        return end - self.start_time

    def get_timing_summary(self) -> str:
        """Get a formatted summary of timing information."""
        if self.start_time is None:
            return "No timing data available"

        lines = []
        lines.append(f"⏱️  Total Time: {self._format_duration(self.elapsed_time)}")

        if self.model_load_time is not None:
            lines.append(f"   📥 Model Loading: {self._format_duration(self.model_load_time)}")

        if self.segmentation_time is not None:
            lines.append(f"   ✂️  Segmentation: {self._format_duration(self.segmentation_time)}")

        if self.transcription_time is not None:
            lines.append(f"   🎤 Transcription: {self._format_duration(self.transcription_time)}")

        if self.diarization_time is not None:
            lines.append(f"   👥 Diarization: {self._format_duration(self.diarization_time)}")

        return "\n".join(lines)

    @staticmethod
    def _format_duration(seconds: float) -> str:
        """Format duration in human-readable format."""
        if seconds < 1:
            return f"{seconds*1000:.0f}ms"
        elif seconds < 60:
            return f"{seconds:.2f}s"
        else:
            minutes = int(seconds // 60)
            secs = seconds % 60
            return f"{minutes}m {secs:.1f}s"
        return end - self.start_time


class TranscriptionWorker(QThread):
    """
    Worker thread for running transcription tasks.
    """

    # Signals
    progress_updated = pyqtSignal(str, int, int, str)  # task_id, current, total, message
    task_completed = pyqtSignal(str, object)  # task_id, result
    task_failed = pyqtSignal(str, str)  # task_id, error_message
    segment_completed = pyqtSignal(str, int, object)  # task_id, segment_idx, segment_result

    def __init__(self, task: TranscriptionTask, model_factory: Callable,
                 streaming_output_path: str = None, streaming_format: str = 'txt'):
        super().__init__()
        self.task = task
        self.model_factory = model_factory
        self._is_cancelled = False
        self._is_paused = False
        self._mutex = QMutex()
        self._model = None  # Keep reference to unload later
        self._streaming_output_path = streaming_output_path
        self._streaming_format = streaming_format
        self._streaming_writer = None

    def run(self):
        """Execute the transcription task."""
        try:
            self.task.status = TaskStatus.RUNNING
            self.task.start_time = time.time()

            # Initialize streaming writer if path is provided
            if self._streaming_output_path:
                try:
                    from src.utils.export import StreamingWriter
                    self._streaming_writer = StreamingWriter(
                        self._streaming_output_path,
                        format=self._streaming_format,
                        include_speakers=True
                    )
                    self._streaming_writer.open()
                except Exception as e:
                    print(f"Warning: Failed to initialize streaming writer: {e}")
                    self._streaming_writer = None

            # Create model instance
            self._model = self.model_factory(self.task.model_name)

            self.progress_updated.emit(
                self.task.task_id, 0, 100, "Loading model..."
            )

            # Load model and record time
            model_load_start = time.time()
            self._model.load_model()
            self.task.model_load_time = time.time() - model_load_start

            if self._check_cancelled():
                self._cleanup_model()
                return

            self.progress_updated.emit(
                self.task.task_id, 10, 100, "Processing audio..."
            )

            # Run transcription and record time
            transcription_start = time.time()
            if self.task.enable_diarization:
                result = self._model.transcribe_with_diarization(
                    self.task.audio_path,
                    num_speakers=self.task.num_speakers,
                    diarization_backend=self.task.diarization_backend,
                    language=self.task.language,
                    **self.task.options
                )
            else:
                result = self._model.transcribe(
                    self.task.audio_path,
                    language=self.task.language,
                    **self.task.options
                )
            self.task.transcription_time = time.time() - transcription_start

            if self._check_cancelled():
                self._cleanup_model()
                return

            # Write segments to streaming output
            if self._streaming_writer and result and hasattr(result, 'segments'):
                for idx, segment in enumerate(result.segments):
                    self._streaming_writer.write_segment(segment)
                    self.segment_completed.emit(self.task.task_id, idx, segment)

            self.progress_updated.emit(
                self.task.task_id, 100, 100, "Complete"
            )

            self.task.result = result
            self.task.status = TaskStatus.COMPLETED
            self.task.end_time = time.time()

            # Print timing summary
            print("\n" + "="*60)
            print(f"✅ Task {self.task.task_id} completed successfully!")
            print(self.task.get_timing_summary())
            print("="*60 + "\n")

            # Unload model to free memory
            self._cleanup_model()

            self.task_completed.emit(self.task.task_id, result)

        except Exception as e:
            self.task.status = TaskStatus.FAILED
            self.task.error = str(e)
            self.task.end_time = time.time()

            # Cleanup on error
            self._cleanup_model()

            error_detail = f"{str(e)}\n{traceback.format_exc()}"
            self.task_failed.emit(self.task.task_id, error_detail)

    def _cleanup_model(self):
        """Unload model and free memory."""
        # Close streaming writer if open
        if self._streaming_writer is not None:
            try:
                self._streaming_writer.close()
            except Exception as e:
                print(f"Warning: Error closing streaming writer: {e}")
            finally:
                self._streaming_writer = None

        if self._model is not None:
            try:
                self._model.unload_model()
            except Exception as e:
                print(f"Warning: Error unloading model: {e}")
                import traceback
                traceback.print_exc()
            finally:
                self._model = None

        # Force garbage collection
        try:
            import gc
            gc.collect()
        except Exception:
            pass

    def _check_cancelled(self) -> bool:
        """Check if task was cancelled."""
        with QMutexLocker(self._mutex):
            if self._is_cancelled:
                self.task.status = TaskStatus.CANCELLED
                self.task.end_time = time.time()
                return True
        return False

    def cancel(self):
        """Cancel the task."""
        with QMutexLocker(self._mutex):
            self._is_cancelled = True

    def pause(self):
        """Pause the task."""
        with QMutexLocker(self._mutex):
            self._is_paused = True
            self.task.status = TaskStatus.PAUSED

    def resume(self):
        """Resume the task."""
        with QMutexLocker(self._mutex):
            self._is_paused = False
            self.task.status = TaskStatus.RUNNING


class LongAudioWorker(QThread):
    """
    Worker for processing long audio files with segmentation.
    """

    progress_updated = pyqtSignal(str, int, int, str)
    segmentation_progress = pyqtSignal(str, int, int, str)  # task_id, current, total, message
    segment_completed = pyqtSignal(str, int, object)
    task_completed = pyqtSignal(str, object)
    task_failed = pyqtSignal(str, str)

    def __init__(self,
                 task: TranscriptionTask,
                 model_factory: Callable,
                 audio_processor,
                 segment_duration: float = 30.0,
                 config=None):
        super().__init__()
        self.task = task
        self.model_factory = model_factory
        self.audio_processor = audio_processor
        self.segment_duration = segment_duration
        self.config = config
        self._is_cancelled = False
        self._mutex = QMutex()
        self._model = None  # Keep reference to unload later

    def run(self):
        """Process long audio with segmentation."""
        try:
            self.task.status = TaskStatus.RUNNING
            self.task.start_time = time.time()

            # Create model
            self._model = self.model_factory(self.task.model_name)

            self.progress_updated.emit(
                self.task.task_id, 0, 100, "Loading model..."
            )

            # Record model loading time
            model_load_start = time.time()
            self._model.load_model()
            self.task.model_load_time = time.time() - model_load_start

            if self._check_cancelled():
                self._cleanup_model()
                return

            self.progress_updated.emit(
                self.task.task_id, 5, 100, "Segmenting audio..."
            )

            # Emit segmentation start
            self.segmentation_progress.emit(
                self.task.task_id, 0, 100, "Starting audio segmentation..."
            )

            # Get segmentation config or use defaults
            if self.config and hasattr(self.config, 'audio') and hasattr(self.config.audio, 'segmentation'):
                seg_cfg = self.config.audio.segmentation
                strategy = seg_cfg.strategy
                target_duration = seg_cfg.target_duration
                min_segment_length = seg_cfg.min_segment_length
                max_segment_length = seg_cfg.max_segment_length
                overlap = seg_cfg.overlap
                silence_threshold = seg_cfg.silence_threshold
                min_silence_duration = seg_cfg.min_silence_duration
            else:
                # Default values
                strategy = "hybrid"
                target_duration = self.segment_duration
                min_segment_length = 5.0
                max_segment_length = 60.0
                overlap = 0.5
                silence_threshold = -40.0
                min_silence_duration = 0.3

            # Segment audio using the configured strategy and record time
            self.segmentation_progress.emit(
                self.task.task_id, 30, 100, f"Segmenting with {strategy} strategy..."
            )

            segmentation_start = time.time()
            segments = self.audio_processor.segment_audio(
                audio_path=self.task.audio_path,
                strategy=strategy,
                target_duration=target_duration,
                min_segment_length=min_segment_length,
                max_segment_length=max_segment_length,
                overlap=overlap,
                silence_threshold=silence_threshold,
                min_silence_duration=min_silence_duration
            )
            self.task.segmentation_time = time.time() - segmentation_start

            # Segmentation complete
            self.segmentation_progress.emit(
                self.task.task_id, 100, 100, f"Segmentation complete: {len(segments)} segments created"
            )

            if self._check_cancelled():
                self._cleanup_model()
                return

            total_segments = len(segments)
            all_results = []

            # Record transcription time
            transcription_start = time.time()

            # Process each segment
            for i, segment in enumerate(segments):
                if self._check_cancelled():
                    self._cleanup_model()
                    return

                progress = int(10 + (i / total_segments) * 85)
                self.progress_updated.emit(
                    self.task.task_id,
                    progress,
                    100,
                    f"Processing segment {i+1}/{total_segments}"
                )

                # Transcribe segment
                if self.task.enable_diarization:
                    result = self._model.transcribe_with_diarization(
                        segment.audio_path,
                        num_speakers=self.task.num_speakers,
                        diarization_backend=self.task.diarization_backend,
                        language=self.task.language
                    )
                else:
                    result = self._model.transcribe(
                        segment.audio_path,
                        language=self.task.language
                    )

                # Adjust timestamps to original audio timeline
                for seg in result.segments:
                    seg.start += segment.start_time
                    seg.end += segment.start_time

                all_results.append(result)
                self.segment_completed.emit(self.task.task_id, i, result)

            self.task.transcription_time = time.time() - transcription_start

            # Merge all results
            merged_result = self._merge_results(all_results)

            self.progress_updated.emit(
                self.task.task_id, 100, 100, "Complete"
            )

            self.task.result = merged_result
            self.task.status = TaskStatus.COMPLETED
            self.task.end_time = time.time()

            # Print timing summary
            print("\n" + "="*60)
            print(f"✅ Task {self.task.task_id} completed successfully!")
            print(f"📊 Segments processed: {total_segments}")
            print(self.task.get_timing_summary())
            print("="*60 + "\n")

            # Unload model to free memory
            self._cleanup_model()

            self.task_completed.emit(self.task.task_id, merged_result)

        except Exception as e:
            self.task.status = TaskStatus.FAILED
            self.task.error = str(e)
            self.task.end_time = time.time()

            # Cleanup on error
            self._cleanup_model()

            error_detail = f"{str(e)}\n{traceback.format_exc()}"
            self.task_failed.emit(self.task.task_id, error_detail)

    def _cleanup_model(self):
        """Unload model and free memory."""
        if self._model is not None:
            try:
                self._model.unload_model()
            except Exception as e:
                print(f"Warning: Error unloading model: {e}")
                import traceback
                traceback.print_exc()
            finally:
                self._model = None

        # Force garbage collection
        try:
            import gc
            gc.collect()
        except Exception:
            pass

    def _check_cancelled(self) -> bool:
        with QMutexLocker(self._mutex):
            if self._is_cancelled:
                self.task.status = TaskStatus.CANCELLED
                self.task.end_time = time.time()
                return True
        return False

    def _merge_results(self, results: List) -> Any:
        """Merge multiple transcription results."""
        from src.models.base_asr import TranscriptionResult, TranscriptionSegment

        all_segments = []
        full_text_parts = []

        for result in results:
            all_segments.extend(result.segments)
            full_text_parts.append(result.text)

        # Sort segments by start time
        all_segments.sort(key=lambda s: s.start)

        return TranscriptionResult(
            segments=all_segments,
            text=" ".join(full_text_parts),
            language=results[0].language if results else None,
            duration=all_segments[-1].end if all_segments else 0
        )

    def cancel(self):
        with QMutexLocker(self._mutex):
            self._is_cancelled = True


class TaskManager(QObject):
    """
    Manages transcription tasks and workers.
    """

    # Signals for UI updates
    task_added = pyqtSignal(str)  # task_id
    task_started = pyqtSignal(str)
    task_progress = pyqtSignal(str, int, int, str)  # task_id, current, total, message
    segmentation_progress = pyqtSignal(str, int, int, str)  # task_id, current, total, message
    task_completed = pyqtSignal(str, object)
    task_failed = pyqtSignal(str, str)
    task_cancelled = pyqtSignal(str)

    def __init__(self, model_factory: Callable):
        super().__init__()
        self.model_factory = model_factory
        self.tasks: Dict[str, TranscriptionTask] = {}
        self.workers: Dict[str, QThread] = {}
        self._task_counter = 0

    def create_task(self,
                    audio_path: str,
                    model_name: str,
                    language: Optional[str] = None,
                    enable_diarization: bool = False,
                    num_speakers: Optional[int] = None,
                    diarization_backend: str = "auto",
                    **options) -> str:
        """
        Create a new transcription task.

        Returns:
            Task ID.
        """
        self._task_counter += 1
        task_id = f"task_{self._task_counter:04d}"

        task = TranscriptionTask(
            task_id=task_id,
            audio_path=audio_path,
            model_name=model_name,
            language=language,
            enable_diarization=enable_diarization,
            num_speakers=num_speakers,
            diarization_backend=diarization_backend,
            options=options
        )

        self.tasks[task_id] = task
        self.task_added.emit(task_id)

        return task_id

    def start_task(self, task_id: str, use_segmentation: bool = False,
                   audio_processor=None, segment_duration: float = 30.0,
                   streaming_output_path: str = None, streaming_format: str = 'txt',
                   config=None):
        """
        Start a task.

        Args:
            task_id: Task ID to start.
            use_segmentation: Whether to use audio segmentation for long files.
            audio_processor: Audio processor instance for segmentation.
            segment_duration: Duration of each segment in seconds.
            streaming_output_path: Path to write streaming output (optional).
            streaming_format: Format for streaming output ('txt', 'srt', 'vtt', 'json').
            config: Application configuration object.
        """
        if task_id not in self.tasks:
            return

        task = self.tasks[task_id]

        if use_segmentation and audio_processor:
            worker = LongAudioWorker(
                task, self.model_factory, audio_processor, segment_duration, config
            )
        else:
            worker = TranscriptionWorker(
                task, self.model_factory,
                streaming_output_path=streaming_output_path,
                streaming_format=streaming_format
            )

        # Connect signals
        worker.progress_updated.connect(self._on_progress)
        worker.task_completed.connect(self._on_completed)
        worker.task_failed.connect(self._on_failed)

        # Connect segmentation progress for LongAudioWorker
        if isinstance(worker, LongAudioWorker):
            worker.segmentation_progress.connect(self._on_segmentation_progress)

        self.workers[task_id] = worker

        self.task_started.emit(task_id)
        worker.start()

    def cancel_task(self, task_id: str):
        """Cancel a running task."""
        if task_id in self.workers:
            self.workers[task_id].cancel()
            self.task_cancelled.emit(task_id)

    def get_task(self, task_id: str) -> Optional[TranscriptionTask]:
        """Get task by ID."""
        return self.tasks.get(task_id)

    def get_all_tasks(self) -> List[TranscriptionTask]:
        """Get all tasks."""
        return list(self.tasks.values())

    def _on_progress(self, task_id: str, current: int, total: int, message: str):
        """Handle progress update."""
        if task_id in self.tasks:
            self.tasks[task_id].progress = TaskProgress(current, total, message)
        self.task_progress.emit(task_id, current, total, message)

    def _on_segmentation_progress(self, task_id: str, current: int, total: int, message: str):
        """Handle segmentation progress update."""
        self.segmentation_progress.emit(task_id, current, total, message)

    def _on_completed(self, task_id: str, result):
        """Handle task completion."""
        self.task_completed.emit(task_id, result)
        self._cleanup_worker(task_id)

    def _on_failed(self, task_id: str, error: str):
        """Handle task failure."""
        self.task_failed.emit(task_id, error)
        self._cleanup_worker(task_id)

    def _cleanup_worker(self, task_id: str):
        """Clean up worker thread."""
        if task_id in self.workers:
            worker = self.workers[task_id]
            worker.quit()
            worker.wait()
            del self.workers[task_id]

