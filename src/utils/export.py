"""
Export Utilities
Functions for exporting transcription results in various formats.
"""
import json
import os
from typing import Optional, Callable, List
from pathlib import Path
from threading import Lock


class StreamingWriter:
    """
    Streaming writer for transcription results.
    Writes segments incrementally as they become available.
    """

    def __init__(self, output_path: str, format: str = 'txt',
                 include_speakers: bool = True,
                 on_segment_written: Optional[Callable] = None):
        """
        Initialize streaming writer.

        Args:
            output_path: Path for output file.
            format: Output format ('txt', 'srt', 'vtt', 'json').
            include_speakers: Whether to include speaker labels.
            on_segment_written: Optional callback when a segment is written.
        """
        self.output_path = output_path
        self.format = format.lower()
        self.include_speakers = include_speakers
        self.on_segment_written = on_segment_written
        self._lock = Lock()
        self._segment_count = 0
        self._segments: List = []
        self._file_handle = None
        self._initialized = False

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def open(self):
        """Open the output file and write header if needed."""
        with self._lock:
            if self._initialized:
                return

            # Ensure directory exists
            os.makedirs(os.path.dirname(self.output_path) or '.', exist_ok=True)

            self._file_handle = open(self.output_path, 'w', encoding='utf-8')

            # Write format-specific headers
            if self.format == 'vtt':
                self._file_handle.write("WEBVTT\n\n")
            elif self.format == 'json':
                self._file_handle.write('{"segments": [\n')

            self._initialized = True
            self._segment_count = 0

    def write_segment(self, segment) -> None:
        """
        Write a single segment to the output file.

        Args:
            segment: TranscriptionSegment object or dict with text, start, end.
        """
        with self._lock:
            if not self._initialized:
                self.open()

            self._segment_count += 1
            self._segments.append(segment)

            # Format based on output type
            if self.format == 'txt':
                self._write_txt_segment(segment)
            elif self.format == 'srt':
                self._write_srt_segment(segment)
            elif self.format == 'vtt':
                self._write_vtt_segment(segment)
            elif self.format == 'json':
                self._write_json_segment(segment)

            # Flush to ensure data is written
            self._file_handle.flush()

            # Call callback if provided
            if self.on_segment_written:
                try:
                    self.on_segment_written(self._segment_count, segment)
                except Exception:
                    pass

    def _get_segment_data(self, segment):
        """Extract data from segment (handles both dict and object)."""
        if isinstance(segment, dict):
            return {
                'text': segment.get('text', ''),
                'start': segment.get('start', 0),
                'end': segment.get('end', 0),
                'speaker': segment.get('speaker'),
            }
        else:
            return {
                'text': getattr(segment, 'text', ''),
                'start': getattr(segment, 'start', 0),
                'end': getattr(segment, 'end', 0),
                'speaker': getattr(segment, 'speaker', None),
            }

    def _write_txt_segment(self, segment):
        """Write segment as plain text."""
        data = self._get_segment_data(segment)
        text = data['text'].strip()

        if self.include_speakers and data['speaker']:
            if self._segment_count == 1 or (
                len(self._segments) > 1 and
                self._get_segment_data(self._segments[-2]).get('speaker') != data['speaker']
            ):
                self._file_handle.write(f"\n[{data['speaker']}]\n")

        self._file_handle.write(f"{text}\n")

    def _write_srt_segment(self, segment):
        """Write segment in SRT format."""
        data = self._get_segment_data(segment)

        start_time = self._format_srt_time(data['start'])
        end_time = self._format_srt_time(data['end'])
        text = data['text'].strip()

        if data['speaker']:
            text = f"[{data['speaker']}] {text}"

        self._file_handle.write(f"{self._segment_count}\n")
        self._file_handle.write(f"{start_time} --> {end_time}\n")
        self._file_handle.write(f"{text}\n\n")

    def _write_vtt_segment(self, segment):
        """Write segment in VTT format."""
        data = self._get_segment_data(segment)

        start_time = self._format_vtt_time(data['start'])
        end_time = self._format_vtt_time(data['end'])
        text = data['text'].strip()

        if data['speaker']:
            text = f"<v {data['speaker']}>{text}"

        self._file_handle.write(f"{start_time} --> {end_time}\n")
        self._file_handle.write(f"{text}\n\n")

    def _write_json_segment(self, segment):
        """Write segment in JSON format."""
        data = self._get_segment_data(segment)

        # Add comma for all but first segment
        if self._segment_count > 1:
            self._file_handle.write(",\n")

        json_data = {
            "index": self._segment_count,
            "text": data['text'],
            "start": data['start'],
            "end": data['end'],
        }
        if data['speaker']:
            json_data["speaker"] = data['speaker']

        self._file_handle.write(json.dumps(json_data, ensure_ascii=False, indent=2))

    @staticmethod
    def _format_srt_time(seconds: float) -> str:
        """Format time for SRT (HH:MM:SS,mmm)."""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        millis = int((seconds % 1) * 1000)
        return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"

    @staticmethod
    def _format_vtt_time(seconds: float) -> str:
        """Format time for VTT (HH:MM:SS.mmm)."""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        millis = int((seconds % 1) * 1000)
        return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"

    def close(self):
        """Close the output file and write footer if needed."""
        with self._lock:
            if not self._initialized or self._file_handle is None:
                return

            # Write format-specific footers
            if self.format == 'json':
                self._file_handle.write('\n],\n')
                self._file_handle.write(f'"total_segments": {self._segment_count}\n')
                self._file_handle.write('}')

            self._file_handle.close()
            self._file_handle = None
            self._initialized = False

    @property
    def segment_count(self) -> int:
        """Get the number of segments written."""
        return self._segment_count

    @property
    def segments(self) -> List:
        """Get all written segments."""
        return self._segments.copy()


def export_to_txt(result, output_path: str, include_speakers: bool = True) -> str:
    """
    Export transcription to plain text file.

    Args:
        result: TranscriptionResult object.
        output_path: Path for output file.
        include_speakers: Whether to include speaker labels.

    Returns:
        Path to exported file.
    """
    lines = []

    # Use processed text if available (merged into coherent sentences)
    if hasattr(result, 'processed_text') and result.processed_text:
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(result.processed_text)
        return output_path

    if include_speakers and any(seg.speaker for seg in result.segments):
        current_speaker = None
        for seg in result.segments:
            if seg.speaker and seg.speaker != current_speaker:
                lines.append(f"\n[{seg.speaker}]")
                current_speaker = seg.speaker
            lines.append(seg.text.strip())
    else:
        lines.append(result.text)

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write("\n".join(lines))

    return output_path


def export_to_srt(result, output_path: str) -> str:
    """
    Export transcription to SRT subtitle format.

    Args:
        result: TranscriptionResult object.
        output_path: Path for output file.

    Returns:
        Path to exported file.
    """
    content = result.to_srt()

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(content)

    return output_path


def export_to_vtt(result, output_path: str) -> str:
    """
    Export transcription to WebVTT subtitle format.

    Args:
        result: TranscriptionResult object.
        output_path: Path for output file.

    Returns:
        Path to exported file.
    """
    content = result.to_vtt()

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(content)

    return output_path


def export_to_json(result, output_path: str, pretty: bool = True) -> str:
    """
    Export transcription to JSON format with full metadata.

    Args:
        result: TranscriptionResult object.
        output_path: Path for output file.
        pretty: Whether to format JSON with indentation.

    Returns:
        Path to exported file.
    """
    data = result.to_dict()

    with open(output_path, 'w', encoding='utf-8') as f:
        if pretty:
            json.dump(data, f, ensure_ascii=False, indent=2)
        else:
            json.dump(data, f, ensure_ascii=False)

    return output_path


def export_to_ass(result, output_path: str,
                  style_name: str = "Default",
                  font_name: str = "Arial",
                  font_size: int = 20) -> str:
    """
    Export transcription to ASS/SSA subtitle format.

    Args:
        result: TranscriptionResult object.
        output_path: Path for output file.
        style_name: Name of the style.
        font_name: Font family name.
        font_size: Font size in points.

    Returns:
        Path to exported file.
    """
    # ASS header
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
WrapStyle: 0

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: {style_name},{font_name},{font_size},&H00FFFFFF,&H000000FF,&H00000000,&H80000000,0,0,0,0,100,100,0,0,1,2,1,2,10,10,10,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    lines = [header]

    for seg in result.segments:
        start = _format_ass_time(seg.start)
        end = _format_ass_time(seg.end)
        text = seg.text.strip().replace('\n', '\\N')

        speaker_prefix = ""
        if seg.speaker:
            speaker_prefix = f"[{seg.speaker}] "

        lines.append(
            f"Dialogue: 0,{start},{end},{style_name},,0,0,0,,{speaker_prefix}{text}"
        )

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write("\n".join(lines))

    return output_path


def _format_ass_time(seconds: float) -> str:
    """Format time for ASS format (H:MM:SS.cc)."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    centis = int((seconds % 1) * 100)
    return f"{hours}:{minutes:02d}:{secs:02d}.{centis:02d}"


def auto_export(result,
                base_path: str,
                formats: list = None,
                include_speakers: bool = True) -> dict:
    """
    Export transcription to multiple formats at once.

    Args:
        result: TranscriptionResult object.
        base_path: Base path without extension.
        formats: List of formats to export ('txt', 'srt', 'vtt', 'json', 'ass').
                 Defaults to all formats.
        include_speakers: Whether to include speaker labels in text export.

    Returns:
        Dict mapping format to output path.
    """
    if formats is None:
        formats = ['txt', 'srt', 'vtt', 'json']

    exported = {}

    for fmt in formats:
        output_path = f"{base_path}.{fmt}"

        if fmt == 'txt':
            export_to_txt(result, output_path, include_speakers)
        elif fmt == 'srt':
            export_to_srt(result, output_path)
        elif fmt == 'vtt':
            export_to_vtt(result, output_path)
        elif fmt == 'json':
            export_to_json(result, output_path)
        elif fmt == 'ass':
            export_to_ass(result, output_path)

        exported[fmt] = output_path

    return exported


def generate_output_path(input_path: str,
                         output_dir: Optional[str] = None,
                         suffix: str = "_transcription",
                         extension: str = "txt") -> str:
    """
    Generate output file path based on input file.

    Args:
        input_path: Path to input file.
        output_dir: Output directory. Uses input file directory if None.
        suffix: Suffix to add to filename.
        extension: File extension for output.

    Returns:
        Generated output path.
    """
    input_path = Path(input_path)

    if output_dir:
        output_dir = Path(output_dir)
        os.makedirs(output_dir, exist_ok=True)
    else:
        output_dir = input_path.parent

    output_name = f"{input_path.stem}{suffix}.{extension}"
    return str(output_dir / output_name)

