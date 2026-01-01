"""
Transcription View Widget
Displays transcription results with timeline and speaker information.
Using PyQt-Fluent-Widgets for modern UI.
"""
from typing import Optional

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QApplication,
    QTableWidgetItem, QHeaderView, QAbstractItemView
)
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QColor

from qfluentwidgets import (
    TabWidget, TextEdit, TableWidget, CardWidget,
    BodyLabel, CaptionLabel, StrongBodyLabel, SubtitleLabel,
    PushButton, TransparentPushButton, FluentIcon as FIF,
    InfoBar, InfoBarPosition
)


class TranscriptionView(QWidget):
    """
    Widget for displaying transcription results.
    Shows text with timeline and speaker labels.
    """

    segment_selected = pyqtSignal(int)

    # Speaker colors for visual distinction
    SPEAKER_COLORS = [
        "#6366F1",  # Indigo
        "#8B5CF6",  # Purple
        "#06B6D4",  # Cyan
        "#10B981",  # Emerald
        "#F59E0B",  # Amber
        "#EF4444",  # Red
        "#EC4899",  # Pink
        "#14B8A6",  # Teal
    ]

    def __init__(self, parent=None):
        super().__init__(parent)
        self._result = None
        self._setup_ui()

    def _setup_ui(self):
        """Setup UI components."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        # Tab widget for different views
        self.tab_widget = TabWidget()
        layout.addWidget(self.tab_widget)

        # Full text view
        text_widget = QWidget()
        text_layout = QVBoxLayout(text_widget)
        text_layout.setContentsMargins(16, 16, 16, 16)
        text_layout.setSpacing(12)

        self.text_edit = TextEdit()
        self.text_edit.setReadOnly(True)
        text_layout.addWidget(self.text_edit)

        # Copy button
        copy_layout = QHBoxLayout()
        copy_layout.addStretch()
        self.copy_btn = PushButton(FIF.COPY, "Copy All")
        self.copy_btn.clicked.connect(self._on_copy_all)
        copy_layout.addWidget(self.copy_btn)
        text_layout.addLayout(copy_layout)

        self.tab_widget.addTab(text_widget, "Full Text")

        # Segments view (table)
        segments_widget = QWidget()
        segments_layout = QVBoxLayout(segments_widget)
        segments_layout.setContentsMargins(16, 16, 16, 16)

        self.segments_table = TableWidget()
        self.segments_table.setColumnCount(5)
        self.segments_table.setHorizontalHeaderLabels([
            "Start", "End", "Speaker", "Text", "Confidence"
        ])

        self.segments_table.setBorderVisible(True)
        self.segments_table.setBorderRadius(8)
        self.segments_table.setWordWrap(False)

        header = self.segments_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)

        self.segments_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.segments_table.setAlternatingRowColors(True)
        self.segments_table.cellDoubleClicked.connect(self._on_segment_double_clicked)

        segments_layout.addWidget(self.segments_table)

        self.tab_widget.addTab(segments_widget, "Segments")

        # Speaker view
        speaker_widget = QWidget()
        speaker_layout = QVBoxLayout(speaker_widget)
        speaker_layout.setContentsMargins(16, 16, 16, 16)
        speaker_layout.setSpacing(12)

        self.speaker_info_label = BodyLabel("No speaker information available")
        speaker_layout.addWidget(self.speaker_info_label)

        self.speaker_text = TextEdit()
        self.speaker_text.setReadOnly(True)
        speaker_layout.addWidget(self.speaker_text)

        self.tab_widget.addTab(speaker_widget, "By Speaker")

        # Stats view
        stats_widget = QWidget()
        stats_layout = QVBoxLayout(stats_widget)
        stats_layout.setContentsMargins(16, 16, 16, 16)

        self.stats_label = BodyLabel("No statistics available")
        self.stats_label.setWordWrap(True)
        stats_layout.addWidget(self.stats_label)
        stats_layout.addStretch()

        self.tab_widget.addTab(stats_widget, "Statistics")

    def set_result(self, result):
        """
        Set transcription result to display.

        Args:
            result: TranscriptionResult object.
        """
        self._result = result
        self._update_text_view()
        self._update_segments_view()
        self._update_speaker_view()
        self._update_stats_view()

    def get_result(self):
        """Get current result."""
        return self._result

    def _update_text_view(self):
        """Update full text display."""
        if self._result is None:
            self.text_edit.clear()
            return

        # Check if we have processed (merged) text
        if hasattr(self._result, 'processed_text') and self._result.processed_text:
            # Show processed continuous text
            processed = self._result.processed_text
            # Format paragraphs
            paragraphs = processed.split('\n\n')
            html_parts = []
            for para in paragraphs:
                if para.strip():
                    html_parts.append(
                        f'<p style="margin: 8px 0; padding: 8px 0; line-height: 1.6;">{para.strip()}</p>'
                    )
            self.text_edit.setHtml("".join(html_parts))
            return

        # Fallback: Build formatted text with speaker labels
        html_parts = []
        current_speaker = None
        speaker_colors = {}
        color_idx = 0

        for segment in self._result.segments:
            speaker = segment.speaker

            # Assign color to speaker
            if speaker and speaker not in speaker_colors:
                speaker_colors[speaker] = self.SPEAKER_COLORS[color_idx % len(self.SPEAKER_COLORS)]
                color_idx += 1

            # Add speaker change indicator
            if speaker and speaker != current_speaker:
                html_parts.append(
                    f'<p style="margin-top: 12px;">'
                    f'<span style="background-color: {speaker_colors[speaker]}33; '
                    f'color: {speaker_colors[speaker]}; '
                    f'padding: 4px 10px; border-radius: 4px; font-weight: 600;">'
                    f'{speaker}</span></p>'
                )
                current_speaker = speaker

            # Add text
            text = segment.text.strip()
            if speaker and speaker in speaker_colors:
                html_parts.append(
                    f'<p style="border-left: 3px solid {speaker_colors[speaker]}; '
                    f'padding: 8px 12px; margin: 4px 0;">{text}</p>'
                )
            else:
                html_parts.append(f'<p style="margin: 4px 0; padding: 8px 0;">{text}</p>')

        self.text_edit.setHtml("".join(html_parts))

    def _update_segments_view(self):
        """Update segments table."""
        if self._result is None:
            self.segments_table.setRowCount(0)
            return

        segments = self._result.segments
        self.segments_table.setRowCount(len(segments))

        speaker_colors = {}
        color_idx = 0

        for i, segment in enumerate(segments):
            # Time formatting
            start_item = QTableWidgetItem(self._format_time(segment.start))
            start_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

            end_item = QTableWidgetItem(self._format_time(segment.end))
            end_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

            # Speaker
            speaker = segment.speaker or ""
            speaker_item = QTableWidgetItem(speaker)
            speaker_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

            if speaker:
                if speaker not in speaker_colors:
                    speaker_colors[speaker] = self.SPEAKER_COLORS[color_idx % len(self.SPEAKER_COLORS)]
                    color_idx += 1
                color = speaker_colors[speaker]
                speaker_item.setBackground(QColor(color + "33"))
                speaker_item.setForeground(QColor(color))

            # Text
            text_item = QTableWidgetItem(segment.text.strip())

            # Confidence
            conf = segment.confidence
            conf_item = QTableWidgetItem(f"{conf:.1%}" if conf else "-")
            conf_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

            self.segments_table.setItem(i, 0, start_item)
            self.segments_table.setItem(i, 1, end_item)
            self.segments_table.setItem(i, 2, speaker_item)
            self.segments_table.setItem(i, 3, text_item)
            self.segments_table.setItem(i, 4, conf_item)

    def _update_speaker_view(self):
        """Update speaker-grouped view."""
        if self._result is None:
            self.speaker_info_label.setText("No speaker information available")
            self.speaker_text.clear()
            return

        # Group by speaker
        speaker_texts = {}
        for segment in self._result.segments:
            speaker = segment.speaker or "Unknown"
            if speaker not in speaker_texts:
                speaker_texts[speaker] = []
            speaker_texts[speaker].append(segment.text.strip())

        if len(speaker_texts) <= 1 and "Unknown" in speaker_texts:
            self.speaker_info_label.setText("No speaker diarization data")
            self.speaker_text.setPlainText(self._result.text)
            return

        self.speaker_info_label.setText(f"Detected {len(speaker_texts)} speakers")

        # Build formatted output
        html_parts = []
        color_idx = 0

        for speaker, texts in speaker_texts.items():
            color = self.SPEAKER_COLORS[color_idx % len(self.SPEAKER_COLORS)]
            html_parts.append(
                f'<div style="margin-bottom: 24px;">'
                f'<div style="background-color: {color}22; color: {color}; '
                f'padding: 8px 16px; border-radius: 8px; font-weight: 600; '
                f'margin-bottom: 12px; display: inline-block;">{speaker}</div>'
                f'<p style="padding: 0 16px; line-height: 1.6;">{" ".join(texts)}</p>'
                f'</div>'
            )
            color_idx += 1

        self.speaker_text.setHtml("".join(html_parts))

    def _update_stats_view(self):
        """Update statistics view."""
        if self._result is None:
            self.stats_label.setText("No statistics available")
            return

        segments = self._result.segments

        # Calculate statistics
        total_duration = self._result.duration
        total_chars = len(self._result.text)
        total_words = len(self._result.text.split())
        num_segments = len(segments)

        # Speaker stats
        speaker_times = {}
        for seg in segments:
            speaker = seg.speaker or "Unknown"
            duration = seg.end - seg.start
            speaker_times[speaker] = speaker_times.get(speaker, 0) + duration

        # Build stats text
        stats_html = f"""
        <div style="line-height: 2;">
        <h3 style="color: #6366F1; margin-bottom: 16px;">📊 Transcription Statistics</h3>
        <table style="margin: 12px 0; width: 100%;">
            <tr><td style="padding: 8px 0;"><b>⏱️ Total Duration:</b></td><td>{self._format_duration(total_duration)}</td></tr>
            <tr><td style="padding: 8px 0;"><b>📝 Total Characters:</b></td><td>{total_chars:,}</td></tr>
            <tr><td style="padding: 8px 0;"><b>📖 Total Words:</b></td><td>{total_words:,}</td></tr>
            <tr><td style="padding: 8px 0;"><b>🎯 Number of Segments:</b></td><td>{num_segments}</td></tr>
            <tr><td style="padding: 8px 0;"><b>🌐 Detected Language:</b></td><td>{self._result.language or 'Unknown'}</td></tr>
        </table>
        """

        if len(speaker_times) > 1 or "Unknown" not in speaker_times:
            stats_html += "<h3 style='color: #8B5CF6; margin: 24px 0 16px 0;'>🎤 Speaker Statistics</h3><table>"
            for speaker, time in sorted(speaker_times.items(), key=lambda x: -x[1]):
                percentage = (time / total_duration * 100) if total_duration > 0 else 0
                stats_html += (
                    f'<tr><td style="padding: 8px 0;"><b>{speaker}:</b></td>'
                    f'<td>{self._format_duration(time)} ({percentage:.1f}%)</td></tr>'
                )
            stats_html += "</table>"

        stats_html += "</div>"
        self.stats_label.setText(stats_html)

    @staticmethod
    def _format_time(seconds: float) -> str:
        """Format time as MM:SS.mmm"""
        minutes = int(seconds // 60)
        secs = seconds % 60
        return f"{minutes:02d}:{secs:05.2f}"

    @staticmethod
    def _format_duration(seconds: float) -> str:
        """Format duration as HH:MM:SS"""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)

        if hours > 0:
            return f"{hours}:{minutes:02d}:{secs:02d}"
        return f"{minutes}:{secs:02d}"

    def _on_copy_all(self):
        """Copy all text to clipboard."""
        if self._result:
            QApplication.clipboard().setText(self._result.text)
            InfoBar.success(
                title="Copied",
                content="Text copied to clipboard",
                parent=self.window(),
                position=InfoBarPosition.TOP,
                duration=2000
            )

    def _on_segment_double_clicked(self, row: int, column: int):
        """Handle segment double-click."""
        self.segment_selected.emit(row)

    def clear(self):
        """Clear all content."""
        self._result = None
        self.text_edit.clear()
        self.segments_table.setRowCount(0)
        self.speaker_text.clear()
        self.stats_label.setText("No statistics available")

