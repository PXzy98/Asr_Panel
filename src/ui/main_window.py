"""
Main Window
Primary application window for ASR Dashboard using PyQt-Fluent-Widgets.
"""
import os
from typing import Optional, List
from pathlib import Path

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout,
    QFileDialog, QApplication, QDialog
)
from PyQt6.QtCore import Qt, QSettings

# Import Fluent Widgets
from qfluentwidgets import (
    FluentWindow, NavigationItemPosition, NavigationAvatarWidget,
    PushButton, PrimaryPushButton, ComboBox, SpinBox,
    CheckBox, ProgressBar, CardWidget, BodyLabel,
    CaptionLabel, StrongBodyLabel, SubtitleLabel,
    InfoBar, InfoBarPosition, MessageBox, StateToolTip,
    FluentIcon as FIF, TransparentPushButton,
    ListWidget, TableWidget, TextEdit, TabWidget,
    setTheme, Theme, ToolButton
)
from qfluentwidgets.components.widgets.frameless_window import FramelessWindow

from .transcription_view import TranscriptionView
from .task_list_widget import TaskListWidget
from .settings_dialog import SettingsDialog

# Supported file extensions
SUPPORTED_AUDIO_EXTS = {'.mp3', '.wav', '.flac', '.m4a', '.aac', '.ogg', '.wma'}
SUPPORTED_VIDEO_EXTS = {'.mp4', '.mkv', '.avi', '.mov', '.wmv', '.flv', '.webm'}
SUPPORTED_MEDIA_EXTS = SUPPORTED_AUDIO_EXTS | SUPPORTED_VIDEO_EXTS


class ErrorDialog(QDialog):
    """Custom error dialog with copyable error message."""

    def __init__(self, title: str, error_message: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumWidth(500)
        self.setMinimumHeight(200)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(16)

        # Title
        title_label = SubtitleLabel(f"❌ {title}")
        layout.addWidget(title_label)

        # Error message (selectable/copyable)
        self.error_text = TextEdit()
        self.error_text.setPlainText(error_message)
        self.error_text.setReadOnly(True)
        self.error_text.setMinimumHeight(100)
        layout.addWidget(self.error_text)

        # Buttons
        btn_layout = QHBoxLayout()
        btn_layout.addStretch()

        copy_btn = PushButton(FIF.COPY, "Copy Error")
        copy_btn.clicked.connect(self._copy_error)
        btn_layout.addWidget(copy_btn)

        close_btn = PrimaryPushButton("Close")
        close_btn.clicked.connect(self.accept)
        btn_layout.addWidget(close_btn)

        layout.addLayout(btn_layout)

    def _copy_error(self):
        """Copy error message to clipboard."""
        clipboard = QApplication.clipboard()
        clipboard.setText(self.error_text.toPlainText())

        # Show brief notification
        InfoBar.success(
            title="Copied",
            content="Error message copied to clipboard",
            parent=self.parent(),
            position=InfoBarPosition.TOP,
            duration=2000
        )


def show_error_dialog(parent, title: str, error_message: str):
    """Show error dialog with copyable error message."""
    dialog = ErrorDialog(title, error_message, parent)
    dialog.exec()


class MainWindow(FluentWindow):
    """
    Main application window with Fluent Design.
    """

    def __init__(self, app_controller):
        super().__init__()
        self.controller = app_controller
        self.settings = QSettings("ASR-Dashboard", "ASR-Dashboard")
        self.current_file = None
        self.current_folder = None  # For batch processing
        self.batch_files: List[str] = []  # List of files to process
        self.batch_mode = False  # Whether we're in batch mode
        self.current_batch_index = 0  # Current file being processed
        self.state_tooltip = None
        self.current_file = None
        self.state_tooltip = None

        self.setWindowTitle("ASR Dashboard")
        self.setMinimumSize(1200, 800)

        self._setup_ui()
        self._setup_navigation()
        self._connect_signals()
        self._load_settings()

    def _close_state_tooltip_safely(self):
        """Safely close state tooltip after a delay."""
        if self.state_tooltip:
            try:
                # Check if the C++ object still exists
                self.state_tooltip.isVisible()
                # If we get here, object is valid - close it
                from PyQt6.QtCore import QTimer
                QTimer.singleShot(2000, self._do_close_tooltip)
            except RuntimeError:
                # C++ object already deleted
                self.state_tooltip = None

    def _do_close_tooltip(self):
        """Actually close the tooltip (called by timer)."""
        if self.state_tooltip:
            try:
                self.state_tooltip.close()
            except RuntimeError:
                # Already deleted
                pass
            finally:
                self.state_tooltip = None

    def _setup_ui(self):
        """Setup main UI layout."""
        # Home page - Main transcription interface
        self.home_widget = QWidget()
        self.home_widget.setObjectName("homeWidget")
        self._setup_home_page()

        # Results page - Transcription results view
        self.results_widget = QWidget()
        self.results_widget.setObjectName("resultsWidget")
        self._setup_results_page()

        # History page - Task history
        self.history_widget = QWidget()
        self.history_widget.setObjectName("historyWidget")
        self._setup_history_page()

        # Settings page
        self.settings_widget = QWidget()
        self.settings_widget.setObjectName("settingsWidget")
        self._setup_settings_page()

        # Add pages to stacked widget
        self.addSubInterface(self.home_widget, FIF.HOME, "Home")
        self.addSubInterface(self.results_widget, FIF.DOCUMENT, "Results")
        self.addSubInterface(self.history_widget, FIF.HISTORY, "History")
        self.addSubInterface(
            self.settings_widget, FIF.SETTING, "Settings",
            position=NavigationItemPosition.BOTTOM
        )

    def _setup_navigation(self):
        """Setup navigation panel."""
        self.navigationInterface.setExpandWidth(200)

    def _setup_home_page(self):
        """Setup home page with file selection and model options."""
        layout = QVBoxLayout(self.home_widget)
        layout.setContentsMargins(36, 20, 36, 20)
        layout.setSpacing(20)

        # Title
        title = SubtitleLabel("语音识别 / Speech Recognition")
        title.setObjectName("pageTitle")
        layout.addWidget(title)

        # Main content area
        content_layout = QHBoxLayout()
        content_layout.setSpacing(20)

        # Left side - Controls
        left_card = CardWidget()
        left_layout = QVBoxLayout(left_card)
        left_layout.setContentsMargins(20, 20, 20, 20)
        left_layout.setSpacing(16)

        # File Selection Section
        file_section_label = StrongBodyLabel("输入文件 / Input")
        left_layout.addWidget(file_section_label)

        file_card = CardWidget()
        file_card_layout = QVBoxLayout(file_card)
        file_card_layout.setContentsMargins(16, 16, 16, 16)

        self.file_path_label = BodyLabel("未选择文件 / No file selected")
        self.file_path_label.setWordWrap(True)
        file_card_layout.addWidget(self.file_path_label)

        self.file_info_label = CaptionLabel("")
        file_card_layout.addWidget(self.file_info_label)

        file_btn_layout = QHBoxLayout()
        self.browse_btn = PushButton(FIF.DOCUMENT, "选择文件")
        self.browse_btn.clicked.connect(self._on_browse)
        file_btn_layout.addWidget(self.browse_btn)

        self.browse_folder_btn = PushButton(FIF.FOLDER, "选择文件夹")
        self.browse_folder_btn.clicked.connect(self._on_browse_folder)
        file_btn_layout.addWidget(self.browse_folder_btn)

        file_btn_layout.addStretch()
        file_card_layout.addLayout(file_btn_layout)

        left_layout.addWidget(file_card)

        # Model Selection Section
        model_section_label = StrongBodyLabel("识别模型 / ASR Model")
        left_layout.addWidget(model_section_label)

        model_card = CardWidget()
        model_card_layout = QVBoxLayout(model_card)
        model_card_layout.setContentsMargins(16, 16, 16, 16)
        model_card_layout.setSpacing(12)

        # Model combo
        model_row = QHBoxLayout()
        model_row.addWidget(BodyLabel("模型:"))
        self.model_combo = ComboBox()
        self.model_combo.addItems([
            "WhisperX (large-v3)",
            "WhisperX (medium)",
            "WhisperX (small)",
            "Whisper (large-v3) - ROCm/PyTorch",
            "Whisper (medium) - ROCm/PyTorch",
            "Whisper (small) - ROCm/PyTorch",
            "Transformers Whisper (medium) - AMD GPU优化",
            "Transformers Whisper (base) - AMD GPU优化",
            "FunASR (Paraformer) - 中文优化",
            "SenseVoice (Small) - 多语言",
            "OpenAI Whisper API",
            "Groq Whisper API",
            "Azure Whisper API",
        ])
        self.model_combo.setCurrentIndex(0)
        self.model_combo.setMinimumWidth(200)
        self.model_combo.setMinimumHeight(33)
        model_row.addWidget(self.model_combo, 1)
        model_card_layout.addLayout(model_row)

        # Language combo
        lang_row = QHBoxLayout()
        lang_row.addWidget(BodyLabel("语言:"))
        self.language_combo = ComboBox()
        self.language_combo.addItems([
            "自动检测 / Auto",
            "中文 (zh)",
            "英文 (en)",
            "日文 (ja)",
            "韩文 (ko)",
        ])
        self.language_combo.setMinimumWidth(200)
        self.language_combo.setMinimumHeight(33)
        lang_row.addWidget(self.language_combo, 1)
        model_card_layout.addLayout(lang_row)

        left_layout.addWidget(model_card)

        # Processing Options Section
        options_section_label = StrongBodyLabel("处理选项 / Options")
        left_layout.addWidget(options_section_label)

        options_card = CardWidget()
        options_card_layout = QVBoxLayout(options_card)
        options_card_layout.setContentsMargins(16, 16, 16, 16)
        options_card_layout.setSpacing(12)

        self.diarization_check = CheckBox("启用说话人分离 / Speaker Diarization")
        options_card_layout.addWidget(self.diarization_check)

        # Diarization backend
        diar_row = QHBoxLayout()
        diar_row.addWidget(BodyLabel("分离后端:"))
        self.diarization_backend_combo = ComboBox()
        self.diarization_backend_combo.addItems([
            "自动选择 / Auto",
            "Transformers ECAPA (推荐)",
            "Resemblyzer (轻量)",
            "SpeechBrain (旧版PyTorch)",
            "Pyannote (旧版+HF Token)",
            "Simple (MFCC+聚类)",
        ])
        self.diarization_backend_combo.setMinimumWidth(200)
        self.diarization_backend_combo.setMinimumHeight(33)
        diar_row.addWidget(self.diarization_backend_combo, 1)
        options_card_layout.addLayout(diar_row)

        # Number of speakers
        speakers_row = QHBoxLayout()
        speakers_row.addWidget(BodyLabel("说话人数:"))
        self.speakers_spin = SpinBox()
        self.speakers_spin.setRange(0, 20)
        self.speakers_spin.setValue(0)
        self.speakers_spin.setMinimumWidth(120)
        speakers_row.addWidget(self.speakers_spin)
        speakers_row.addWidget(CaptionLabel("(0 = 自动检测)"))
        speakers_row.addStretch()
        options_card_layout.addLayout(speakers_row)

        self.vocal_separation_check = CheckBox("分离人声 (去除背景音乐)")
        options_card_layout.addWidget(self.vocal_separation_check)

        self.long_audio_check = CheckBox("长音频模式 (自动分段)")
        self.long_audio_check.setChecked(True)
        options_card_layout.addWidget(self.long_audio_check)

        self.merge_text_check = CheckBox("合并为连贯文本 (智能分句)")
        self.merge_text_check.setChecked(True)
        self.merge_text_check.setToolTip("将分段输出合并成语义通顺的句子和段落")
        options_card_layout.addWidget(self.merge_text_check)

        self.streaming_output_check = CheckBox("实时流式输出 (边识别边写入文件)")
        self.streaming_output_check.setToolTip("识别过程中实时将结果写入文件，防止程序崩溃时丢失数据")
        options_card_layout.addWidget(self.streaming_output_check)

        left_layout.addWidget(options_card)

        left_layout.addStretch()

        # Action Buttons
        action_layout = QHBoxLayout()
        action_layout.setSpacing(12)

        self.start_btn = PrimaryPushButton(FIF.PLAY, "开始转录")
        self.start_btn.setMinimumHeight(44)
        self.start_btn.clicked.connect(self._on_start_transcription)
        action_layout.addWidget(self.start_btn, 2)

        self.cancel_btn = PushButton(FIF.CANCEL, "取消")
        self.cancel_btn.setMinimumHeight(44)
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self._on_cancel)
        action_layout.addWidget(self.cancel_btn, 1)

        left_layout.addLayout(action_layout)

        # Progress Section
        self.progress_bar = ProgressBar()
        self.progress_bar.setValue(0)
        left_layout.addWidget(self.progress_bar)

        self.progress_label = CaptionLabel("")
        left_layout.addWidget(self.progress_label)

        content_layout.addWidget(left_card, 1)

        # Right side - Quick preview / drop zone
        right_card = CardWidget()
        right_layout = QVBoxLayout(right_card)
        right_layout.setContentsMargins(20, 20, 20, 20)
        right_layout.setSpacing(16)

        preview_title = StrongBodyLabel("快速开始 / Quick Start")
        right_layout.addWidget(preview_title)

        # Drop zone placeholder
        drop_zone = CardWidget()
        drop_zone_layout = QVBoxLayout(drop_zone)
        drop_zone_layout.setContentsMargins(40, 60, 40, 60)
        drop_zone_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        drop_icon = SubtitleLabel("🎙️")
        drop_icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        drop_zone_layout.addWidget(drop_icon)

        drop_text = BodyLabel("拖放音视频文件到此处\n或点击左侧按钮选择文件/文件夹")
        drop_text.setAlignment(Qt.AlignmentFlag.AlignCenter)
        drop_zone_layout.addWidget(drop_text)

        right_layout.addWidget(drop_zone, 1)

        # Supported formats info
        formats_label = CaptionLabel(
            "支持格式: MP3, WAV, FLAC, M4A, AAC, OGG, MP4, MKV, AVI, MOV, WebM"
        )
        formats_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        right_layout.addWidget(formats_label)

        # GPU Status
        self.gpu_label = CaptionLabel("")
        self.gpu_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        right_layout.addWidget(self.gpu_label)
        self._update_gpu_status()

        content_layout.addWidget(right_card, 1)

        layout.addLayout(content_layout, 1)

    def _setup_results_page(self):
        """Setup results page."""
        layout = QVBoxLayout(self.results_widget)
        layout.setContentsMargins(36, 20, 36, 20)
        layout.setSpacing(20)

        title = SubtitleLabel("转录结果 / Results")
        layout.addWidget(title)

        # Results card
        results_card = CardWidget()
        results_layout = QVBoxLayout(results_card)
        results_layout.setContentsMargins(0, 0, 0, 0)

        self.transcription_view = TranscriptionView()
        results_layout.addWidget(self.transcription_view)

        layout.addWidget(results_card, 1)

        # Export buttons
        export_layout = QHBoxLayout()
        export_layout.addStretch()

        self.export_txt_btn = PushButton(FIF.DOCUMENT, "导出 TXT")
        self.export_txt_btn.clicked.connect(lambda: self._on_export("txt"))
        export_layout.addWidget(self.export_txt_btn)

        self.export_srt_btn = PushButton(FIF.DOCUMENT, "导出 SRT")
        self.export_srt_btn.clicked.connect(lambda: self._on_export("srt"))
        export_layout.addWidget(self.export_srt_btn)

        self.export_json_btn = PushButton(FIF.DOCUMENT, "导出 JSON")
        self.export_json_btn.clicked.connect(lambda: self._on_export("json"))
        export_layout.addWidget(self.export_json_btn)

        layout.addLayout(export_layout)

    def _setup_history_page(self):
        """Setup history page."""
        layout = QVBoxLayout(self.history_widget)
        layout.setContentsMargins(36, 20, 36, 20)
        layout.setSpacing(20)

        title = SubtitleLabel("任务历史 / History")
        layout.addWidget(title)

        # History card
        history_card = CardWidget()
        history_layout = QVBoxLayout(history_card)
        history_layout.setContentsMargins(16, 16, 16, 16)

        self.task_list = TaskListWidget()
        history_layout.addWidget(self.task_list)

        layout.addWidget(history_card, 1)

        # Clear button
        clear_layout = QHBoxLayout()
        clear_layout.addStretch()
        clear_btn = PushButton(FIF.DELETE, "清除历史")
        clear_btn.clicked.connect(self.task_list.clear_all)
        clear_layout.addWidget(clear_btn)
        layout.addLayout(clear_layout)

    def _setup_settings_page(self):
        """Setup settings page."""
        layout = QVBoxLayout(self.settings_widget)
        layout.setContentsMargins(36, 20, 36, 20)
        layout.setSpacing(20)

        title = SubtitleLabel("设置 / Settings")
        layout.addWidget(title)

        # Tab widget for settings categories
        self.settings_tabs = TabWidget()
        layout.addWidget(self.settings_tabs, 1)

        # Setup individual tabs
        self._setup_general_settings_tab()
        self._setup_model_settings_tab()
        self._setup_api_settings_tab()
        self._setup_audio_settings_tab()

        # Save button
        save_layout = QHBoxLayout()
        save_layout.addStretch()

        reset_btn = PushButton(FIF.SYNC, "重置默认")
        reset_btn.clicked.connect(self._reset_settings)
        save_layout.addWidget(reset_btn)

        self.save_settings_btn = PrimaryPushButton(FIF.SAVE, "保存设置")
        self.save_settings_btn.clicked.connect(self._save_all_settings)
        save_layout.addWidget(self.save_settings_btn)

        layout.addLayout(save_layout)

        # Load settings
        self._load_all_settings()

    def _setup_general_settings_tab(self):
        """Setup general settings tab."""
        general_tab = QWidget()
        general_layout = QVBoxLayout(general_tab)
        general_layout.setContentsMargins(20, 20, 20, 20)
        general_layout.setSpacing(16)

        # Output Settings Card
        output_card = CardWidget()
        output_layout = QVBoxLayout(output_card)
        output_layout.setContentsMargins(16, 16, 16, 16)
        output_layout.setSpacing(12)

        output_title = StrongBodyLabel("输出设置 / Output Settings")
        output_layout.addWidget(output_title)

        # Output directory
        output_row = QHBoxLayout()
        output_row.addWidget(BodyLabel("输出目录:"))
        self.output_dir_edit = TextEdit()
        self.output_dir_edit.setMaximumHeight(32)
        self.output_dir_edit.setPlaceholderText("默认: output 文件夹")
        output_row.addWidget(self.output_dir_edit, 1)
        output_browse_btn = PushButton(FIF.FOLDER, "浏览")
        output_browse_btn.clicked.connect(self._browse_output_dir)
        output_row.addWidget(output_browse_btn)
        output_layout.addLayout(output_row)

        # Auto save checkbox
        self.auto_save_check = CheckBox("完成后自动保存转录结果")
        output_layout.addWidget(self.auto_save_check)

        # Default format
        format_row = QHBoxLayout()
        format_row.addWidget(BodyLabel("默认导出格式:"))
        self.default_format_combo = ComboBox()
        self.default_format_combo.addItems(["SRT (.srt)", "TXT (.txt)", "VTT (.vtt)", "JSON (.json)"])
        self.default_format_combo.setMinimumWidth(150)
        format_row.addWidget(self.default_format_combo)
        format_row.addStretch()
        output_layout.addLayout(format_row)

        # Include speakers
        self.include_speakers_check = CheckBox("在文本输出中包含说话人标签")
        self.include_speakers_check.setChecked(True)
        output_layout.addWidget(self.include_speakers_check)

        general_layout.addWidget(output_card)

        # Temp Files Card
        temp_card = CardWidget()
        temp_layout = QVBoxLayout(temp_card)
        temp_layout.setContentsMargins(16, 16, 16, 16)
        temp_layout.setSpacing(12)

        temp_title = StrongBodyLabel("临时文件 / Temporary Files")
        temp_layout.addWidget(temp_title)

        temp_row = QHBoxLayout()
        temp_row.addWidget(BodyLabel("临时目录:"))
        self.temp_dir_edit = TextEdit()
        self.temp_dir_edit.setMaximumHeight(32)
        self.temp_dir_edit.setPlaceholderText("默认: 系统临时目录")
        temp_row.addWidget(self.temp_dir_edit, 1)
        temp_browse_btn = PushButton(FIF.FOLDER, "浏览")
        temp_browse_btn.clicked.connect(self._browse_temp_dir)
        temp_row.addWidget(temp_browse_btn)
        temp_layout.addLayout(temp_row)

        self.cleanup_temp_check = CheckBox("转录完成后清理临时文件")
        self.cleanup_temp_check.setChecked(True)
        temp_layout.addWidget(self.cleanup_temp_check)

        general_layout.addWidget(temp_card)

        # Theme Card
        theme_card = CardWidget()
        theme_layout = QVBoxLayout(theme_card)
        theme_layout.setContentsMargins(16, 16, 16, 16)
        theme_layout.setSpacing(12)

        theme_title = StrongBodyLabel("外观 / Appearance")
        theme_layout.addWidget(theme_title)

        theme_row = QHBoxLayout()
        theme_row.addWidget(BodyLabel("主题:"))
        self.theme_combo = ComboBox()
        self.theme_combo.addItems(["跟随系统 / System", "浅色 / Light", "深色 / Dark"])
        self.theme_combo.setMinimumWidth(150)
        self.theme_combo.currentIndexChanged.connect(self._on_theme_changed)
        theme_row.addWidget(self.theme_combo)
        theme_row.addStretch()
        theme_layout.addLayout(theme_row)

        general_layout.addWidget(theme_card)

        general_layout.addStretch()
        self.settings_tabs.addTab(general_tab, "通用")

    def _setup_model_settings_tab(self):
        """Setup model settings tab."""
        model_tab = QWidget()
        model_layout = QVBoxLayout(model_tab)
        model_layout.setContentsMargins(20, 20, 20, 20)
        model_layout.setSpacing(16)

        # Device Card
        device_card = CardWidget()
        device_layout = QVBoxLayout(device_card)
        device_layout.setContentsMargins(16, 16, 16, 16)
        device_layout.setSpacing(12)

        device_title = StrongBodyLabel("计算设备 / Compute Device")
        device_layout.addWidget(device_title)

        device_row = QHBoxLayout()
        device_row.addWidget(BodyLabel("设备:"))
        self.device_combo = ComboBox()
        self.device_combo.setMinimumWidth(280)

        # Load available devices dynamically
        self._refresh_device_list()

        device_row.addWidget(self.device_combo)

        # Refresh button
        refresh_btn = TransparentPushButton(FIF.SYNC, "")
        refresh_btn.setToolTip("刷新设备列表")
        refresh_btn.clicked.connect(self._refresh_device_list)
        device_row.addWidget(refresh_btn)

        device_row.addStretch()
        device_layout.addLayout(device_row)

        precision_row = QHBoxLayout()
        precision_row.addWidget(BodyLabel("计算精度:"))
        self.precision_combo = ComboBox()
        self.precision_combo.addItems(["自动 / Auto", "float16 (快速)", "float32 (精确)", "int8 (最快)"])
        self.precision_combo.setMinimumWidth(180)
        precision_row.addWidget(self.precision_combo)
        precision_row.addStretch()
        device_layout.addLayout(precision_row)

        batch_row = QHBoxLayout()
        batch_row.addWidget(BodyLabel("批量大小:"))
        self.batch_size_spin = SpinBox()
        self.batch_size_spin.setRange(1, 64)
        self.batch_size_spin.setValue(16)
        self.batch_size_spin.setMinimumWidth(100)
        batch_row.addWidget(self.batch_size_spin)
        batch_row.addWidget(CaptionLabel("(越大越快，但需要更多显存)"))
        batch_row.addStretch()
        device_layout.addLayout(batch_row)

        # GPU Memory Fraction (to prevent system freeze)
        mem_row = QHBoxLayout()
        mem_row.addWidget(BodyLabel("显存限制:"))
        self.gpu_memory_spin = SpinBox()
        self.gpu_memory_spin.setRange(10, 100)
        self.gpu_memory_spin.setValue(90)
        self.gpu_memory_spin.setSuffix("%")
        self.gpu_memory_spin.setMinimumWidth(100)
        mem_row.addWidget(self.gpu_memory_spin)
        mem_row.addWidget(CaptionLabel("(限制GPU显存使用，防止系统卡死)"))
        mem_row.addStretch()
        device_layout.addLayout(mem_row)

        model_layout.addWidget(device_card)

        # Whisper Settings Card
        whisper_card = CardWidget()
        whisper_layout = QVBoxLayout(whisper_card)
        whisper_layout.setContentsMargins(16, 16, 16, 16)
        whisper_layout.setSpacing(12)

        whisper_title = StrongBodyLabel("Whisper 设置")
        whisper_layout.addWidget(whisper_title)

        beam_row = QHBoxLayout()
        beam_row.addWidget(BodyLabel("Beam Size:"))
        self.beam_size_spin = SpinBox()
        self.beam_size_spin.setRange(1, 10)
        self.beam_size_spin.setValue(5)
        self.beam_size_spin.setMinimumWidth(100)
        beam_row.addWidget(self.beam_size_spin)
        beam_row.addWidget(CaptionLabel("(越大质量越好，但速度越慢)"))
        beam_row.addStretch()
        whisper_layout.addLayout(beam_row)

        self.word_timestamps_check = CheckBox("启用词级时间戳")
        self.word_timestamps_check.setChecked(True)
        whisper_layout.addWidget(self.word_timestamps_check)

        self.vad_filter_check = CheckBox("启用 VAD 过滤 (静音检测)")
        self.vad_filter_check.setChecked(True)
        whisper_layout.addWidget(self.vad_filter_check)

        model_layout.addWidget(whisper_card)

        # Model Cache Card
        cache_card = CardWidget()
        cache_layout = QVBoxLayout(cache_card)
        cache_layout.setContentsMargins(16, 16, 16, 16)
        cache_layout.setSpacing(12)

        cache_title = StrongBodyLabel("模型缓存 / Model Cache")
        cache_layout.addWidget(cache_title)

        cache_row = QHBoxLayout()
        cache_row.addWidget(BodyLabel("缓存目录:"))
        self.cache_dir_edit = TextEdit()
        self.cache_dir_edit.setMaximumHeight(32)
        self.cache_dir_edit.setPlaceholderText("默认: ~/.cache/huggingface")
        cache_row.addWidget(self.cache_dir_edit, 1)
        cache_browse_btn = PushButton(FIF.FOLDER, "浏览")
        cache_browse_btn.clicked.connect(self._browse_cache_dir)
        cache_row.addWidget(cache_browse_btn)
        cache_layout.addLayout(cache_row)

        model_layout.addWidget(cache_card)

        model_layout.addStretch()
        self.settings_tabs.addTab(model_tab, "模型")

    def _setup_api_settings_tab(self):
        """Setup API keys settings tab."""
        api_tab = QWidget()
        api_layout = QVBoxLayout(api_tab)
        api_layout.setContentsMargins(20, 20, 20, 20)
        api_layout.setSpacing(16)

        # OpenAI Card
        openai_card = CardWidget()
        openai_layout = QVBoxLayout(openai_card)
        openai_layout.setContentsMargins(16, 16, 16, 16)
        openai_layout.setSpacing(12)

        openai_title = StrongBodyLabel("OpenAI API")
        openai_layout.addWidget(openai_title)

        openai_key_row = QHBoxLayout()
        openai_key_row.addWidget(BodyLabel("API Key:"))
        self.openai_key_edit = TextEdit()
        self.openai_key_edit.setMaximumHeight(32)
        self.openai_key_edit.setPlaceholderText("sk-...")
        openai_key_row.addWidget(self.openai_key_edit, 1)
        openai_layout.addLayout(openai_key_row)

        openai_url_row = QHBoxLayout()
        openai_url_row.addWidget(BodyLabel("Base URL:"))
        self.openai_base_url_edit = TextEdit()
        self.openai_base_url_edit.setMaximumHeight(32)
        self.openai_base_url_edit.setPlaceholderText("可选: 自定义端点 (兼容 OpenAI API)")
        openai_url_row.addWidget(self.openai_base_url_edit, 1)
        openai_layout.addLayout(openai_url_row)

        api_layout.addWidget(openai_card)

        # Groq Card
        groq_card = CardWidget()
        groq_layout = QVBoxLayout(groq_card)
        groq_layout.setContentsMargins(16, 16, 16, 16)
        groq_layout.setSpacing(12)

        groq_title = StrongBodyLabel("Groq API (超快推理)")
        groq_layout.addWidget(groq_title)

        groq_key_row = QHBoxLayout()
        groq_key_row.addWidget(BodyLabel("API Key:"))
        self.groq_key_edit = TextEdit()
        self.groq_key_edit.setMaximumHeight(32)
        self.groq_key_edit.setPlaceholderText("gsk_...")
        groq_key_row.addWidget(self.groq_key_edit, 1)
        groq_layout.addLayout(groq_key_row)

        api_layout.addWidget(groq_card)

        # Azure Card
        azure_card = CardWidget()
        azure_layout = QVBoxLayout(azure_card)
        azure_layout.setContentsMargins(16, 16, 16, 16)
        azure_layout.setSpacing(12)

        azure_title = StrongBodyLabel("Azure OpenAI")
        azure_layout.addWidget(azure_title)

        azure_key_row = QHBoxLayout()
        azure_key_row.addWidget(BodyLabel("API Key:"))
        self.azure_key_edit = TextEdit()
        self.azure_key_edit.setMaximumHeight(32)
        self.azure_key_edit.setPlaceholderText("Azure API Key")
        azure_key_row.addWidget(self.azure_key_edit, 1)
        azure_layout.addLayout(azure_key_row)

        azure_endpoint_row = QHBoxLayout()
        azure_endpoint_row.addWidget(BodyLabel("Endpoint:"))
        self.azure_endpoint_edit = TextEdit()
        self.azure_endpoint_edit.setMaximumHeight(32)
        self.azure_endpoint_edit.setPlaceholderText("https://your-resource.openai.azure.com")
        azure_endpoint_row.addWidget(self.azure_endpoint_edit, 1)
        azure_layout.addLayout(azure_endpoint_row)

        azure_deploy_row = QHBoxLayout()
        azure_deploy_row.addWidget(BodyLabel("部署名称:"))
        self.azure_deployment_edit = TextEdit()
        self.azure_deployment_edit.setMaximumHeight(32)
        self.azure_deployment_edit.setPlaceholderText("whisper")
        azure_deploy_row.addWidget(self.azure_deployment_edit, 1)
        azure_layout.addLayout(azure_deploy_row)

        api_layout.addWidget(azure_card)

        # HuggingFace Card
        hf_card = CardWidget()
        hf_layout = QVBoxLayout(hf_card)
        hf_layout.setContentsMargins(16, 16, 16, 16)
        hf_layout.setSpacing(12)

        hf_title = StrongBodyLabel("Hugging Face Token")
        hf_layout.addWidget(hf_title)

        hf_key_row = QHBoxLayout()
        hf_key_row.addWidget(BodyLabel("Token:"))
        self.hf_token_edit = TextEdit()
        self.hf_token_edit.setMaximumHeight(32)
        self.hf_token_edit.setPlaceholderText("hf_...")
        hf_key_row.addWidget(self.hf_token_edit, 1)
        hf_layout.addLayout(hf_key_row)

        hf_note = CaptionLabel("用于 Pyannote 说话人分离后端")
        hf_layout.addWidget(hf_note)

        api_layout.addWidget(hf_card)

        api_layout.addStretch()
        self.settings_tabs.addTab(api_tab, "API 密钥")

    def _setup_audio_settings_tab(self):
        """Setup audio processing settings tab."""
        audio_tab = QWidget()
        audio_layout = QVBoxLayout(audio_tab)
        audio_layout.setContentsMargins(20, 20, 20, 20)
        audio_layout.setSpacing(16)

        # Audio Processing Card
        audio_card = CardWidget()
        audio_card_layout = QVBoxLayout(audio_card)
        audio_card_layout.setContentsMargins(16, 16, 16, 16)
        audio_card_layout.setSpacing(12)

        audio_title = StrongBodyLabel("音频处理 / Audio Processing")
        audio_card_layout.addWidget(audio_title)

        sample_row = QHBoxLayout()
        sample_row.addWidget(BodyLabel("采样率:"))
        self.sample_rate_combo = ComboBox()
        self.sample_rate_combo.addItems(["16000 Hz (推荐)", "22050 Hz", "44100 Hz", "48000 Hz"])
        self.sample_rate_combo.setMinimumWidth(150)
        sample_row.addWidget(self.sample_rate_combo)
        sample_row.addStretch()
        audio_card_layout.addLayout(sample_row)

        self.mono_check = CheckBox("转换为单声道 (推荐)")
        self.mono_check.setChecked(True)
        audio_card_layout.addWidget(self.mono_check)

        audio_layout.addWidget(audio_card)

        # Segmentation Card
        seg_card = CardWidget()
        seg_layout = QVBoxLayout(seg_card)
        seg_layout.setContentsMargins(16, 16, 16, 16)
        seg_layout.setSpacing(12)

        seg_title = StrongBodyLabel("长音频分段 / Segmentation")
        seg_layout.addWidget(seg_title)

        strategy_row = QHBoxLayout()
        strategy_row.addWidget(BodyLabel("分段策略:"))
        self.seg_strategy_combo = ComboBox()
        self.seg_strategy_combo.addItems(["混合 / Hybrid (推荐)", "VAD (语音检测)", "固定时长 / Duration"])
        self.seg_strategy_combo.setMinimumWidth(180)
        strategy_row.addWidget(self.seg_strategy_combo)
        strategy_row.addStretch()
        seg_layout.addLayout(strategy_row)

        target_row = QHBoxLayout()
        target_row.addWidget(BodyLabel("目标分段时长 (秒):"))
        self.target_duration_spin = SpinBox()
        self.target_duration_spin.setRange(10, 120)
        self.target_duration_spin.setValue(30)
        self.target_duration_spin.setMinimumWidth(100)
        target_row.addWidget(self.target_duration_spin)
        target_row.addStretch()
        seg_layout.addLayout(target_row)

        min_row = QHBoxLayout()
        min_row.addWidget(BodyLabel("最小分段时长 (秒):"))
        self.min_segment_spin = SpinBox()
        self.min_segment_spin.setRange(1, 30)
        self.min_segment_spin.setValue(5)
        self.min_segment_spin.setMinimumWidth(100)
        min_row.addWidget(self.min_segment_spin)
        min_row.addStretch()
        seg_layout.addLayout(min_row)

        max_row = QHBoxLayout()
        max_row.addWidget(BodyLabel("最大分段时长 (秒):"))
        self.max_segment_spin = SpinBox()
        self.max_segment_spin.setRange(30, 300)
        self.max_segment_spin.setValue(60)
        self.max_segment_spin.setMinimumWidth(100)
        max_row.addWidget(self.max_segment_spin)
        max_row.addStretch()
        seg_layout.addLayout(max_row)

        audio_layout.addWidget(seg_card)

        # Diarization Card
        diar_card = CardWidget()
        diar_layout = QVBoxLayout(diar_card)
        diar_layout.setContentsMargins(16, 16, 16, 16)
        diar_layout.setSpacing(12)

        diar_title = StrongBodyLabel("说话人分离 / Diarization")
        diar_layout.addWidget(diar_title)

        diar_backend_row = QHBoxLayout()
        diar_backend_row.addWidget(BodyLabel("默认后端:"))
        self.diar_default_backend_combo = ComboBox()
        self.diar_default_backend_combo.addItems([
            "自动选择 / Auto",
            "Transformers ECAPA (推荐)",
            "Resemblyzer (轻量)",
            "SpeechBrain (旧版PyTorch)",
            "Pyannote (旧版+HF Token)",
            "Simple (MFCC+聚类)"
        ])
        self.diar_default_backend_combo.setMinimumWidth(180)
        diar_backend_row.addWidget(self.diar_default_backend_combo)
        diar_backend_row.addStretch()
        diar_layout.addLayout(diar_backend_row)

        max_speakers_row = QHBoxLayout()
        max_speakers_row.addWidget(BodyLabel("最大说话人数:"))
        self.max_speakers_spin = SpinBox()
        self.max_speakers_spin.setRange(2, 20)
        self.max_speakers_spin.setValue(10)
        self.max_speakers_spin.setMinimumWidth(100)
        max_speakers_row.addWidget(self.max_speakers_spin)
        max_speakers_row.addStretch()
        diar_layout.addLayout(max_speakers_row)

        audio_layout.addWidget(diar_card)

        audio_layout.addStretch()
        self.settings_tabs.addTab(audio_tab, "音频处理")

    def _refresh_device_list(self):
        """Refresh the list of available devices."""
        from src.ui.settings_dialog import get_available_devices

        # Save current selection
        current_value = None
        if hasattr(self, '_device_map'):
            current_value = self._device_map.get(self.device_combo.currentText())

        # Reload devices
        self._device_list = get_available_devices()
        self._device_map = {d["display"]: d["value"] for d in self._device_list}
        self._device_value_map = {d["value"]: d["display"] for d in self._device_list}

        # Update combo box
        self.device_combo.clear()
        self.device_combo.addItems([d["display"] for d in self._device_list])

        # Try to restore previous selection
        if current_value:
            for display, value in self._device_map.items():
                if value == current_value:
                    idx = self.device_combo.findText(display)
                    if idx >= 0:
                        self.device_combo.setCurrentIndex(idx)
                    break

    def _get_selected_device(self) -> str:
        """
        Get the currently selected device value.

        Returns:
            Device string like "cuda:0", "cuda:1", "xpu:0", "cpu", etc.
        """
        current_display = self.device_combo.currentText()
        return self._device_map.get(current_display, "cpu")

    def _browse_output_dir(self):
        """Browse for output directory."""
        dir_path = QFileDialog.getExistingDirectory(self, "选择输出目录")
        if dir_path:
            self.output_dir_edit.setPlainText(dir_path)

    def _browse_temp_dir(self):
        """Browse for temp directory."""
        dir_path = QFileDialog.getExistingDirectory(self, "选择临时目录")
        if dir_path:
            self.temp_dir_edit.setPlainText(dir_path)

    def _browse_cache_dir(self):
        """Browse for cache directory."""
        dir_path = QFileDialog.getExistingDirectory(self, "选择缓存目录")
        if dir_path:
            self.cache_dir_edit.setPlainText(dir_path)

    def _on_theme_changed(self, index: int):
        """Handle theme change."""
        theme_map = {
            0: Theme.AUTO,
            1: Theme.LIGHT,
            2: Theme.DARK
        }
        setTheme(theme_map.get(index, Theme.AUTO))

    def _load_all_settings(self):
        """Load all settings from config."""
        try:
            from src.utils.config import ConfigManager
            config = ConfigManager().config

            # General settings
            self.output_dir_edit.setPlainText(config.output.output_dir)
            self.auto_save_check.setChecked(config.output.auto_save)
            self.include_speakers_check.setChecked(config.output.include_speakers)

            format_map = {"srt": 0, "txt": 1, "vtt": 2, "json": 3}
            self.default_format_combo.setCurrentIndex(format_map.get(config.output.default_format, 0))

            self.temp_dir_edit.setPlainText(config.app.temp_dir)
            self.cleanup_temp_check.setChecked(config.app.cleanup_temp)

            theme_map = {"system": 0, "light": 1, "dark": 2}
            self.theme_combo.setCurrentIndex(theme_map.get(config.app.theme, 0))

            # Model settings - Use dynamic device mapping
            device_value = config.models.whisper.device
            if hasattr(self, '_device_value_map') and device_value in self._device_value_map:
                display = self._device_value_map[device_value]
                idx = self.device_combo.findText(display)
                if idx >= 0:
                    self.device_combo.setCurrentIndex(idx)
            else:
                # Fallback: try to find by partial match
                for i, item in enumerate(self._device_list):
                    if item["value"] == device_value or device_value in item["value"]:
                        self.device_combo.setCurrentIndex(i)
                        break

            compute_map = {"auto": 0, "float16": 1, "float32": 2, "int8": 3}
            self.precision_combo.setCurrentIndex(compute_map.get(config.models.whisper.compute_type, 0))

            self.batch_size_spin.setValue(config.models.whisper.batch_size)
            self.beam_size_spin.setValue(config.models.whisper.beam_size)
            self.word_timestamps_check.setChecked(config.models.whisper.word_timestamps)
            self.vad_filter_check.setChecked(config.models.whisper.vad_filter)

            # GPU memory fraction (if available in config)
            if hasattr(config.models, 'funasr') and hasattr(config.models.funasr, 'gpu_memory_fraction'):
                self.gpu_memory_spin.setValue(int(config.models.funasr.gpu_memory_fraction * 100))

            # API settings
            self.openai_key_edit.setPlainText(config.api_keys.openai_api_key)
            self.openai_base_url_edit.setPlainText(config.api_keys.openai_base_url)
            self.groq_key_edit.setPlainText(config.api_keys.groq_api_key)
            self.azure_key_edit.setPlainText(config.api_keys.azure_api_key)
            self.azure_endpoint_edit.setPlainText(config.api_keys.azure_endpoint)
            self.azure_deployment_edit.setPlainText(config.api_keys.azure_deployment_name)
            self.hf_token_edit.setPlainText(config.api_keys.huggingface_token)

            # Audio settings
            sample_map = {16000: 0, 22050: 1, 44100: 2, 48000: 3}
            self.sample_rate_combo.setCurrentIndex(sample_map.get(config.audio.sample_rate, 0))
            self.mono_check.setChecked(config.audio.mono)

            strategy_map = {"hybrid": 0, "vad": 1, "duration": 2}
            self.seg_strategy_combo.setCurrentIndex(strategy_map.get(config.audio.segmentation.strategy, 0))
            self.target_duration_spin.setValue(int(config.audio.segmentation.target_duration))
            self.min_segment_spin.setValue(int(config.audio.segmentation.min_segment_length))
            self.max_segment_spin.setValue(int(config.audio.segmentation.max_segment_length))

            # Diarization settings
            diar_backend_map = {"auto": 0, "transformers_ecapa": 1, "resemblyzer": 2, "speechbrain": 3, "pyannote": 4, "simple": 5}
            self.diar_default_backend_combo.setCurrentIndex(diar_backend_map.get(config.diarization.default_backend, 0))
            self.max_speakers_spin.setValue(config.diarization.max_speakers)

        except Exception as e:
            print(f"Failed to load settings: {e}")

    def _save_all_settings(self):
        """Save all settings to config."""
        try:
            from src.utils.config import ConfigManager
            config_manager = ConfigManager()
            config = config_manager.config

            # General settings
            config.output.output_dir = self.output_dir_edit.toPlainText().strip()
            config.output.auto_save = self.auto_save_check.isChecked()
            config.output.include_speakers = self.include_speakers_check.isChecked()

            format_list = ["srt", "txt", "vtt", "json"]
            config.output.default_format = format_list[self.default_format_combo.currentIndex()]

            config.app.temp_dir = self.temp_dir_edit.toPlainText().strip()
            config.app.cleanup_temp = self.cleanup_temp_check.isChecked()

            theme_list = ["system", "light", "dark"]
            config.app.theme = theme_list[self.theme_combo.currentIndex()]

            # Model settings - Use dynamic device mapping
            config.models.whisper.device = self._get_selected_device()

            compute_list = ["auto", "float16", "float32", "int8"]
            config.models.whisper.compute_type = compute_list[self.precision_combo.currentIndex()]

            config.models.whisper.batch_size = self.batch_size_spin.value()
            config.models.whisper.beam_size = self.beam_size_spin.value()
            config.models.whisper.word_timestamps = self.word_timestamps_check.isChecked()
            config.models.whisper.vad_filter = self.vad_filter_check.isChecked()

            # GPU memory fraction
            if hasattr(config.models, 'funasr'):
                config.models.funasr.gpu_memory_fraction = self.gpu_memory_spin.value() / 100.0

            # API settings
            config.api_keys.openai_api_key = self.openai_key_edit.toPlainText().strip()
            config.api_keys.openai_base_url = self.openai_base_url_edit.toPlainText().strip()
            config.api_keys.groq_api_key = self.groq_key_edit.toPlainText().strip()
            config.api_keys.azure_api_key = self.azure_key_edit.toPlainText().strip()
            config.api_keys.azure_endpoint = self.azure_endpoint_edit.toPlainText().strip()
            config.api_keys.azure_deployment_name = self.azure_deployment_edit.toPlainText().strip()
            config.api_keys.huggingface_token = self.hf_token_edit.toPlainText().strip()

            # Audio settings
            sample_list = [16000, 22050, 44100, 48000]
            config.audio.sample_rate = sample_list[self.sample_rate_combo.currentIndex()]
            config.audio.mono = self.mono_check.isChecked()

            strategy_list = ["hybrid", "vad", "duration"]
            config.audio.segmentation.strategy = strategy_list[self.seg_strategy_combo.currentIndex()]
            config.audio.segmentation.target_duration = float(self.target_duration_spin.value())
            config.audio.segmentation.min_segment_length = float(self.min_segment_spin.value())
            config.audio.segmentation.max_segment_length = float(self.max_segment_spin.value())

            # Diarization settings
            diar_backend_list = ["auto", "transformers_ecapa", "resemblyzer", "speechbrain", "pyannote", "simple"]
            config.diarization.default_backend = diar_backend_list[self.diar_default_backend_combo.currentIndex()]
            config.diarization.max_speakers = self.max_speakers_spin.value()

            # Save to file
            config_manager.save()

            InfoBar.success(
                title="保存成功",
                content="设置已保存到配置文件",
                parent=self,
                position=InfoBarPosition.TOP,
                duration=3000
            )

        except Exception as e:
            show_error_dialog(self, "保存设置失败", str(e))

    def _reset_settings(self):
        """Reset settings to defaults."""
        # Confirm reset
        msg = MessageBox(
            "重置设置",
            "确定要将所有设置重置为默认值吗？\n此操作不可撤销。",
            self
        )
        if msg.exec():
            try:
                from src.utils.config import Config, ConfigManager
                config_manager = ConfigManager()
                config_manager._config = Config()
                config_manager.save()
                self._load_all_settings()

                InfoBar.success(
                    title="重置成功",
                    content="设置已重置为默认值",
                    parent=self,
                    position=InfoBarPosition.TOP,
                    duration=3000
                )
            except Exception as e:
                show_error_dialog(self, "重置设置失败", str(e))

    def _connect_signals(self):
        """Connect controller signals to UI slots."""
        if self.controller:
            self.controller.task_progress.connect(self._on_task_progress)
            self.controller.task_completed.connect(self._on_task_completed)
            self.controller.task_failed.connect(self._on_task_failed)

        # Connect task list signals
        self.task_list.task_result_requested.connect(self._on_show_task_result)

    def _load_settings(self):
        """Load saved settings."""
        geometry = self.settings.value("geometry")
        if geometry:
            self.restoreGeometry(geometry)

        model_idx = self.settings.value("last_model", 0, type=int)
        if model_idx < self.model_combo.count():
            self.model_combo.setCurrentIndex(model_idx)

        lang_idx = self.settings.value("last_language", 0, type=int)
        if lang_idx < self.language_combo.count():
            self.language_combo.setCurrentIndex(lang_idx)

    def _save_settings(self):
        """Save settings."""
        self.settings.setValue("geometry", self.saveGeometry())
        self.settings.setValue("last_model", self.model_combo.currentIndex())
        self.settings.setValue("last_language", self.language_combo.currentIndex())

    def closeEvent(self, event):
        """Handle window close."""
        self._save_settings()
        super().closeEvent(event)

    def _update_gpu_status(self):
        """Update GPU status display."""
        from src.utils.device import get_device_display_string
        self.gpu_label.setText(get_device_display_string())

    def _on_browse(self):
        """Open file browser dialog."""
        file_filter = (
            "媒体文件 (*.mp3 *.wav *.flac *.m4a *.aac *.ogg *.mp4 *.mkv *.avi *.mov *.webm);;"
            "音频文件 (*.mp3 *.wav *.flac *.m4a *.aac *.ogg *.wma);;"
            "视频文件 (*.mp4 *.mkv *.avi *.mov *.wmv *.flv *.webm);;"
            "所有文件 (*.*)"
        )

        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择音视频文件 / Select Media File", "", file_filter
        )

        if file_path:
            self.batch_mode = False
            self.batch_files = []
            self.current_folder = None
            self.current_file = file_path
            # Show filename (supports Chinese)
            filename = os.path.basename(file_path)
            self.file_path_label.setText(filename)
            self._update_file_info(file_path)

    def _on_browse_folder(self):
        """Open folder browser dialog for batch processing."""
        folder_path = QFileDialog.getExistingDirectory(
            self, "选择文件夹 / Select Folder", ""
        )

        if folder_path:
            # Scan folder recursively for media files
            self.batch_files = self._scan_folder_for_media(folder_path)

            if not self.batch_files:
                InfoBar.warning(
                    title="未找到媒体文件",
                    content="所选文件夹中没有找到支持的音视频文件。",
                    parent=self,
                    position=InfoBarPosition.TOP,
                    duration=3000
                )
                return

            self.batch_mode = True
            self.current_folder = folder_path
            self.current_file = self.batch_files[0] if self.batch_files else None

            # Show folder info
            folder_name = os.path.basename(folder_path)
            self.file_path_label.setText(f"📁 {folder_name}")
            self.file_info_label.setText(f"找到 {len(self.batch_files)} 个媒体文件 (批量处理模式)")

    def _scan_folder_for_media(self, folder_path: str) -> List[str]:
        """Recursively scan folder for media files."""
        media_files = []
        folder = Path(folder_path)

        for file_path in folder.rglob("*"):
            if file_path.is_file() and file_path.suffix.lower() in SUPPORTED_MEDIA_EXTS:
                media_files.append(str(file_path))

        # Sort files for consistent ordering
        media_files.sort()
        return media_files

    def _update_file_info(self, file_path: str):
        """Update file information display."""
        try:
            file_size = os.path.getsize(file_path)
            size_str = self._format_file_size(file_size)

            duration_str = ""
            if self.controller:
                try:
                    duration = self.controller.get_media_duration(file_path)
                    duration_str = f" • 时长: {self._format_duration(duration)}"
                except Exception:
                    pass

            self.file_info_label.setText(f"大小: {size_str}{duration_str}")
        except Exception:
            self.file_info_label.setText("")

    @staticmethod
    def _format_file_size(size: int) -> str:
        """Format file size for display."""
        for unit in ['B', 'KB', 'MB', 'GB']:
            if size < 1024:
                return f"{size:.1f} {unit}"
            size /= 1024
        return f"{size:.1f} TB"

    @staticmethod
    def _format_duration(seconds: float) -> str:
        """Format duration for display."""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)

        if hours > 0:
            return f"{hours}:{minutes:02d}:{secs:02d}"
        return f"{minutes}:{secs:02d}"

    def _get_selected_model(self) -> str:
        """Get selected model name."""
        model_text = self.model_combo.currentText()
        model_map = {
            # Existing models
            "WhisperX (large-v3)": "whisperx-large-v3",
            "WhisperX (medium)": "whisperx-medium",
            "WhisperX (small)": "whisperx-small",
            "Whisper (large-v3) - ROCm/PyTorch": "whisper-large-v3",
            "Whisper (medium) - ROCm/PyTorch": "whisper-medium",
            "Whisper (small) - ROCm/PyTorch": "whisper-small",
            # New AMD GPU optimized
            "Transformers Whisper (medium) - AMD GPU优化": "transformers-whisper-medium",
            "Transformers Whisper (base) - AMD GPU优化": "transformers-whisper-base",
            # Other models
            "FunASR (Paraformer) - 中文优化": "funasr-paraformer",
            "SenseVoice (Small) - 多语言": "sensevoice-small",
            "OpenAI Whisper API": "openai-api",
            "Groq Whisper API": "groq-api",
            "Azure Whisper API": "azure-api",
        }
        return model_map.get(model_text, "whisperx-large-v3")

    def _get_selected_diarization_backend(self) -> str:
        """Get selected diarization backend."""
        backend_text = self.diarization_backend_combo.currentText()
        backend_map = {
            "自动选择 / Auto": "auto",
            "Transformers ECAPA (推荐)": "transformers_ecapa",
            "Resemblyzer (轻量)": "resemblyzer",
            "SpeechBrain (旧版PyTorch)": "speechbrain",
            "Pyannote (旧版+HF Token)": "pyannote",
            "Simple (MFCC+聚类)": "simple",
        }
        return backend_map.get(backend_text, "auto")

    def _get_selected_language(self) -> Optional[str]:
        """Get selected language code."""
        lang_text = self.language_combo.currentText()
        if "自动" in lang_text or "Auto" in lang_text:
            return None

        lang_map = {
            "中文 (zh)": "zh",
            "英文 (en)": "en",
            "日文 (ja)": "ja",
            "韩文 (ko)": "ko",
        }
        return lang_map.get(lang_text)

    def _on_start_transcription(self):
        """Start transcription process."""
        # Check if batch mode or single file mode
        if self.batch_mode and self.batch_files:
            self._start_batch_transcription()
            return

        if not self.current_file:
            InfoBar.warning(
                title="未选择文件",
                content="请先选择一个音视频文件或文件夹。",
                parent=self,
                position=InfoBarPosition.TOP,
                duration=3000
            )
            return

        if not os.path.exists(self.current_file):
            InfoBar.error(
                title="文件不存在",
                content="所选文件已不存在，请重新选择。",
                parent=self,
                position=InfoBarPosition.TOP,
                duration=3000
            )
            return

        # Start single file transcription
        self._start_single_transcription(self.current_file)

    def _start_single_transcription(self, file_path: str):
        """Start transcription for a single file."""
        # Update UI state
        self.start_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self.progress_bar.setValue(0)

        filename = os.path.basename(file_path)

        # Show state tooltip
        self.state_tooltip = StateToolTip(
            "处理中", f"正在转录: {filename}", self
        )
        self.state_tooltip.move(self.width() - 300, 50)
        self.state_tooltip.show()

        # Start transcription
        model = self._get_selected_model()
        language = self._get_selected_language()
        enable_diarization = self.diarization_check.isChecked()
        num_speakers = self.speakers_spin.value() if enable_diarization else None
        diarization_backend = self._get_selected_diarization_backend() if enable_diarization else "auto"

        # Setup streaming output if enabled
        streaming_output_path = None
        streaming_format = 'txt'
        if self.streaming_output_check.isChecked():
            # Generate streaming output path
            output_base = Path(__file__).parent.parent.parent / "output"
            output_base.mkdir(parents=True, exist_ok=True)
            base_name = os.path.splitext(os.path.basename(file_path))[0]
            streaming_output_path = str(output_base / f"{base_name}_streaming.txt")
            streaming_format = 'txt'

        if self.controller:
            self.controller.start_transcription(
                file_path=file_path,
                model_name=model,
                language=language,
                enable_diarization=enable_diarization,
                num_speakers=num_speakers if num_speakers and num_speakers > 0 else None,
                diarization_backend=diarization_backend,
                streaming_output_path=streaming_output_path,
                streaming_format=streaming_format
            )

    def _start_batch_transcription(self):
        """Start batch transcription for folder."""
        if not self.batch_files:
            return

        self.current_batch_index = 0
        self.current_file = self.batch_files[0]

        # Update progress label for batch mode
        total = len(self.batch_files)
        self.progress_label.setText(f"批量处理: 1/{total}")

        # Start first file
        self._start_single_transcription(self.current_file)

    def _on_cancel(self):
        """Cancel current transcription."""
        if self.controller:
            self.controller.cancel_current_task()

        self.start_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self.progress_bar.setValue(0)
        self.progress_label.setText("已取消")
        self.batch_mode = False
        self.current_batch_index = 0

        if self.state_tooltip:
            self.state_tooltip.setContent("已取消")
            self.state_tooltip.setState(True)
            # Close the tooltip after a short delay (safely)
            self._close_state_tooltip_safely()

    def _on_task_progress(self, task_id: str, current: int, total: int, message: str):
        """Handle task progress update."""
        if total > 0:
            progress = int((current / total) * 100)
            self.progress_bar.setValue(progress)

        # Add batch info if in batch mode
        if self.batch_mode and self.batch_files:
            batch_total = len(self.batch_files)
            batch_current = self.current_batch_index + 1
            message = f"[{batch_current}/{batch_total}] {message}"

        self.progress_label.setText(message)

        if self.state_tooltip:
            self.state_tooltip.setContent(message)

    def _on_task_completed(self, task_id: str, result):
        """Handle task completion."""
        try:
            filename = os.path.basename(self.current_file) if self.current_file else ""

            # Apply text post-processing if enabled
            if self.merge_text_check.isChecked() and result and hasattr(result, 'segments'):
                try:
                    from src.utils.text_processor import segments_to_continuous_text
                    # Create processed text
                    processed_text = segments_to_continuous_text(result.segments)
                    # Update result text with processed version
                    result.processed_text = processed_text
                except Exception as e:
                    print(f"Warning: Text post-processing failed: {e}")

            # Auto-export for batch mode with preserved folder structure
            if self.batch_mode and self.current_folder:
                self._auto_export_result(result, self.current_file)
            # Auto-export for single file mode (if auto-save is enabled or always save)
            elif self.current_file and result:
                # Always auto-save for single file transcription
                self._auto_export_single_file(result, self.current_file)

            # Update results view
            self.transcription_view.set_result(result)

            # Add to task list
            self.task_list.add_task(task_id, result, filename, self._get_selected_model())

            # Check if more files in batch
            if self.batch_mode and self.current_batch_index < len(self.batch_files) - 1:
                # Process next file
                self.current_batch_index += 1
                self.current_file = self.batch_files[self.current_batch_index]

                # Update progress
                total = len(self.batch_files)
                self.progress_label.setText(f"批量处理: {self.current_batch_index + 1}/{total}")

                # Start next file
                self._start_single_transcription(self.current_file)
                return

            # All done
            self.start_btn.setEnabled(True)
            self.cancel_btn.setEnabled(False)
            self.progress_bar.setValue(100)

            if self.batch_mode:
                self.progress_label.setText(f"批量处理完成! 共 {len(self.batch_files)} 个文件")
                InfoBar.success(
                    title="批量转录完成",
                    content=f"成功处理 {len(self.batch_files)} 个文件，结果已保存到 output 文件夹",
                    parent=self,
                    position=InfoBarPosition.TOP,
                    duration=5000
                )
                self.batch_mode = False
            else:
                self.progress_label.setText("完成!")
                # Get the output path for display
                output_dir = Path(__file__).parent.parent.parent / "output"
                InfoBar.success(
                    title="转录完成",
                    content=f"成功转录: {filename}\n结果已保存到: {output_dir}",
                    parent=self,
                    position=InfoBarPosition.TOP,
                    duration=5000
                )

            if self.state_tooltip:
                self.state_tooltip.setContent("完成!")
                self.state_tooltip.setState(True)
                # Close the tooltip after a short delay (safely)
                self._close_state_tooltip_safely()

            # Switch to results page
            self.switchTo(self.results_widget)

        except Exception as e:
            print(f"Error in _on_task_completed: {e}")
            import traceback
            traceback.print_exc()

            # Still try to show something
            self.start_btn.setEnabled(True)
            self.cancel_btn.setEnabled(False)
            self.progress_bar.setValue(100)
            self.progress_label.setText("完成 (处理结果时出错)")

            InfoBar.warning(
                title="转录完成但处理出错",
                content=str(e),
                parent=self,
                position=InfoBarPosition.TOP,
                duration=5000
            )

    def _auto_export_result(self, result, source_file: str):
        """Auto export result preserving folder structure."""
        try:
            from src.utils.export import export_to_srt, export_to_txt, export_to_json

            # Calculate relative path from source folder
            rel_path = os.path.relpath(source_file, self.current_folder)
            rel_dir = os.path.dirname(rel_path)
            base_name = os.path.splitext(os.path.basename(source_file))[0]

            # Create output directory preserving structure
            output_base = Path(__file__).parent.parent.parent / "output"
            if rel_dir:
                output_dir = output_base / rel_dir
            else:
                output_dir = output_base
            output_dir.mkdir(parents=True, exist_ok=True)

            # Export SRT (default format)
            srt_path = output_dir / f"{base_name}.srt"
            export_to_srt(result, str(srt_path))

            # Also export TXT
            txt_path = output_dir / f"{base_name}.txt"
            export_to_txt(result, str(txt_path))

        except Exception as e:
            print(f"Auto export failed: {e}")

    def _auto_export_single_file(self, result, source_file: str):
        """Auto export result for single file to output folder."""
        try:
            from src.utils.export import export_to_srt, export_to_txt, export_to_json

            # Get base name without extension
            base_name = os.path.splitext(os.path.basename(source_file))[0]

            # Create output directory
            output_dir = Path(__file__).parent.parent.parent / "output"
            output_dir.mkdir(parents=True, exist_ok=True)

            # Export SRT (default format)
            srt_path = output_dir / f"{base_name}.srt"
            export_to_srt(result, str(srt_path))
            print(f"✅ Saved SRT: {srt_path}")

            # Also export TXT
            txt_path = output_dir / f"{base_name}.txt"
            export_to_txt(result, str(txt_path))
            print(f"✅ Saved TXT: {txt_path}")

            # Export JSON for full data
            json_path = output_dir / f"{base_name}.json"
            export_to_json(result, str(json_path))
            print(f"✅ Saved JSON: {json_path}")

        except Exception as e:
            print(f"Auto export single file failed: {e}")
            import traceback
            traceback.print_exc()

    def _on_task_failed(self, task_id: str, error: str):
        """Handle task failure."""
        filename = os.path.basename(self.current_file) if self.current_file else ""

        # Add to task list
        self.task_list.add_failed_task(task_id, filename, error)

        # Check if more files in batch - continue processing
        if self.batch_mode and self.current_batch_index < len(self.batch_files) - 1:
            # Log error and continue
            print(f"Failed to process {filename}: {error}")

            self.current_batch_index += 1
            self.current_file = self.batch_files[self.current_batch_index]

            total = len(self.batch_files)
            self.progress_label.setText(f"批量处理: {self.current_batch_index + 1}/{total} (上一个失败)")

            self._start_single_transcription(self.current_file)
            return

        # All done or single file failed
        self.start_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self.progress_bar.setValue(0)
        self.progress_label.setText(f"失败: {error[:50]}..." if len(error) > 50 else f"失败: {error}")
        self.batch_mode = False

        if self.state_tooltip:
            self.state_tooltip.setContent("失败")
            self.state_tooltip.setState(True)
            # Close the tooltip after a short delay (safely)
            self._close_state_tooltip_safely()

        # Show error dialog with copyable message
        show_error_dialog(self, "转录失败", error)

    def _on_show_task_result(self, task_id: str):
        """Show result for a specific task."""
        task_info = self.task_list.get_task(task_id)
        if task_info and task_info.result:
            self.transcription_view.set_result(task_info.result)
            self.switchTo(self.results_widget)

    def _on_export(self, format_type: str):
        """Export transcription result."""
        result = self.transcription_view.get_result()
        if not result:
            InfoBar.warning(
                title="No Results",
                content="No transcription results to export.",
                parent=self,
                position=InfoBarPosition.TOP,
                duration=3000
            )
            return

        # Get save path
        format_filters = {
            "txt": "Text Files (*.txt)",
            "srt": "SRT Subtitle (*.srt)",
            "vtt": "WebVTT Subtitle (*.vtt)",
            "json": "JSON Files (*.json)",
        }

        file_path, _ = QFileDialog.getSaveFileName(
            self, f"Export as {format_type.upper()}",
            "", format_filters.get(format_type, "All Files (*.*)")
        )

        if file_path:
            try:
                from src.utils.export import export_result
                export_result(result, file_path, format_type)

                InfoBar.success(
                    title="Export Successful",
                    content=f"Saved to: {os.path.basename(file_path)}",
                    parent=self,
                    position=InfoBarPosition.TOP,
                    duration=3000
                )
            except Exception as e:
                show_error_dialog(self, "Export Failed", str(e))

    def _on_settings(self):
        """Open settings dialog."""
        dialog = SettingsDialog(self)
        dialog.exec()

    def _on_about(self):
        """Show about dialog."""
        MessageBox(
            "About ASR Dashboard",
            "ASR Dashboard v0.1.0\n\n"
            "Multi-Model Speech Recognition Application\n\n"
            "Supports WhisperX, FunASR, SenseVoice and more.\n\n"
            "© 2024 ASR Dashboard",
            self
        ).exec()

