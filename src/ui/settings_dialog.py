"""
Settings Dialog
Application settings and model configuration using PyQt-Fluent-Widgets.
"""
import os
from typing import Optional, List, Dict

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout,
    QFileDialog, QFormLayout
)
from PyQt6.QtCore import Qt, QSettings

from qfluentwidgets import (
    MessageBoxBase, SubtitleLabel, BodyLabel, CaptionLabel,
    LineEdit, PushButton, ComboBox, SpinBox, CheckBox,
    CardWidget, StrongBodyLabel, TabWidget,
    PrimaryPushButton, FluentIcon as FIF
)


def get_available_devices() -> List[Dict[str, str]]:
    """
    Get list of available compute devices with detailed information.

    Returns:
        List of dicts with 'display' (human readable) and 'value' (device string) keys.
    """
    devices = [{"display": "CPU", "value": "cpu"}]

    try:
        import torch

        # Check CUDA/ROCm GPUs
        if torch.cuda.is_available():
            # Detect if using ROCm
            is_rocm = False
            if hasattr(torch.version, 'hip') and torch.version.hip is not None:
                is_rocm = True
            elif 'rocm' in torch.__version__.lower():
                is_rocm = True

            backend_name = "ROCm" if is_rocm else "CUDA"

            for i in range(torch.cuda.device_count()):
                try:
                    name = torch.cuda.get_device_name(i)
                    # Get memory info if available
                    try:
                        props = torch.cuda.get_device_properties(i)
                        mem_gb = props.total_memory / (1024**3)
                        display = f"GPU {i}: {name} ({mem_gb:.1f} GB) [{backend_name}]"
                    except Exception:
                        display = f"GPU {i}: {name} [{backend_name}]"

                    devices.append({
                        "display": display,
                        "value": f"cuda:{i}"
                    })
                except Exception:
                    devices.append({
                        "display": f"GPU {i} [{backend_name}]",
                        "value": f"cuda:{i}"
                    })

        # Check Intel XPU
        if hasattr(torch, 'xpu') and torch.xpu.is_available():
            for i in range(torch.xpu.device_count()):
                try:
                    name = torch.xpu.get_device_name(i)
                    display = f"XPU {i}: {name} [Intel]"
                except Exception:
                    display = f"XPU {i} [Intel]"

                devices.append({
                    "display": display,
                    "value": f"xpu:{i}"
                })

        # Check DirectML (Windows)
        try:
            import torch_directml
            for i in range(torch_directml.device_count()):
                try:
                    name = torch_directml.device_name(i)
                    display = f"DirectML {i}: {name}"
                except Exception:
                    display = f"DirectML {i}"

                devices.append({
                    "display": display,
                    "value": f"privateuseone:{i}"
                })
        except ImportError:
            pass

    except ImportError:
        pass

    return devices


class SettingsDialog(MessageBoxBase):
    """
    Settings dialog for application configuration.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.settings = QSettings("ASR-Dashboard", "ASR-Dashboard")

        self.setMinimumWidth(600)
        self._setup_ui()
        self._load_settings()

    def _setup_ui(self):
        """Setup UI components."""
        # Title
        self.titleLabel = SubtitleLabel("Settings")
        self.viewLayout.addWidget(self.titleLabel)

        # Tab widget
        self.tabs = TabWidget()
        self.viewLayout.addWidget(self.tabs)

        # General tab
        self._setup_general_tab()

        # Model tab
        self._setup_model_tab()

        # API tab
        self._setup_api_tab()

        # Buttons
        self.yesButton.setText("Save")
        self.cancelButton.setText("Cancel")

    def _setup_general_tab(self):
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

        output_title = StrongBodyLabel("Output Settings")
        output_layout.addWidget(output_title)

        # Output directory
        output_row = QHBoxLayout()
        output_row.addWidget(BodyLabel("Output Directory:"))
        self.output_dir_edit = LineEdit()
        self.output_dir_edit.setPlaceholderText("Default: Same as input file")
        output_row.addWidget(self.output_dir_edit, 1)
        browse_btn = PushButton(FIF.FOLDER, "Browse")
        browse_btn.clicked.connect(self._browse_output_dir)
        output_row.addWidget(browse_btn)
        output_layout.addLayout(output_row)

        self.auto_save_check = CheckBox("Auto-save transcription after completion")
        output_layout.addWidget(self.auto_save_check)

        format_row = QHBoxLayout()
        format_row.addWidget(BodyLabel("Default Export Format:"))
        self.default_format_combo = ComboBox()
        self.default_format_combo.addItems(["Text (.txt)", "SRT (.srt)", "VTT (.vtt)", "JSON (.json)"])
        format_row.addWidget(self.default_format_combo, 1)
        output_layout.addLayout(format_row)

        general_layout.addWidget(output_card)

        # Temp Files Card
        temp_card = CardWidget()
        temp_layout = QVBoxLayout(temp_card)
        temp_layout.setContentsMargins(16, 16, 16, 16)
        temp_layout.setSpacing(12)

        temp_title = StrongBodyLabel("Temporary Files")
        temp_layout.addWidget(temp_title)

        temp_row = QHBoxLayout()
        temp_row.addWidget(BodyLabel("Temp Directory:"))
        self.temp_dir_edit = LineEdit()
        self.temp_dir_edit.setPlaceholderText("Default: System temp directory")
        temp_row.addWidget(self.temp_dir_edit, 1)
        temp_browse_btn = PushButton(FIF.FOLDER, "Browse")
        temp_browse_btn.clicked.connect(self._browse_temp_dir)
        temp_row.addWidget(temp_browse_btn)
        temp_layout.addLayout(temp_row)

        self.cleanup_check = CheckBox("Clean up temp files after transcription")
        self.cleanup_check.setChecked(True)
        temp_layout.addWidget(self.cleanup_check)

        general_layout.addWidget(temp_card)
        general_layout.addStretch()

        self.tabs.addTab(general_tab, "General")

    def _setup_model_tab(self):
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

        device_title = StrongBodyLabel("Compute Device")
        device_layout.addWidget(device_title)

        device_row = QHBoxLayout()
        device_row.addWidget(BodyLabel("Device:"))
        self.device_combo = ComboBox()

        # Load available devices dynamically
        self._device_list = get_available_devices()
        self._device_map = {d["display"]: d["value"] for d in self._device_list}
        self.device_combo.addItems([d["display"] for d in self._device_list])

        device_row.addWidget(self.device_combo, 1)

        # Refresh button
        refresh_btn = PushButton(FIF.SYNC, "")
        refresh_btn.setToolTip("Refresh device list")
        refresh_btn.clicked.connect(self._refresh_devices)
        device_row.addWidget(refresh_btn)

        device_layout.addLayout(device_row)

        precision_row = QHBoxLayout()
        precision_row.addWidget(BodyLabel("Precision:"))
        self.precision_combo = ComboBox()
        self.precision_combo.addItems(["float16 (Fast)", "float32 (More accurate)", "int8 (Fastest)"])
        precision_row.addWidget(self.precision_combo, 1)
        device_layout.addLayout(precision_row)

        batch_row = QHBoxLayout()
        batch_row.addWidget(BodyLabel("Batch Size:"))
        self.batch_spin = SpinBox()
        self.batch_spin.setRange(1, 32)
        self.batch_spin.setValue(8)
        batch_row.addWidget(self.batch_spin)
        batch_row.addStretch()
        device_layout.addLayout(batch_row)

        model_layout.addWidget(device_card)

        # Model Cache Card
        cache_card = CardWidget()
        cache_layout = QVBoxLayout(cache_card)
        cache_layout.setContentsMargins(16, 16, 16, 16)
        cache_layout.setSpacing(12)

        cache_title = StrongBodyLabel("Model Cache")
        cache_layout.addWidget(cache_title)

        cache_row = QHBoxLayout()
        cache_row.addWidget(BodyLabel("Cache Directory:"))
        self.cache_dir_edit = LineEdit()
        self.cache_dir_edit.setPlaceholderText("Default: ~/.cache/huggingface")
        cache_row.addWidget(self.cache_dir_edit, 1)
        cache_browse_btn = PushButton(FIF.FOLDER, "Browse")
        cache_browse_btn.clicked.connect(self._browse_cache_dir)
        cache_row.addWidget(cache_browse_btn)
        cache_layout.addLayout(cache_row)

        model_layout.addWidget(cache_card)
        model_layout.addStretch()

        self.tabs.addTab(model_tab, "Model")

    def _setup_api_tab(self):
        """Setup API settings tab."""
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

        key_row = QHBoxLayout()
        key_row.addWidget(BodyLabel("API Key:"))
        self.openai_key_edit = LineEdit()
        self.openai_key_edit.setPlaceholderText("sk-...")
        self.openai_key_edit.setEchoMode(LineEdit.EchoMode.Password)
        key_row.addWidget(self.openai_key_edit, 1)
        openai_layout.addLayout(key_row)

        api_layout.addWidget(openai_card)

        # Groq Card
        groq_card = CardWidget()
        groq_layout = QVBoxLayout(groq_card)
        groq_layout.setContentsMargins(16, 16, 16, 16)
        groq_layout.setSpacing(12)

        groq_title = StrongBodyLabel("Groq API")
        groq_layout.addWidget(groq_title)

        groq_key_row = QHBoxLayout()
        groq_key_row.addWidget(BodyLabel("API Key:"))
        self.groq_key_edit = LineEdit()
        self.groq_key_edit.setPlaceholderText("gsk_...")
        self.groq_key_edit.setEchoMode(LineEdit.EchoMode.Password)
        groq_key_row.addWidget(self.groq_key_edit, 1)
        groq_layout.addLayout(groq_key_row)

        api_layout.addWidget(groq_card)

        # HuggingFace Card
        hf_card = CardWidget()
        hf_layout = QVBoxLayout(hf_card)
        hf_layout.setContentsMargins(16, 16, 16, 16)
        hf_layout.setSpacing(12)

        hf_title = StrongBodyLabel("Hugging Face (for Pyannote)")
        hf_layout.addWidget(hf_title)

        hf_key_row = QHBoxLayout()
        hf_key_row.addWidget(BodyLabel("Token:"))
        self.hf_token_edit = LineEdit()
        self.hf_token_edit.setPlaceholderText("hf_...")
        self.hf_token_edit.setEchoMode(LineEdit.EchoMode.Password)
        hf_key_row.addWidget(self.hf_token_edit, 1)
        hf_layout.addLayout(hf_key_row)

        hf_note = CaptionLabel("Required for Pyannote diarization backend")
        hf_layout.addWidget(hf_note)

        api_layout.addWidget(hf_card)
        api_layout.addStretch()

        self.tabs.addTab(api_tab, "API Keys")

    def _browse_output_dir(self):
        """Browse for output directory."""
        dir_path = QFileDialog.getExistingDirectory(self, "Select Output Directory")
        if dir_path:
            self.output_dir_edit.setText(dir_path)

    def _browse_temp_dir(self):
        """Browse for temp directory."""
        dir_path = QFileDialog.getExistingDirectory(self, "Select Temp Directory")
        if dir_path:
            self.temp_dir_edit.setText(dir_path)

    def _browse_cache_dir(self):
        """Browse for cache directory."""
        dir_path = QFileDialog.getExistingDirectory(self, "Select Cache Directory")
        if dir_path:
            self.cache_dir_edit.setText(dir_path)

    def _refresh_devices(self):
        """Refresh the list of available devices."""
        current_value = self._device_map.get(self.device_combo.currentText(), "cpu")

        # Reload devices
        self._device_list = get_available_devices()
        self._device_map = {d["display"]: d["value"] for d in self._device_list}

        # Update combo box
        self.device_combo.clear()
        self.device_combo.addItems([d["display"] for d in self._device_list])

        # Try to restore previous selection
        for display, value in self._device_map.items():
            if value == current_value:
                idx = self.device_combo.findText(display)
                if idx >= 0:
                    self.device_combo.setCurrentIndex(idx)
                break

    def get_selected_device(self) -> str:
        """
        Get the currently selected device value.

        Returns:
            Device string like "cuda:0", "cuda:1", "xpu:0", "cpu", etc.
        """
        current_display = self.device_combo.currentText()
        return self._device_map.get(current_display, "cpu")

    def _load_settings(self):
        """Load settings from QSettings."""
        self.output_dir_edit.setText(self.settings.value("output_dir", ""))
        self.auto_save_check.setChecked(self.settings.value("auto_save", False, type=bool))
        self.temp_dir_edit.setText(self.settings.value("temp_dir", ""))
        self.cleanup_check.setChecked(self.settings.value("cleanup_temp", True, type=bool))

        # Load device setting by value (e.g., "cuda:0", "cpu")
        saved_device = self.settings.value("device_value", "")
        if saved_device:
            # Find the matching display name
            for display, value in self._device_map.items():
                if value == saved_device:
                    idx = self.device_combo.findText(display)
                    if idx >= 0:
                        self.device_combo.setCurrentIndex(idx)
                    break
        else:
            # Fallback: try loading old index-based setting
            device_idx = self.settings.value("device", 0, type=int)
            if device_idx < self.device_combo.count():
                self.device_combo.setCurrentIndex(device_idx)

        precision_idx = self.settings.value("precision", 0, type=int)
        if precision_idx < self.precision_combo.count():
            self.precision_combo.setCurrentIndex(precision_idx)

        self.batch_spin.setValue(self.settings.value("batch_size", 8, type=int))
        self.cache_dir_edit.setText(self.settings.value("cache_dir", ""))

        self.openai_key_edit.setText(self.settings.value("openai_key", ""))
        self.groq_key_edit.setText(self.settings.value("groq_key", ""))
        self.hf_token_edit.setText(self.settings.value("hf_token", ""))

    def _save_settings(self):
        """Save settings to QSettings."""
        self.settings.setValue("output_dir", self.output_dir_edit.text())
        self.settings.setValue("auto_save", self.auto_save_check.isChecked())
        self.settings.setValue("temp_dir", self.temp_dir_edit.text())
        self.settings.setValue("cleanup_temp", self.cleanup_check.isChecked())

        # Save device as value string (e.g., "cuda:0", "cpu")
        current_display = self.device_combo.currentText()
        device_value = self._device_map.get(current_display, "cpu")
        self.settings.setValue("device_value", device_value)
        self.settings.setValue("device", self.device_combo.currentIndex())  # Keep for compatibility
        self.settings.setValue("precision", self.precision_combo.currentIndex())
        self.settings.setValue("batch_size", self.batch_spin.value())
        self.settings.setValue("cache_dir", self.cache_dir_edit.text())

        self.settings.setValue("openai_key", self.openai_key_edit.text())
        self.settings.setValue("groq_key", self.groq_key_edit.text())
        self.settings.setValue("hf_token", self.hf_token_edit.text())

    def hideEvent(self, event):
        """Handle dialog hide - save settings if accepted."""
        self._save_settings()
        super().hideEvent(event)

