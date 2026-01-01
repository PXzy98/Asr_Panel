"""
Task List Widget
Displays history of transcription tasks using PyQt-Fluent-Widgets.
"""
import json
import os
from typing import Dict, Optional
from dataclasses import dataclass
from datetime import datetime

from PyQt6.QtWidgets import QWidget, QVBoxLayout
from PyQt6.QtCore import Qt, pyqtSignal

from qfluentwidgets import (
    ListWidget, FluentIcon as FIF,
    RoundMenu, Action
)


# History file path
HISTORY_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "output", "history.json")


@dataclass
class TaskInfo:
    """Task display information."""
    task_id: str
    file_name: str
    model: str
    status: str
    duration: float
    result: object
    timestamp: str = ""  # ISO format timestamp for persistence
    display_text: str = ""  # Cached display text


class TaskListWidget(QWidget):
    """
    Widget displaying task history.
    """

    task_selected = pyqtSignal(str)  # task_id
    task_result_requested = pyqtSignal(str)  # task_id

    def __init__(self, parent=None):
        super().__init__(parent)
        self.tasks: Dict[str, TaskInfo] = {}
        self._setup_ui()
        self._load_history()  # Load saved history on startup

    def _setup_ui(self):
        """Setup UI."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self.list_widget = ListWidget()
        self.list_widget.setAlternatingRowColors(True)
        self.list_widget.itemDoubleClicked.connect(self._on_item_double_clicked)
        self.list_widget.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.list_widget.customContextMenuRequested.connect(self._on_context_menu)
        layout.addWidget(self.list_widget)

    def add_task(self, task_id: str, result, file_name: str = "", model: str = ""):
        """Add a completed task to the list."""
        # Extract info from result
        if hasattr(result, 'duration'):
            duration = result.duration
        else:
            duration = 0

        # Format display text
        timestamp = datetime.now()
        time_str = timestamp.strftime("%H:%M:%S")
        duration_str = self._format_duration(duration)

        display_name = file_name or f"Task {task_id}"
        if len(display_name) > 40:
            display_name = display_name[:37] + "..."

        item_text = f"✅ [{time_str}] {display_name}  •  {duration_str}"

        self.list_widget.insertItem(0, item_text)
        item = self.list_widget.item(0)
        item.setData(Qt.ItemDataRole.UserRole, task_id)

        # Store task info
        self.tasks[task_id] = TaskInfo(
            task_id=task_id,
            file_name=file_name,
            model=model,
            status="completed",
            duration=duration,
            result=result,
            timestamp=timestamp.isoformat(),
            display_text=item_text
        )

        # Save history
        self._save_history()

    def add_failed_task(self, task_id: str, file_name: str = "", error: str = ""):
        """Add a failed task to the list."""
        timestamp = datetime.now()
        time_str = timestamp.strftime("%H:%M:%S")

        display_name = file_name or f"Task {task_id}"
        if len(display_name) > 40:
            display_name = display_name[:37] + "..."

        item_text = f"❌ [{time_str}] {display_name}  •  Failed"

        self.list_widget.insertItem(0, item_text)
        item = self.list_widget.item(0)
        item.setData(Qt.ItemDataRole.UserRole, task_id)

        self.tasks[task_id] = TaskInfo(
            task_id=task_id,
            file_name=file_name,
            model="",
            status="failed",
            duration=0,
            result=None,
            timestamp=timestamp.isoformat(),
            display_text=item_text
        )

        # Save history
        self._save_history()

    def get_task(self, task_id: str) -> Optional[TaskInfo]:
        """Get task info by ID."""
        return self.tasks.get(task_id)

    def _format_duration(self, seconds: float) -> str:
        """Format duration."""
        if seconds < 60:
            return f"{seconds:.1f}s"
        elif seconds < 3600:
            minutes = int(seconds // 60)
            secs = int(seconds % 60)
            return f"{minutes}m {secs}s"
        else:
            hours = int(seconds // 3600)
            minutes = int((seconds % 3600) // 60)
            return f"{hours}h {minutes}m"

    def _on_item_double_clicked(self, item):
        """Handle item double click."""
        task_id = item.data(Qt.ItemDataRole.UserRole)
        if task_id:
            self.task_result_requested.emit(task_id)

    def _on_context_menu(self, pos):
        """Show context menu."""
        item = self.list_widget.itemAt(pos)
        if not item:
            return

        task_id = item.data(Qt.ItemDataRole.UserRole)
        task_info = self.tasks.get(task_id)

        menu = RoundMenu(parent=self)

        if task_info and task_info.result:
            view_action = Action(FIF.VIEW, "View Result")
            view_action.triggered.connect(lambda: self.task_result_requested.emit(task_id))
            menu.addAction(view_action)
            menu.addSeparator()

        remove_action = Action(FIF.DELETE, "Remove from List")
        remove_action.triggered.connect(lambda: self._remove_task(item, task_id))
        menu.addAction(remove_action)

        menu.exec(self.list_widget.mapToGlobal(pos))

    def _remove_task(self, item, task_id: str):
        """Remove task from list."""
        row = self.list_widget.row(item)
        self.list_widget.takeItem(row)
        if task_id in self.tasks:
            del self.tasks[task_id]
        self._save_history()

    def clear_all(self):
        """Clear all tasks."""
        self.list_widget.clear()
        self.tasks.clear()
        self._save_history()

    def _save_history(self):
        """Save task history to file."""
        try:
            # Prepare data for serialization (exclude result object which is not JSON serializable)
            history_data = []
            for task_id, task_info in self.tasks.items():
                history_data.append({
                    "task_id": task_info.task_id,
                    "file_name": task_info.file_name,
                    "model": task_info.model,
                    "status": task_info.status,
                    "duration": task_info.duration,
                    "timestamp": task_info.timestamp,
                    "display_text": task_info.display_text
                })

            # Ensure output directory exists
            os.makedirs(os.path.dirname(HISTORY_FILE), exist_ok=True)

            with open(HISTORY_FILE, 'w', encoding='utf-8') as f:
                json.dump(history_data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"Warning: Failed to save history: {e}")

    def _load_history(self):
        """Load task history from file."""
        try:
            if not os.path.exists(HISTORY_FILE):
                return

            with open(HISTORY_FILE, 'r', encoding='utf-8') as f:
                history_data = json.load(f)

            # Load tasks in reverse order (oldest first, so newest ends up at top)
            for task_data in reversed(history_data):
                task_id = task_data.get("task_id", "")
                display_text = task_data.get("display_text", "")

                if not task_id or not display_text:
                    continue

                # Add to list widget
                self.list_widget.addItem(display_text)
                item = self.list_widget.item(self.list_widget.count() - 1)
                item.setData(Qt.ItemDataRole.UserRole, task_id)

                # Store task info (without result object)
                self.tasks[task_id] = TaskInfo(
                    task_id=task_id,
                    file_name=task_data.get("file_name", ""),
                    model=task_data.get("model", ""),
                    status=task_data.get("status", ""),
                    duration=task_data.get("duration", 0),
                    result=None,  # Result is not persisted
                    timestamp=task_data.get("timestamp", ""),
                    display_text=display_text
                )

            print(f"Loaded {len(self.tasks)} history items")
        except Exception as e:
            print(f"Warning: Failed to load history: {e}")

