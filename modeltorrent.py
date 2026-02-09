# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "PyQt6>=6.5",
# ]
# ///
"""ModelTorrent Sidecar – PEP 723 single-file PyQt desktop application."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

VIEWS: list[str] = ["Models", "Peers", "Chat", "Settings", "Logs"]

DEFAULT_SETTINGS: dict[str, Any] = {
    "qb.url": "http://localhost:8080",
    "download.dir": "",
    "credit_line": 512,
    "refuse_threshold": -2048,
    "temperature": 0,
}

_SETTING_LABELS: dict[str, str] = {
    "qb.url": "qBittorrent URL",
    "download.dir": "Download directory",
    "credit_line": "Credit line (tokens)",
    "refuse_threshold": "Refuse threshold (tokens)",
    "temperature": "Temperature",
}


class SettingsStore:
    """Persistent settings store with defaults, validation, and change callbacks."""

    def __init__(self, path: Path | str | None = None) -> None:
        self._path = Path(path) if path else None
        self._data: dict[str, Any] = dict(DEFAULT_SETTINGS)
        self._callbacks: list[Callable[[str, Any], None]] = []
        if self._path and self._path.exists():
            self._load()

    def _load(self) -> None:
        try:
            saved = json.loads(self._path.read_text())
            for k, v in saved.items():
                if k in DEFAULT_SETTINGS:
                    self._data[k] = v
        except (json.JSONDecodeError, OSError):
            pass

    def get(self, key: str) -> Any:
        return self._data.get(key)

    def all(self) -> dict[str, Any]:
        return dict(self._data)

    def set(self, key: str, value: Any) -> None:
        self._data[key] = value
        for cb in self._callbacks:
            cb(key, value)

    def validate(self, data: dict[str, Any]) -> dict[str, str]:
        """Validate settings dict. Returns {key: error_message} for invalid fields."""
        errors: dict[str, str] = {}

        if "qb.url" in data:
            val = data["qb.url"]
            if not isinstance(val, str) or not val:
                errors["qb.url"] = "qBittorrent URL is required"
            else:
                parsed = urlparse(val)
                if parsed.scheme not in ("http", "https") or not parsed.hostname:
                    errors["qb.url"] = "Must be a valid HTTP(S) URL"

        if "credit_line" in data:
            val = data["credit_line"]
            if not isinstance(val, int) or val <= 0:
                errors["credit_line"] = "Credit line must be a positive integer"

        if "refuse_threshold" in data:
            val = data["refuse_threshold"]
            if not isinstance(val, int) or val >= 0:
                errors["refuse_threshold"] = "Refuse threshold must be a negative integer"

        if "temperature" in data:
            val = data["temperature"]
            if val != 0:
                errors["temperature"] = "Temperature must be 0 (deterministic policy)"

        return errors

    def set_all(self, data: dict[str, Any]) -> None:
        """Bulk-set settings after validation. Raises ValueError if invalid."""
        merged = {**self._data, **data}
        errors = self.validate(merged)
        if errors:
            raise ValueError(errors)
        for k, v in data.items():
            self.set(k, v)

    def save(self) -> None:
        """Save settings to disk."""
        if self._path:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._path.write_text(json.dumps(self._data, indent=2))

    def on_change(self, callback: Callable[[str, Any], None]) -> None:
        self._callbacks.append(callback)


def create_settings_widget(store: SettingsStore):
    """Create and return a Settings editor widget (imports PyQt6 lazily)."""
    from PyQt6.QtWidgets import (
        QFormLayout,
        QLabel,
        QLineEdit,
        QPushButton,
        QVBoxLayout,
        QWidget,
    )

    widget = QWidget()
    layout = QVBoxLayout(widget)
    form = QFormLayout()
    layout.addLayout(form)

    editors: dict[str, QLineEdit] = {}
    error_labels: dict[str, QLabel] = {}

    for key, label_text in _SETTING_LABELS.items():
        editor = QLineEdit()
        editor.setText(str(store.get(key)))
        editors[key] = editor

        err_label = QLabel("")
        err_label.setStyleSheet("color: red;")
        err_label.setVisible(False)
        error_labels[key] = err_label

        form.addRow(label_text, editor)
        form.addRow("", err_label)

    def _coerce(key: str, text: str) -> Any:
        if key in ("credit_line", "refuse_threshold", "temperature"):
            try:
                return int(text)
            except ValueError:
                return text
        return text

    def _on_save():
        proposed = {k: _coerce(k, e.text()) for k, e in editors.items()}
        errors = store.validate(proposed)

        for key, err_label in error_labels.items():
            if key in errors:
                err_label.setText(errors[key])
                err_label.setVisible(True)
            else:
                err_label.setText("")
                err_label.setVisible(False)

        if not errors:
            store.set_all(proposed)
            store.save()

    save_btn = QPushButton("Save")
    save_btn.clicked.connect(_on_save)
    layout.addWidget(save_btn)

    widget._editors = editors
    widget._error_labels = error_labels

    return widget


def create_main_window():
    """Create and return a MainWindow instance (imports PyQt6 lazily)."""
    from PyQt6.QtCore import Qt
    from PyQt6.QtWidgets import (
        QHBoxLayout,
        QLabel,
        QListWidget,
        QMainWindow,
        QStackedWidget,
        QVBoxLayout,
        QWidget,
    )

    class MainWindow(QMainWindow):
        """Main application window with sidebar navigation and stacked views."""

        def __init__(self) -> None:
            super().__init__()
            self.setWindowTitle("ModelTorrent")
            self.resize(900, 600)

            central = QWidget()
            self.setCentralWidget(central)
            layout = QHBoxLayout(central)

            # Sidebar
            self.sidebar = QListWidget()
            self.sidebar.setFixedWidth(150)
            for view_name in VIEWS:
                self.sidebar.addItem(view_name)
            self.sidebar.currentRowChanged.connect(self._switch_view)
            layout.addWidget(self.sidebar)

            # Stacked content area
            self.stack = QStackedWidget()
            for view_name in VIEWS:
                page = QWidget()
                page_layout = QVBoxLayout(page)
                label = QLabel(view_name)
                label.setAlignment(Qt.AlignmentFlag.AlignCenter)
                page_layout.addWidget(label)
                self.stack.addWidget(page)
            layout.addWidget(self.stack)

            # Select first item by default
            self.sidebar.setCurrentRow(0)

        def _switch_view(self, index: int) -> None:
            self.stack.setCurrentIndex(index)

    return MainWindow


def main() -> int:
    """Launch the ModelTorrent PyQt application."""
    from PyQt6.QtWidgets import QApplication

    app = QApplication(sys.argv)
    MainWindow = create_main_window()
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
