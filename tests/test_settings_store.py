"""Tests for US-002: Settings store with defaults and UI editor."""

from __future__ import annotations

import json
import importlib.util
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "modeltorrent.py"


# ---------- Mock Qt for headless testing ----------


class _FakeQMainWindow:
    def __init__(self):
        pass

    def setWindowTitle(self, t):
        self._title = t

    def windowTitle(self):
        return getattr(self, "_title", "")

    def resize(self, w, h):
        pass

    def setCentralWidget(self, w):
        pass

    def show(self):
        pass


class _FakeQWidget:
    def __init__(self, parent=None):
        self._layout = None

    def setLayout(self, layout):
        self._layout = layout


class _FakeQListWidget:
    def __init__(self, parent=None):
        self._items: list[str] = []
        self.currentRowChanged = MagicMock()

    def setFixedWidth(self, w):
        pass

    def addItem(self, text):
        self._items.append(text)

    def setCurrentRow(self, r):
        pass

    def count(self):
        return len(self._items)

    def item(self, i):
        m = MagicMock()
        m.text.return_value = self._items[i]
        return m


class _FakeQStackedWidget:
    def __init__(self):
        self._widgets: list = []

    def addWidget(self, w):
        self._widgets.append(w)

    def setCurrentIndex(self, i):
        pass


class _FakeSignal:
    def __init__(self):
        self._slots = []

    def connect(self, slot):
        self._slots.append(slot)

    def emit(self, *args):
        for slot in self._slots:
            slot(*args)


class _FakeQLineEdit:
    def __init__(self, parent=None):
        self._text = ""

    def setText(self, text):
        self._text = text

    def text(self):
        return self._text


class _FakeQPushButton:
    def __init__(self, text="", parent=None):
        self._text = text
        self.clicked = _FakeSignal()


class _FakeQLabel:
    def __init__(self, text="", parent=None):
        self._text = text
        self._visible = True

    def setText(self, text):
        self._text = text

    def text(self):
        return self._text

    def setVisible(self, visible):
        self._visible = visible

    def setStyleSheet(self, s):
        pass

    def setAlignment(self, a):
        pass


def _make_mock_qt_modules():
    """Create mock PyQt6 modules sufficient for import."""
    mock_pyqt6 = MagicMock()
    mock_qtcore = MagicMock()
    mock_qtwidgets = MagicMock()

    mock_qtwidgets.QMainWindow = _FakeQMainWindow
    mock_qtwidgets.QWidget = _FakeQWidget
    mock_qtwidgets.QListWidget = _FakeQListWidget
    mock_qtwidgets.QStackedWidget = _FakeQStackedWidget
    mock_qtwidgets.QHBoxLayout = MagicMock(return_value=MagicMock())
    mock_qtwidgets.QVBoxLayout = MagicMock(return_value=MagicMock())
    mock_qtwidgets.QLabel = _FakeQLabel
    mock_qtwidgets.QApplication = MagicMock()
    mock_qtwidgets.QFormLayout = MagicMock(return_value=MagicMock())
    mock_qtwidgets.QLineEdit = _FakeQLineEdit
    mock_qtwidgets.QPushButton = _FakeQPushButton
    mock_qtwidgets.QMessageBox = MagicMock()

    mock_qtcore.Qt = MagicMock()
    mock_qtcore.pyqtSignal = lambda *a, **kw: _FakeSignal()

    return {
        "PyQt6": mock_pyqt6,
        "PyQt6.QtCore": mock_qtcore,
        "PyQt6.QtWidgets": mock_qtwidgets,
    }


class _MockedModeltorrent:
    """Context manager that injects mock Qt modules for the duration."""

    def __init__(self):
        self.mock_modules = _make_mock_qt_modules()
        self._saved = {}

    def __enter__(self):
        for name, mod in self.mock_modules.items():
            self._saved[name] = sys.modules.get(name)
            sys.modules[name] = mod

        self._saved["modeltorrent"] = sys.modules.pop("modeltorrent", None)

        spec = importlib.util.spec_from_file_location("modeltorrent", str(SCRIPT))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        sys.modules["modeltorrent"] = mod
        return mod

    def __exit__(self, *args):
        sys.modules.pop("modeltorrent", None)
        for name, original in self._saved.items():
            if original is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = original


# ---------- AC-1: Settings load defaults ----------


EXPECTED_DEFAULTS = {
    "qb.url": "http://localhost:8080",
    "download.dir": "",
    "credit_line": 512,
    "refuse_threshold": -2048,
    "temperature": 0,
}


def test_settings_store_class_exists():
    """SettingsStore class must exist in modeltorrent module."""
    with _MockedModeltorrent() as mod:
        assert hasattr(mod, "SettingsStore"), "SettingsStore class must be defined"


def test_settings_store_defaults():
    """SettingsStore loads correct default values."""
    with _MockedModeltorrent() as mod:
        store = mod.SettingsStore()
        for key, expected in EXPECTED_DEFAULTS.items():
            assert store.get(key) == expected, (
                f"Default for {key!r} should be {expected!r}, got {store.get(key)!r}"
            )


def test_settings_store_get_unknown_key():
    """Getting an unknown key returns None."""
    with _MockedModeltorrent() as mod:
        store = mod.SettingsStore()
        assert store.get("nonexistent.key") is None


def test_settings_store_all_returns_dict():
    """SettingsStore.all() returns a dict with all settings."""
    with _MockedModeltorrent() as mod:
        store = mod.SettingsStore()
        result = store.all()
        assert isinstance(result, dict)
        for key in EXPECTED_DEFAULTS:
            assert key in result


# ---------- AC-2: Settings can be edited and persisted locally ----------


def test_settings_store_set_and_get(tmp_path):
    """Settings can be set and read back."""
    with _MockedModeltorrent() as mod:
        store = mod.SettingsStore(path=tmp_path / "settings.json")
        store.set("qb.url", "http://myhost:9090")
        assert store.get("qb.url") == "http://myhost:9090"


def test_settings_store_save_and_load(tmp_path):
    """Settings persist to disk and can be loaded in a new instance."""
    with _MockedModeltorrent() as mod:
        path = tmp_path / "settings.json"
        store1 = mod.SettingsStore(path=path)
        store1.set("qb.url", "http://otherhost:1234")
        store1.save()

        store2 = mod.SettingsStore(path=path)
        assert store2.get("qb.url") == "http://otherhost:1234"


def test_settings_store_save_creates_file(tmp_path):
    """save() creates the settings file on disk."""
    with _MockedModeltorrent() as mod:
        path = tmp_path / "settings.json"
        store = mod.SettingsStore(path=path)
        store.save()
        assert path.exists()
        data = json.loads(path.read_text())
        assert "qb.url" in data


def test_settings_store_load_preserves_unknown_keys(tmp_path):
    """Loading a file with extra keys preserves defaults for missing ones."""
    with _MockedModeltorrent() as mod:
        path = tmp_path / "settings.json"
        path.write_text(json.dumps({"qb.url": "http://custom:8080"}))
        store = mod.SettingsStore(path=path)
        assert store.get("qb.url") == "http://custom:8080"
        # Defaults should still be present for other keys
        assert store.get("credit_line") == 512


# ---------- AC-3: Validation ----------


def test_validate_qb_url_valid():
    """Valid qBittorrent URLs pass validation."""
    with _MockedModeltorrent() as mod:
        store = mod.SettingsStore()
        errors = store.validate({"qb.url": "http://localhost:8080"})
        assert "qb.url" not in errors


def test_validate_qb_url_invalid():
    """Invalid qBittorrent URLs fail validation."""
    with _MockedModeltorrent() as mod:
        store = mod.SettingsStore()
        errors = store.validate({"qb.url": "not-a-url"})
        assert "qb.url" in errors


def test_validate_credit_line_must_be_positive():
    """credit_line must be a positive integer."""
    with _MockedModeltorrent() as mod:
        store = mod.SettingsStore()
        errors = store.validate({"credit_line": -1})
        assert "credit_line" in errors
        errors = store.validate({"credit_line": 0})
        assert "credit_line" in errors
        errors = store.validate({"credit_line": 100})
        assert "credit_line" not in errors


def test_validate_refuse_threshold_must_be_negative():
    """refuse_threshold must be a negative integer."""
    with _MockedModeltorrent() as mod:
        store = mod.SettingsStore()
        errors = store.validate({"refuse_threshold": 0})
        assert "refuse_threshold" in errors
        errors = store.validate({"refuse_threshold": 100})
        assert "refuse_threshold" in errors
        errors = store.validate({"refuse_threshold": -500})
        assert "refuse_threshold" not in errors


def test_validate_temperature_must_be_zero():
    """temperature must be 0 (deterministic policy)."""
    with _MockedModeltorrent() as mod:
        store = mod.SettingsStore()
        errors = store.validate({"temperature": 1})
        assert "temperature" in errors
        errors = store.validate({"temperature": 0})
        assert "temperature" not in errors


def test_validate_returns_empty_for_valid_defaults():
    """Default settings should all pass validation."""
    with _MockedModeltorrent() as mod:
        store = mod.SettingsStore()
        errors = store.validate(store.all())
        assert errors == {}


def test_invalid_settings_cannot_be_saved(tmp_path):
    """set_all with invalid settings raises ValueError."""
    with _MockedModeltorrent() as mod:
        store = mod.SettingsStore(path=tmp_path / "settings.json")
        with pytest.raises(ValueError):
            store.set_all({"qb.url": "not-a-url"})


# ---------- AC-4: Settings changes take effect without restart ----------


def test_settings_store_changes_are_immediate():
    """Changed settings are immediately available via get()."""
    with _MockedModeltorrent() as mod:
        store = mod.SettingsStore()
        store.set("download.dir", "/new/path")
        assert store.get("download.dir") == "/new/path"


# ---------- AC-5: Settings view integration ----------


def test_settings_view_exists_in_views():
    """Settings is in the VIEWS list."""
    with _MockedModeltorrent() as mod:
        assert "Settings" in mod.VIEWS


def test_create_settings_widget_exists():
    """create_settings_widget function must exist."""
    with _MockedModeltorrent() as mod:
        assert hasattr(mod, "create_settings_widget")
        assert callable(mod.create_settings_widget)


def test_create_settings_widget_returns_widget():
    """create_settings_widget returns a QWidget."""
    with _MockedModeltorrent() as mod:
        store = mod.SettingsStore()
        widget = mod.create_settings_widget(store)
        assert widget is not None
