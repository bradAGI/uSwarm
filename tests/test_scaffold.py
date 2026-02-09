"""Tests for US-001: PEP 723 single-file scaffold with PyQt app entrypoint."""

from __future__ import annotations

import ast
import importlib.util
import re
import sys
from pathlib import Path
from unittest.mock import MagicMock

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "modeltorrent.py"


# ---------- AC-1: PEP 723 metadata block ----------


def test_script_exists():
    """modeltorrent.py must exist at the repo root."""
    assert SCRIPT.exists(), "modeltorrent.py must exist at the repo root"


def test_pep723_metadata_block_present():
    """Single Python file contains a valid PEP 723 metadata block."""
    source = SCRIPT.read_text()
    pattern = r"^# /// script\s*\n((?:#[^\n]*\n)*)# ///"
    match = re.search(pattern, source, re.MULTILINE)
    assert match, "PEP 723 metadata block (# /// script ... # ///) not found"


def test_pep723_metadata_contains_dependencies():
    """PEP 723 block lists PyQt6 as a dependency."""
    source = SCRIPT.read_text()
    pattern = r"^# /// script\s*\n((?:#[^\n]*\n)*)# ///"
    match = re.search(pattern, source, re.MULTILINE)
    assert match
    block = match.group(1)
    assert "dependencies" in block, "PEP 723 block must list dependencies"
    assert "PyQt6" in block, "PyQt6 must be listed as a dependency"


def test_pep723_metadata_contains_requires_python():
    """PEP 723 block specifies requires-python."""
    source = SCRIPT.read_text()
    pattern = r"^# /// script\s*\n((?:#[^\n]*\n)*)# ///"
    match = re.search(pattern, source, re.MULTILINE)
    assert match
    block = match.group(1)
    assert "requires-python" in block


def test_script_is_valid_python():
    """The script must be parseable Python."""
    source = SCRIPT.read_text()
    ast.parse(source, filename="modeltorrent.py")


# ---------- Fake Qt classes for mocking ----------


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
        pass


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
    mock_qtwidgets.QLabel = MagicMock()
    mock_qtwidgets.QApplication = MagicMock()

    mock_qtcore.Qt = MagicMock()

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
        # Save existing modules and inject mocks
        for name, mod in self.mock_modules.items():
            self._saved[name] = sys.modules.get(name)
            sys.modules[name] = mod

        # Remove any cached modeltorrent
        self._saved["modeltorrent"] = sys.modules.pop("modeltorrent", None)

        spec = importlib.util.spec_from_file_location("modeltorrent", str(SCRIPT))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        sys.modules["modeltorrent"] = mod
        return mod

    def __exit__(self, *args):
        # Restore original sys.modules
        sys.modules.pop("modeltorrent", None)
        for name, original in self._saved.items():
            if original is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = original


# ---------- AC-2/3: Module structure and sidebar views ----------


def test_views_constant():
    """VIEWS constant lists the five expected sidebar items."""
    with _MockedModeltorrent() as mod:
        expected = ["Models", "Peers", "Chat", "Settings", "Logs"]
        assert hasattr(mod, "VIEWS"), "VIEWS constant must be defined"
        assert mod.VIEWS == expected, f"VIEWS must be {expected}, got {mod.VIEWS}"


def test_create_main_window_function_exists():
    """Module exposes a create_main_window function."""
    with _MockedModeltorrent() as mod:
        assert hasattr(mod, "create_main_window"), "create_main_window must be defined"
        assert callable(mod.create_main_window)


def test_main_function_exists():
    """Module exposes a main() function."""
    with _MockedModeltorrent() as mod:
        assert hasattr(mod, "main"), "main() function must be defined"
        assert callable(mod.main)


def test_create_main_window_returns_class():
    """create_main_window() returns a MainWindow class."""
    with _MockedModeltorrent() as mod:
        cls = mod.create_main_window()
        assert isinstance(cls, type), "create_main_window must return a class"


def test_mainwindow_has_sidebar():
    """MainWindow instance has a sidebar attribute."""
    with _MockedModeltorrent() as mod:
        cls = mod.create_main_window()
        window = cls()
        assert hasattr(window, "sidebar"), "MainWindow must have a sidebar attribute"


def test_mainwindow_sidebar_has_expected_items():
    """MainWindow sidebar contains all five expected view labels."""
    with _MockedModeltorrent() as mod:
        cls = mod.create_main_window()
        window = cls()
        sidebar = window.sidebar
        items = [sidebar.item(i).text() for i in range(sidebar.count())]
        expected = ["Models", "Peers", "Chat", "Settings", "Logs"]
        assert items == expected, f"Sidebar items {items} != {expected}"


def test_mainwindow_has_stack():
    """MainWindow instance has a stack (QStackedWidget) attribute."""
    with _MockedModeltorrent() as mod:
        cls = mod.create_main_window()
        window = cls()
        assert hasattr(window, "stack"), "MainWindow must have a stack attribute"


def test_mainwindow_window_title():
    """MainWindow sets a non-empty window title."""
    with _MockedModeltorrent() as mod:
        cls = mod.create_main_window()
        window = cls()
        assert window.windowTitle() == "ModelTorrent"


def test_script_has_main_guard():
    """Script uses if __name__ == '__main__' guard."""
    source = SCRIPT.read_text()
    assert (
        'if __name__ == "__main__"' in source
        or "if __name__ == '__main__'" in source
    )
