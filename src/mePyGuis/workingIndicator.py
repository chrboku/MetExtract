"""Traffic-light style activity indicator shown in the top-right corner of the menu bar.

Red ("working..")      - the software is calculating, no interaction is possible.
Orange ("input needed") - the user is asked for input (dialogs, file selection, ...).
Hidden                  - idle.
"""

import functools
from contextlib import contextmanager
from typing import Any, Callable, Iterator, Optional

from PySide6 import QtCore, QtGui, QtWidgets

WORKING_COLOR = "#d32f2f"
WAITING_COLOR = "#ff9800"


class WorkingIndicator(QtWidgets.QWidget):
    """Ellipse with a short text, red while working and orange while waiting for user input.

    Calls are counted so nested operations (e.g. a dialog opened during a calculation)
    restore the previous state correctly. Use from the GUI thread only.
    """

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        """Creates the indicator in hidden state.

        Args:
            parent (Optional[QtWidgets.QWidget]): Parent widget.
        """
        super().__init__(parent)
        self._workingCount = 0
        self._waitingCount = 0
        self._text = "working.."
        self._color = QtGui.QColor(WORKING_COLOR)
        self.setVisible(False)
        self._updateState()

    def sizeHint(self) -> QtCore.QSize:
        """Returns the size needed to show the longest text.

        Returns:
            QtCore.QSize: Preferred size.
        """
        metrics = QtGui.QFontMetrics(self._font())
        width = max(metrics.horizontalAdvance(t) for t in ("working..", "input needed"))
        return QtCore.QSize(width + 24, metrics.height() + 6)

    def _font(self) -> QtGui.QFont:
        font = QtGui.QFont(self.font())
        font.setBold(True)
        return font

    def showWorking(self) -> None:
        """Shows the red "working.." indicator."""
        self._workingCount += 1
        self._updateState()

    def hideWorking(self) -> None:
        """Hides the red "working.." indicator."""
        self._workingCount = max(0, self._workingCount - 1)
        self._updateState()

    def showWaitingForInput(self) -> None:
        """Shows the orange indicator (the user is asked for input)."""
        self._waitingCount += 1
        self._updateState()

    def hideWaitingForInput(self) -> None:
        """Removes the orange state again."""
        self._waitingCount = max(0, self._waitingCount - 1)
        self._updateState()

    @contextmanager
    def working(self) -> Iterator[None]:
        """Context manager that shows the indicator as working for the duration of the block.

        Yields:
            None: Nothing.
        """
        self.showWorking()
        try:
            yield
        finally:
            self.hideWorking()

    @contextmanager
    def waitingForInput(self) -> Iterator[None]:
        """Context manager that shows the orange state for the duration of the block.

        Yields:
            None: Nothing.
        """
        self.showWaitingForInput()
        try:
            yield
        finally:
            self.hideWaitingForInput()

    def _updateState(self) -> None:
        if self._waitingCount > 0:
            self._text, self._color = "input needed", QtGui.QColor(WAITING_COLOR)
        else:
            self._text, self._color = "working..", QtGui.QColor(WORKING_COLOR)

        show = self._waitingCount > 0 or self._workingCount > 0
        self.setFixedSize(self.sizeHint())
        self.setVisible(show)
        if show:
            # repaint immediately, the event loop is usually blocked by the calculation
            self.repaint()
            if self.parentWidget() is not None:
                self.parentWidget().repaint()

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        """Draws the ellipse and the text.

        Args:
            event (QtGui.QPaintEvent): Paint event.
        """
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        painter.setPen(QtCore.Qt.PenStyle.NoPen)
        painter.setBrush(self._color)
        painter.drawRoundedRect(self.rect().adjusted(1, 1, -1, -1), 4, 4)
        painter.setPen(QtGui.QColor("white"))
        painter.setFont(self._font())
        painter.drawText(self.rect(), QtCore.Qt.AlignmentFlag.AlignCenter, self._text)
        painter.end()


def indicatesWorking(func: Callable[..., Any]) -> Callable[..., Any]:
    """Decorator for methods of a window that has a `working()` context manager.

    Args:
        func (Callable[..., Any]): Method that performs a calculation without user interaction.

    Returns:
        Callable[..., Any]: Wrapped method that shows the working indicator while it runs.
    """

    @functools.wraps(func)
    def wrapper(self, *args, **kwargs):
        with self.working():
            return func(self, *args, **kwargs)

    return wrapper


_activeIndicator: Optional[WorkingIndicator] = None
_hooksInstalled = False


def _askingWrapper(func: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        if _activeIndicator is None:
            return func(*args, **kwargs)
        with _activeIndicator.waitingForInput():
            return func(*args, **kwargs)

    return wrapper


def installInputHooks(indicator: WorkingIndicator) -> None:
    """Makes the indicator turn orange whenever a modal dialog asks for user input.

    Patches QDialog.exec and the static helper functions of the standard Qt dialogs
    (QMessageBox, QInputDialog, QFileDialog, QColorDialog, QFontDialog). Patching is
    done only once; calling again just changes the indicator that is notified.

    Args:
        indicator (WorkingIndicator): Indicator to update.
    """
    global _activeIndicator, _hooksInstalled
    _activeIndicator = indicator
    if _hooksInstalled:
        return
    _hooksInstalled = True

    for name in ("exec", "exec_"):
        if hasattr(QtWidgets.QDialog, name):
            setattr(QtWidgets.QDialog, name, _askingWrapper(getattr(QtWidgets.QDialog, name)))

    statics = {
        QtWidgets.QMessageBox: ("information", "question", "warning", "critical", "about", "aboutQt"),
        QtWidgets.QInputDialog: ("getText", "getMultiLineText", "getInt", "getDouble", "getItem"),
        QtWidgets.QFileDialog: ("getOpenFileName", "getOpenFileNames", "getSaveFileName", "getExistingDirectory"),
        QtWidgets.QColorDialog: ("getColor",),
        QtWidgets.QFontDialog: ("getFont",),
    }
    for cls, names in statics.items():
        for name in names:
            if hasattr(cls, name):
                setattr(cls, name, staticmethod(_askingWrapper(getattr(cls, name))))
