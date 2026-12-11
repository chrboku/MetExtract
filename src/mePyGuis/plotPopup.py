"""Right-click popup for matplotlib plots.

Instead of occupying space above every plot, the matplotlib navigation toolbar (together with plot-specific
controls and a "copy screenshot to clipboard" button) is shown in a small popup when the user right-clicks
the plot canvas. While CTRL is held, the plot under the mouse cursor is switched to the pan/zoom tool.
"""

from typing import Iterable, List, Optional, Sequence, Union

from matplotlib.backends.backend_qtagg import NavigationToolbar2QT
from PySide6 import QtCore, QtGui, QtWidgets
from shiboken6 import isValid

# A right-button press/release that moves further than this (in pixels) is a drag (e.g. pan), not a click.
_CLICK_TOLERANCE_PX = 4

# A control row of the popup: a single widget or several widgets shown side by side.
ControlRow = Union[QtWidgets.QWidget, Sequence[QtWidgets.QWidget]]


def _make_copy_icon(size: int = 64) -> QtGui.QIcon:
    """Draws a simple 'copy' icon (two overlapping sheets).

    Args:
        size (int): Edge length of the icon in pixels.

    Returns:
        QtGui.QIcon: The icon.
    """
    pixmap = QtGui.QPixmap(size, size)
    pixmap.fill(QtCore.Qt.GlobalColor.transparent)
    painter = QtGui.QPainter(pixmap)
    painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
    pen = QtGui.QPen(QtGui.QColor("#333333"), size * 0.07)
    pen.setJoinStyle(QtCore.Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)
    s = float(size)
    painter.setBrush(QtGui.QColor("#ffffff"))
    painter.drawRoundedRect(QtCore.QRectF(s * 0.15, s * 0.12, s * 0.45, s * 0.58), s * 0.05, s * 0.05)
    painter.setBrush(QtGui.QColor("#dbe9f9"))
    painter.drawRoundedRect(QtCore.QRectF(s * 0.40, s * 0.30, s * 0.45, s * 0.58), s * 0.05, s * 0.05)
    painter.end()
    return QtGui.QIcon(pixmap)


def copy_canvas_to_clipboard(canvas: QtWidgets.QWidget) -> None:
    """Copies a screenshot of a plot canvas to the clipboard.

    Args:
        canvas (QtWidgets.QWidget): The matplotlib canvas widget.
    """
    QtWidgets.QApplication.clipboard().setPixmap(canvas.grab())
    QtWidgets.QToolTip.showText(QtGui.QCursor.pos(), "Plot copied to clipboard", canvas)


class _CtrlPanZoomFilter(QtCore.QObject):
    """Application-wide filter that holds the plot under the mouse cursor in pan/zoom mode while CTRL is pressed."""

    _instance: Optional["_CtrlPanZoomFilter"] = None

    @classmethod
    def instance(cls) -> Optional["_CtrlPanZoomFilter"]:
        """Returns the installed filter, installing it on first use.

        Returns:
            Optional[_CtrlPanZoomFilter]: The filter, or None if there is no QApplication yet.
        """
        app = QtWidgets.QApplication.instance()
        if cls._instance is None and app is not None:
            cls._instance = cls(app)
            app.installEventFilter(cls._instance)
        return cls._instance

    def __init__(self, parent: QtCore.QObject) -> None:
        """Creates the filter.

        Args:
            parent (QtCore.QObject): The QApplication.
        """
        super().__init__(parent)
        self._active: List["PlotPopup"] = []

    def track(self, popup: "PlotPopup") -> None:
        """Remembers a plot that was switched to pan/zoom by CTRL.

        Args:
            popup (PlotPopup): The plot's popup.
        """
        if popup not in self._active:
            self._active.append(popup)

    def release_all(self) -> None:
        """Ends the CTRL-triggered pan/zoom mode of all plots."""
        active, self._active = self._active, []
        for popup in active:
            if isValid(popup):
                popup.end_pan_zoom()

    @staticmethod
    def _popup_under_cursor() -> Optional["PlotPopup"]:
        widget = QtWidgets.QApplication.widgetAt(QtGui.QCursor.pos())
        while widget is not None:
            popup = getattr(widget, "plot_popup", None)
            if popup is not None:
                return popup
            widget = widget.parentWidget()
        return None

    def eventFilter(self, watched: QtCore.QObject, event: QtCore.QEvent) -> bool:
        """Starts/ends pan/zoom when CTRL is pressed/released (events are never consumed).

        Args:
            watched (QtCore.QObject): The object that received the event.
            event (QtCore.QEvent): The event.

        Returns:
            bool: Always False.
        """
        etype = event.type()
        if etype in (QtCore.QEvent.Type.KeyPress, QtCore.QEvent.Type.KeyRelease) and event.key() == QtCore.Qt.Key.Key_Control and not event.isAutoRepeat():
            if etype == QtCore.QEvent.Type.KeyPress:
                popup = self._popup_under_cursor()
                if popup is not None:
                    popup.begin_pan_zoom()
            else:
                self.release_all()
        elif etype in (QtCore.QEvent.Type.ApplicationDeactivate, QtCore.QEvent.Type.WindowDeactivate):
            # the CTRL release would not reach the application anymore
            self.release_all()
        return False


class PlotPopup(QtWidgets.QFrame):
    """Popup holding the navigation toolbar, a copy-to-clipboard button and optional plot-specific controls.

    The popup opens when the right mouse button is clicked (pressed and released without moving) on the canvas.
    Mouse events are not consumed, so right-button interactions of the plot (e.g. dragging to pan) still work.
    While CTRL is held with the mouse cursor over the canvas, the plot is in the toolbar's pan/zoom mode
    (left button pans, right button zooms).
    """

    def __init__(
        self,
        canvas: QtWidgets.QWidget,
        toolbar: Optional[NavigationToolbar2QT] = None,
        extra_rows: Iterable[ControlRow] = (),
        ctrl_pan_zoom: bool = True,
    ) -> None:
        """Creates the popup and installs it on the canvas.

        Args:
            canvas (QtWidgets.QWidget): The matplotlib canvas that opens the popup on right-click.
            toolbar (Optional[NavigationToolbar2QT]): An existing toolbar of the canvas, which is moved into the
                popup. A new toolbar is created if None.
            extra_rows (Iterable[ControlRow]): Plot-specific controls shown below the toolbar. Each item is a
                widget (own row) or a sequence of widgets shown side by side.
            ctrl_pan_zoom (bool): Whether holding CTRL switches the plot to pan/zoom. Disable for plots that use
                CTRL for something else.
        """
        super().__init__(canvas, QtCore.Qt.WindowType.Popup)
        self.setFrameShape(QtWidgets.QFrame.Shape.StyledPanel)
        self.canvas = canvas
        self.toolbar = toolbar if toolbar is not None else NavigationToolbar2QT(canvas, self)
        self.ctrl_pan_zoom = ctrl_pan_zoom
        self._press_pos: Optional[QtCore.QPoint] = None
        self._ctrl_active = False

        self._layout = QtWidgets.QVBoxLayout(self)
        self._layout.setContentsMargins(4, 4, 4, 4)
        self._layout.setSpacing(4)
        self._layout.addWidget(self.toolbar)
        self.toolbar.show()

        self.copy_action = QtGui.QAction(_make_copy_icon(), "Copy", self.toolbar)
        self.copy_action.setToolTip("Copy a screenshot of this plot to the clipboard")
        self.copy_action.triggered.connect(lambda: copy_canvas_to_clipboard(self.canvas))
        self.toolbar.addSeparator()
        self.toolbar.addAction(self.copy_action)
        # Leave the popup after a tool was chosen so that the plot can be used right away
        self.toolbar.actionTriggered.connect(lambda _action: self.hide())

        self.add_rows(extra_rows)

        canvas.installEventFilter(self)
        canvas.plot_popup = self
        if ctrl_pan_zoom:
            _CtrlPanZoomFilter.instance()

    def add_rows(self, rows: Iterable[ControlRow], hide_on_click: bool = False) -> None:
        """Adds plot-specific controls below the toolbar (the widgets are moved into the popup).

        Args:
            rows (Iterable[ControlRow]): Each item is a widget (own row) or a sequence of widgets shown side by side.
            hide_on_click (bool): Whether clicking a push button among the widgets closes the popup (for buttons
                that start an action, in contrast to view options that are adjusted repeatedly).
        """
        for row in rows:
            widgets = [row] if isinstance(row, QtWidgets.QWidget) else list(row)
            row_layout = QtWidgets.QHBoxLayout()
            row_layout.setContentsMargins(4, 0, 4, 0)
            # attach the row to the popup first: widgets added to a layout without a parent widget stay
            # top-level, and showing them would flash up one tiny window per control
            self._layout.addLayout(row_layout)
            for widget in widgets:
                row_layout.addWidget(widget)
                widget.show()
                if hide_on_click and isinstance(widget, QtWidgets.QPushButton):
                    widget.clicked.connect(self.hide)
            row_layout.addStretch(1)

    def begin_pan_zoom(self) -> None:
        """Switches the plot to the toolbar's pan/zoom mode unless the user already chose a tool."""
        if not self.ctrl_pan_zoom or self._ctrl_active or str(self.toolbar.mode):
            return
        self.toolbar.pan()
        if str(self.toolbar.mode) == "pan/zoom":
            self._ctrl_active = True
            filter_ = _CtrlPanZoomFilter.instance()
            if filter_ is not None:
                filter_.track(self)

    def end_pan_zoom(self) -> None:
        """Leaves the pan/zoom mode that was started by :meth:`begin_pan_zoom`, also ending a drag in progress."""
        if not self._ctrl_active:
            return
        self._ctrl_active = False
        if getattr(self.toolbar, "_pan_info", None) is not None:
            # a drag is running; without this the release would be ignored once the mode is off
            self.toolbar.release_pan(None)
        if str(self.toolbar.mode) == "pan/zoom":
            self.toolbar.pan()

    def eventFilter(self, watched: QtCore.QObject, event: QtCore.QEvent) -> bool:
        """Opens the popup on a right-button click on the canvas (the event itself is never consumed).

        Args:
            watched (QtCore.QObject): The object that received the event.
            event (QtCore.QEvent): The event.

        Returns:
            bool: Always False.
        """
        if watched is not self.canvas:
            return False
        etype = event.type()
        if etype == QtCore.QEvent.Type.Enter:
            if QtWidgets.QApplication.queryKeyboardModifiers() & QtCore.Qt.KeyboardModifier.ControlModifier:
                self.begin_pan_zoom()
        elif etype == QtCore.QEvent.Type.Leave:
            if QtWidgets.QApplication.mouseButtons() == QtCore.Qt.MouseButton.NoButton:
                self.end_pan_zoom()
        elif isinstance(event, QtGui.QMouseEvent) and event.button() == QtCore.Qt.MouseButton.RightButton:
            if etype == QtCore.QEvent.Type.MouseButtonPress:
                self._press_pos = event.globalPosition().toPoint()
            elif etype == QtCore.QEvent.Type.MouseButtonRelease and self._press_pos is not None:
                moved = (event.globalPosition().toPoint() - self._press_pos).manhattanLength()
                self._press_pos = None
                if moved <= _CLICK_TOLERANCE_PX:
                    self.show_at(QtGui.QCursor.pos())
        return False

    def show_at(self, global_pos: QtCore.QPoint) -> None:
        """Shows the popup next to a position, kept within the screen.

        Args:
            global_pos (QtCore.QPoint): Screen position of the mouse cursor.
        """
        self.adjustSize()
        pos = QtCore.QPoint(global_pos)
        screen = QtGui.QGuiApplication.screenAt(global_pos) or QtGui.QGuiApplication.primaryScreen()
        if screen is not None:
            area = screen.availableGeometry()
            pos.setX(max(area.left(), min(pos.x(), area.right() - self.width())))
            pos.setY(max(area.top(), min(pos.y(), area.bottom() - self.height())))
        self.move(pos)
        self.show()


def attach_plot_popup(
    canvas: QtWidgets.QWidget,
    toolbar: Optional[NavigationToolbar2QT] = None,
    extra_rows: Iterable[ControlRow] = (),
    ctrl_pan_zoom: bool = True,
) -> PlotPopup:
    """Makes a plot canvas show its toolbar, copy button and extra controls in a popup on right-click.

    Args:
        canvas (QtWidgets.QWidget): The matplotlib canvas.
        toolbar (Optional[NavigationToolbar2QT]): The canvas' toolbar (must not be placed in a layout), or None
            to create one.
        extra_rows (Iterable[ControlRow]): Plot-specific controls shown below the toolbar. Each item is a widget
            (own row) or a sequence of widgets shown side by side.
        ctrl_pan_zoom (bool): Whether holding CTRL switches the plot to pan/zoom. Disable for plots that use CTRL
            for something else.

    Returns:
        PlotPopup: The popup (also available as ``canvas.plot_popup``).
    """
    return PlotPopup(canvas, toolbar, extra_rows, ctrl_pan_zoom)
