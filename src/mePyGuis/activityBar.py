"""VS Code-like activity bar: a slim vertical strip of colour-coded icon buttons that switch
between the main panels (dock widgets) of the main window.

All colours are defined once in PANEL_COLORS / ACTIVITY_BAR_COLORS below.
"""

from typing import Callable, Dict, List, Optional

from PySide6 import QtCore, QtGui, QtWidgets

# ---------------------------------------------------------------------------
# Central colour configuration (hex). Change the colours of the panels here.
# ---------------------------------------------------------------------------
PANEL_COLORS: Dict[str, str] = {
    "welcome": "#3FA9F5",  # welcome page
    "input": "#4CAF50",  # input
    "process": "#FF9800",  # process
    "results": "#E91E63",  # sample results / experiment results
    "annotation": "#9C27B0",  # annotation browser / FBMN
    "statistics": "#00BCD4",  # statistics
}

ACTIVITY_BAR_COLORS: Dict[str, str] = {
    "background": "#2B2D30",  # strip background
    "inactive_blend": "#8A8D91",  # inactive icons are the panel colour blended towards this colour
}

# Which colour group (key in PANEL_COLORS) and icon (key in ICON_PAINTERS) each dock page uses
PANEL_STYLES: Dict[str, Dict[str, str]] = {
    "welcomeTab": {"color": "welcome", "icon": "home"},
    "inputTab": {"color": "input", "icon": "input"},
    "pickingTab": {"color": "process", "icon": "process"},
    "resultsTab": {"color": "results", "icon": "experiment_results"},
    "bracketedResultsTab": {"color": "results", "icon": "sample_results"},
    "statisticsTab": {"color": "statistics", "icon": "statistics"},
    "annotationBrowserTab": {"color": "annotation", "icon": "annotation"},
    "fbmnTab": {"color": "annotation", "icon": "network"},
}

ICON_SIZE = 26
BUTTON_SIZE = 46
_PIXMAP_SIZE = 96  # rendered large and scaled down, so icons stay sharp on HiDPI screens


# ---------------------------------------------------------------------------
# Icons (drawn with QPainter on a 24 x 24 grid, no image resources needed)
# ---------------------------------------------------------------------------
def _poly(painter: QtGui.QPainter, points: List[tuple], closed: bool = False) -> None:
    path = QtGui.QPainterPath()
    path.moveTo(*points[0])
    for point in points[1:]:
        path.lineTo(*point)
    if closed:
        path.closeSubpath()
    painter.drawPath(path)


def _draw_home(p: QtGui.QPainter) -> None:
    _poly(p, [(3, 12), (12, 4), (21, 12)])
    _poly(p, [(5.5, 10.5), (5.5, 20), (18.5, 20), (18.5, 10.5)])
    _poly(p, [(10, 20), (10, 14), (14, 14), (14, 20)])


def _draw_input(p: QtGui.QPainter) -> None:
    _poly(p, [(4, 14), (4, 20), (20, 20), (20, 14)])
    p.drawLine(QtCore.QPointF(12, 3.5), QtCore.QPointF(12, 15))
    _poly(p, [(7, 10), (12, 15), (17, 10)])


def _draw_process(p: QtGui.QPainter) -> None:
    p.drawEllipse(QtCore.QRectF(3, 3, 18, 18))
    _poly(p, [(10, 8), (16, 12), (10, 16)], closed=True)


def _draw_sample_results(p: QtGui.QPainter) -> None:
    p.drawRoundedRect(QtCore.QRectF(3.5, 4.5, 17, 15), 1.5, 1.5)
    p.drawLine(QtCore.QPointF(3.5, 9.5), QtCore.QPointF(20.5, 9.5))
    p.drawLine(QtCore.QPointF(3.5, 14.5), QtCore.QPointF(20.5, 14.5))
    p.drawLine(QtCore.QPointF(9.5, 9.5), QtCore.QPointF(9.5, 19.5))


def _draw_experiment_results(p: QtGui.QPainter) -> None:
    # laboratory flask
    _poly(p, [(9.5, 3.5), (9.5, 10), (4.5, 19), (19.5, 19), (14.5, 10), (14.5, 3.5)])
    p.drawLine(QtCore.QPointF(8, 3.5), QtCore.QPointF(16, 3.5))
    p.drawLine(QtCore.QPointF(7.5, 15), QtCore.QPointF(16.5, 15))


def _draw_statistics(p: QtGui.QPainter) -> None:
    _poly(p, [(3.5, 3.5), (3.5, 20.5), (20.5, 20.5)])
    p.drawLine(QtCore.QPointF(8, 17), QtCore.QPointF(8, 12))
    p.drawLine(QtCore.QPointF(12.5, 17), QtCore.QPointF(12.5, 8))
    p.drawLine(QtCore.QPointF(17, 17), QtCore.QPointF(17, 10.5))


def _draw_annotation(p: QtGui.QPainter) -> None:
    # tag with a hole
    _poly(p, [(3.5, 4), (12.5, 4), (21, 12.5), (12.5, 21), (3.5, 12)], closed=True)
    p.drawEllipse(QtCore.QRectF(6.5, 7, 3, 3))


def _draw_network(p: QtGui.QPainter) -> None:
    nodes = [QtCore.QPointF(6, 6.5), QtCore.QPointF(18, 6), QtCore.QPointF(12, 12.5), QtCore.QPointF(5.5, 18.5), QtCore.QPointF(18.5, 18)]
    for a, b in ((0, 2), (1, 2), (2, 3), (2, 4)):
        p.drawLine(nodes[a], nodes[b])
    for node in nodes:
        p.drawEllipse(node, 2.2, 2.2)


ICON_PAINTERS: Dict[str, Callable[[QtGui.QPainter], None]] = {
    "home": _draw_home,
    "input": _draw_input,
    "process": _draw_process,
    "sample_results": _draw_sample_results,
    "experiment_results": _draw_experiment_results,
    "statistics": _draw_statistics,
    "annotation": _draw_annotation,
    "network": _draw_network,
}


def _render(icon_key: str, color: QtGui.QColor) -> QtGui.QPixmap:
    pixmap = QtGui.QPixmap(_PIXMAP_SIZE, _PIXMAP_SIZE)
    pixmap.fill(QtCore.Qt.GlobalColor.transparent)
    painter = QtGui.QPainter(pixmap)
    painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
    painter.scale(_PIXMAP_SIZE / 24.0, _PIXMAP_SIZE / 24.0)
    pen = QtGui.QPen(color, 1.8)
    pen.setCapStyle(QtCore.Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(QtCore.Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)
    painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
    ICON_PAINTERS[icon_key](painter)
    painter.end()
    return pixmap


def _blend(color: QtGui.QColor, other: QtGui.QColor, ratio: float) -> QtGui.QColor:
    """Return *color* mixed with *other* (ratio = share of *other*)."""
    return QtGui.QColor(
        round(color.red() * (1 - ratio) + other.red() * ratio),
        round(color.green() * (1 - ratio) + other.green() * ratio),
        round(color.blue() * (1 - ratio) + other.blue() * ratio),
    )


def make_panel_icon(icon_key: str, color_hex: str) -> QtGui.QIcon:
    """Icon of the given kind in the panel colour; muted while unchecked, full colour when checked/hovered."""
    color = QtGui.QColor(color_hex)
    muted = _blend(color, QtGui.QColor(ACTIVITY_BAR_COLORS["inactive_blend"]), 0.55)
    full_pixmap = _render(icon_key, color)
    muted_pixmap = _render(icon_key, muted)
    icon = QtGui.QIcon()
    icon.addPixmap(muted_pixmap, QtGui.QIcon.Mode.Normal, QtGui.QIcon.State.Off)
    icon.addPixmap(full_pixmap, QtGui.QIcon.Mode.Active, QtGui.QIcon.State.Off)
    icon.addPixmap(full_pixmap, QtGui.QIcon.Mode.Normal, QtGui.QIcon.State.On)
    icon.addPixmap(full_pixmap, QtGui.QIcon.Mode.Active, QtGui.QIcon.State.On)
    return icon


def _rgba(color_hex: str, alpha: int) -> str:
    color = QtGui.QColor(color_hex)
    return f"rgba({color.red()}, {color.green()}, {color.blue()}, {alpha})"


def panel_button_style(color_hex: str) -> str:
    """Style sheet of one activity bar button: coloured accent stripe and tint when checked."""
    return f"QToolButton {{ border: none; border-left: 3px solid transparent; background: transparent; }}QToolButton:hover {{ background: {_rgba(color_hex, 40)}; }}QToolButton:checked {{ border-left: 3px solid {color_hex}; background: {_rgba(color_hex, 60)}; }}"


def hide_dock_tab_bars_style(main_window_object_name: str) -> str:
    """Style sheet that collapses the built-in tab strip of tabbed dock widgets (the activity bar replaces it)."""
    return f"QMainWindow#{main_window_object_name} > QTabBar {{ max-height: 0px; min-height: 0px; }}QMainWindow#{main_window_object_name} > QTabBar::tab {{ height: 0px; min-height: 0px; max-height: 0px; padding: 0px; margin: 0px; border: none; }}"


class ActivityBar(QtWidgets.QToolBar):
    """Fixed vertical toolbar with one checkable icon button per dock widget.

    A button is checked while its dock widget is visible; clicking it shows and raises the dock.
    Tooltips always show the current window title of the dock.
    """

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__("Panels", parent)
        self.setObjectName("activityBar")
        self.setOrientation(QtCore.Qt.Orientation.Vertical)
        self.setMovable(False)
        self.setFloatable(False)
        self.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.PreventContextMenu)
        self.setIconSize(QtCore.QSize(ICON_SIZE, ICON_SIZE))
        self.setStyleSheet(f"QToolBar {{ background: {ACTIVITY_BAR_COLORS['background']}; border: none; spacing: 2px; padding: 0px; }}")
        self._buttons: Dict[str, QtWidgets.QToolButton] = {}

    def add_dock(self, key: str, dock: QtWidgets.QDockWidget, color_hex: str, icon_key: str) -> QtWidgets.QToolButton:
        """Add a button for *dock*, coloured with *color_hex* and showing the icon *icon_key*."""
        button = QtWidgets.QToolButton(self)
        button.setCheckable(True)
        button.setAutoRaise(True)
        button.setFixedSize(BUTTON_SIZE, BUTTON_SIZE)
        button.setIconSize(QtCore.QSize(ICON_SIZE, ICON_SIZE))
        button.setIcon(make_panel_icon(icon_key, color_hex))
        button.setStyleSheet(panel_button_style(color_hex))
        button.setToolTip(dock.windowTitle())
        button.setChecked(dock.isVisible())
        button.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.CustomContextMenu)

        dock.windowTitleChanged.connect(button.setToolTip)
        dock.visibilityChanged.connect(button.setChecked)
        button.clicked.connect(lambda _checked=False, d=dock, b=button: self._activate(d, b))
        button.customContextMenuRequested.connect(lambda pos, d=dock, b=button: self._show_context_menu(d, b, pos))

        self.addWidget(button)
        self._buttons[key] = button
        return button

    def _activate(self, dock: QtWidgets.QDockWidget, button: QtWidgets.QToolButton) -> None:
        dock.setVisible(True)
        dock.raise_()
        button.setChecked(True)

    def _show_context_menu(self, dock: QtWidgets.QDockWidget, button: QtWidgets.QToolButton, pos: QtCore.QPoint) -> None:
        main_window = self.parentWidget()
        menu = QtWidgets.QMenu(button)
        beside = menu.addAction("Show beside the other open panels")
        floating = menu.addAction("Open in separate window")
        hide = menu.addAction("Hide panel")
        hide.setEnabled(dock.isVisible())
        chosen = menu.exec(button.mapToGlobal(pos))
        if chosen is beside and isinstance(main_window, QtWidgets.QMainWindow):
            others = [d for d in main_window.findChildren(QtWidgets.QDockWidget) if d is not dock and d.isVisible() and not d.isFloating() and d.parentWidget() is main_window]
            dock.setFloating(False)
            if others:
                main_window.splitDockWidget(others[0], dock, QtCore.Qt.Orientation.Horizontal)
            dock.setVisible(True)
            dock.raise_()
        elif chosen is floating:
            dock.setFloating(True)
            dock.setVisible(True)
        elif chosen is hide:
            dock.setVisible(False)
