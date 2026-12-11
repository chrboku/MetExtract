"""Spectrum comparator window.

Compares two MS/MS spectra (given by their spectrum identifiers) in a mirror plot and scores them with the
similarity algorithms of matchms.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
from PySide6 import QtCore, QtWidgets

from ..MSMS import spectrumComparison as sc
from .intensityScale import SCALE_LINEAR, SCALE_LOG2, SCALE_SQRT, apply_intensity_scale
from .plotPopup import attach_plot_popup

COLOR_A = "dodgerblue"
COLOR_B = "firebrick"
FAINT_ALPHA = 0.2
HOVER_PIXELS = 6
Y_SCALES = [SCALE_LINEAR, SCALE_SQRT, SCALE_LOG2]
SLOT_A, SLOT_B = 0, 1


class _Peaks:
    """Fragments of one plotted spectrum with their category."""

    def __init__(self, side: int, mz: np.ndarray, rel: np.ndarray, matched: np.ndarray):
        self.side = side
        self.sign = 1.0 if side == SLOT_A else -1.0
        self.mz = mz
        self.rel = rel
        self.matched = matched


class SpectrumComparatorWindow(QtWidgets.QWidget):
    """Non-modal window with two spectrum identifier inputs, a mirror plot and a scoring panel."""

    def __init__(self, resolver: Callable[[str], sc.SpectrumData], parent: Optional[QtWidgets.QWidget] = None):
        """
        Args:
            resolver (Callable[[str], sc.SpectrumData]): Returns the spectrum of an identifier, raises ValueError
                with a user readable message if it cannot be found.
            parent (Optional[QtWidgets.QWidget]): Parent widget.
        """
        super().__init__(parent, QtCore.Qt.WindowType.Window)
        self.setWindowTitle("Spectrum comparator")
        self.resize(1250, 780)
        self._resolver = resolver
        self._spectra: List[Optional[sc.SpectrumData]] = [None, None]
        self._peaks: List[_Peaks] = []
        self._pins: set = set()
        self._hover_key: Optional[Tuple[int, int]] = None
        self._hover_artists: List[Any] = []
        self._keep_xlim = False

        root = QtWidgets.QHBoxLayout(self)
        splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        root.addWidget(splitter)
        splitter.addWidget(self._build_control_panel())
        splitter.addWidget(self._build_plot_panel())
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([430, 820])

        self._redraw()

    # ------------------------------------------------------------------ UI construction
    def _build_control_panel(self) -> QtWidgets.QWidget:
        panel = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)

        spectra_box = QtWidgets.QGroupBox("Spectra (USI)")
        spectra_layout = QtWidgets.QGridLayout(spectra_box)
        self._usi_edits: List[QtWidgets.QLineEdit] = []
        self._info_labels: List[QtWidgets.QLabel] = []
        for slot, (name, color) in enumerate((("A (top)", COLOR_A), ("B (bottom)", COLOR_B))):
            label = QtWidgets.QLabel(f"<b style='color:{color}'>{name}</b>")
            edit = QtWidgets.QLineEdit()
            edit.setPlaceholderText("mzspec:MetExtract:<file name>:scan:<id>")
            edit.returnPressed.connect(lambda s=slot: self.load_slot(s))
            button = QtWidgets.QPushButton("Load")
            button.clicked.connect(lambda _checked=False, s=slot: self.load_slot(s))
            info = QtWidgets.QLabel()
            info.setWordWrap(True)
            spectra_layout.addWidget(label, slot * 2, 0)
            spectra_layout.addWidget(edit, slot * 2, 1)
            spectra_layout.addWidget(button, slot * 2, 2)
            spectra_layout.addWidget(info, slot * 2 + 1, 1, 1, 2)
            self._usi_edits.append(edit)
            self._info_labels.append(info)
        swap = QtWidgets.QPushButton("Swap A and B")
        swap.clicked.connect(self._swap)
        spectra_layout.addWidget(swap, 4, 1, 1, 2)
        layout.addWidget(spectra_box)

        plot_box = QtWidgets.QGroupBox("Display")
        plot_form = QtWidgets.QFormLayout(plot_box)
        self._scale_combo = QtWidgets.QComboBox()
        self._scale_combo.addItems(Y_SCALES)
        self._scale_combo.currentIndexChanged.connect(lambda _i: self._redraw())
        plot_form.addRow("Intensity axis:", self._scale_combo)
        self._min_intensity_spin = QtWidgets.QDoubleSpinBox()
        self._min_intensity_spin.setRange(0.0, 100.0)
        self._min_intensity_spin.setDecimals(2)
        self._min_intensity_spin.setSuffix(" %")
        self._min_intensity_spin.setToolTip("Fragments below this percentage of the most abundant fragment of their spectrum are ignored (plot and scores)")
        self._min_intensity_spin.valueChanged.connect(lambda _v: self._update())
        plot_form.addRow("Min. rel. intensity:", self._min_intensity_spin)
        highlight_row = QtWidgets.QHBoxLayout()
        self._highlight_checks = {}
        for key, text in (("matching", "Matching"), ("unique_a", "Unique to A"), ("unique_b", "Unique to B")):
            check = QtWidgets.QCheckBox(text)
            check.toggled.connect(lambda _c: self._redraw())
            highlight_row.addWidget(check)
            self._highlight_checks[key] = check
        plot_form.addRow("Highlight:", highlight_row)
        highlight_hint = QtWidgets.QLabel("Highlighted fragments are drawn normally, all others faint. Nothing checked: all fragments normal.")
        highlight_hint.setWordWrap(True)
        plot_form.addRow(highlight_hint)
        clear_pins = QtWidgets.QPushButton("Clear pinned m/z values")
        clear_pins.clicked.connect(self._clear_pins)
        plot_form.addRow(clear_pins)
        layout.addWidget(plot_box)

        score_box = QtWidgets.QGroupBox("Scoring (all matchms algorithms)")
        score_layout = QtWidgets.QVBoxLayout(score_box)
        form = QtWidgets.QFormLayout()
        self._param_spins: Dict[str, QtWidgets.QDoubleSpinBox] = {}
        for name, label, default, minimum, maximum, step, tooltip in (
            ("tolerance", "m/z tolerance (Da):", 0.01, 0.0001, 10.0, 0.005, "Fragments closer than this are matching (scores and highlighting)"),
            ("mz_power", "m/z power:", 0.0, 0.0, 10.0, 0.1, "Weights fragments by m/z^power (cosine algorithms)"),
            ("intensity_power", "Intensity power:", 1.0, 0.0, 10.0, 0.1, "Weights fragments by intensity^power (cosine and binned algorithms)"),
            ("bin_width", "Bin width (Da):", 1.0, 0.0001, 100.0, 0.5, "Width of the m/z bins of BinnedEmbeddingSimilarity"),
        ):
            spin = QtWidgets.QDoubleSpinBox()
            spin.setDecimals(4)
            spin.setRange(minimum, maximum)
            spin.setSingleStep(step)
            spin.setValue(default)
            spin.setToolTip(tooltip)
            spin.valueChanged.connect(lambda _v: self._update())
            form.addRow(label, spin)
            self._param_spins[name] = spin
        score_layout.addLayout(form)
        self._score_table = QtWidgets.QTableWidget(0, 3)
        self._score_table.setHorizontalHeaderLabels(["Algorithm", "Score", "Matches"])
        self._score_table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self._score_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self._score_table.verticalHeader().setVisible(False)
        self._score_table.horizontalHeader().setStretchLastSection(True)
        score_layout.addWidget(self._score_table, 1)
        layout.addWidget(score_box, 1)

        explained_box = QtWidgets.QGroupBox("Intensity explained by fragments")
        explained_layout = QtWidgets.QVBoxLayout(explained_box)
        self._explained_text = QtWidgets.QPlainTextEdit()
        self._explained_text.setReadOnly(True)
        self._explained_text.setFixedHeight(70)
        explained_layout.addWidget(self._explained_text)
        layout.addWidget(explained_box)

        if not sc.ALGORITHMS:
            self._score_table.setToolTip("matchms is not available in this environment; spectra can only be plotted.")
        return panel

    def _build_plot_panel(self) -> QtWidgets.QWidget:
        panel = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        self._fig = Figure((6.0, 5.0), dpi=80, facecolor="white")
        self._canvas = FigureCanvas(self._fig)
        self._toolbar = NavigationToolbar(self._canvas, self)
        attach_plot_popup(self._canvas, self._toolbar)
        layout.addWidget(self._canvas, 1)
        self._canvas.mpl_connect("motion_notify_event", self._on_hover)
        self._canvas.mpl_connect("button_press_event", self._on_click)
        self._canvas.mpl_connect("axes_leave_event", lambda _e: self._set_hover(None))
        hint = QtWidgets.QLabel("Hover a fragment for details, click it to pin (or unpin) its m/z value. Right-click the plot for the toolbar.")
        hint.setStyleSheet("color: gray")
        layout.addWidget(hint)
        return panel

    # ------------------------------------------------------------------ spectra
    def set_usi(self, slot: int, usi: str) -> None:
        """Puts an identifier into a slot (0 = A, 1 = B) and loads it."""
        self._usi_edits[slot].setText(usi)
        self.load_slot(slot)

    def load_slot(self, slot: int) -> None:
        """Resolves the identifier typed into a slot and updates the plot."""
        usi = self._usi_edits[slot].text().strip()
        if not usi:
            self._spectra[slot] = None
            self._info_labels[slot].setText("")
        else:
            try:
                spectrum = self._resolver(usi)
            except ValueError as exc:
                self._spectra[slot] = None
                self._info_labels[slot].setText(f"<span style='color:firebrick'>{exc}</span>")
                self._update()
                return
            self._spectra[slot] = spectrum
            self._info_labels[slot].setText(spectrum.description)
        self._pins = {pin for pin in self._pins if pin[0] != slot}
        self._keep_xlim = False
        self._update()

    def _swap(self) -> None:
        texts = [edit.text() for edit in self._usi_edits]
        self._usi_edits[0].setText(texts[1])
        self._usi_edits[1].setText(texts[0])
        self._spectra.reverse()
        infos = [label.text() for label in self._info_labels]
        self._info_labels[0].setText(infos[1])
        self._info_labels[1].setText(infos[0])
        self._pins = {(1 - side, mz) for side, mz in self._pins}
        self._keep_xlim = False
        self._update()

    def _current_spectra(self) -> List[Optional[sc.SpectrumData]]:
        pct = self._min_intensity_spin.value()
        return [s.filtered(pct) if s is not None else None for s in self._spectra]

    # ------------------------------------------------------------------ scoring
    def _shared_parameters(self) -> Dict[str, float]:
        return {name: spin.value() for name, spin in self._param_spins.items()}

    def _score_all(self) -> None:
        """Scores the two spectra with every algorithm and fills the score table."""
        spec_a, spec_b = self._current_spectra()
        self._score_table.setRowCount(0)
        if spec_a is None or spec_b is None:
            return
        shared = self._shared_parameters()
        self._score_table.setRowCount(len(sc.ALGORITHMS))
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        try:
            for row, (name, algorithm) in enumerate(sc.ALGORITHMS.items()):
                score, matches, error = sc.score_pair(algorithm, shared, spec_a, spec_b)
                items = [
                    QtWidgets.QTableWidgetItem(name),
                    QtWidgets.QTableWidgetItem(f"{score:.4f}" if score is not None else "failed"),
                    QtWidgets.QTableWidgetItem(str(matches) if matches is not None else ""),
                ]
                if score is None:
                    items[1].setToolTip(error)
                for col, item in enumerate(items):
                    self._score_table.setItem(row, col, item)
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        self._score_table.resizeColumnsToContents()

    def _update_explained_intensity(self, spectra: List[Optional[sc.SpectrumData]], matched: List[Optional[np.ndarray]]) -> None:
        lines = []
        for name, spectrum, mask in zip(("A (top)", "B (bottom)"), spectra, matched):
            if spectrum is None:
                lines.append(f"{name}: no spectrum loaded")
            elif spectra[0] is None or spectra[1] is None:
                lines.append(f"{name}: load the other spectrum to compare")
            else:
                matching, unique = sc.intensity_explained(spectrum, mask)
                lines.append(f"{name}: {matching:.1f} % matching ({int(mask.sum())} fragment(s)), {unique:.1f} % unique ({int((~mask).sum())} fragment(s))")
        self._explained_text.setPlainText("\n".join(lines))

    # ------------------------------------------------------------------ plotting
    def _update(self) -> None:
        if not hasattr(self, "_explained_text"):
            return
        self._score_all()
        self._redraw()

    def _redraw(self) -> None:
        if not hasattr(self, "_fig"):
            return
        old_xlim = self._ax.get_xlim() if self._keep_xlim and getattr(self, "_ax", None) is not None else None
        self._hover_artists = []
        self._hover_key = None
        self._fig.clear()
        self._ax = ax = self._fig.add_subplot(111)
        spectra = self._current_spectra()
        both = spectra[0] is not None and spectra[1] is not None
        if both:
            matched = list(sc.match_fragments(spectra[0], spectra[1], self._param_spins["tolerance"].value()))
        else:
            matched = [np.zeros(s.mz.size, dtype=bool) if s is not None else None for s in spectra]
        self._update_explained_intensity(spectra, matched)

        highlight_matching = self._highlight_checks["matching"].isChecked()
        highlight_unique = [self._highlight_checks["unique_a"].isChecked(), self._highlight_checks["unique_b"].isChecked()]
        any_highlight = highlight_matching or any(highlight_unique)

        self._peaks = []
        for side, (spectrum, color) in enumerate(zip(spectra, (COLOR_A, COLOR_B))):
            if spectrum is None or spectrum.mz.size == 0:
                continue
            peaks = _Peaks(side, spectrum.mz, spectrum.relative_intensity(), matched[side])
            self._peaks.append(peaks)
            if any_highlight and both:
                emphasised = (peaks.matched & highlight_matching) | (~peaks.matched & highlight_unique[side])
            else:
                emphasised = np.ones(peaks.mz.size, dtype=bool)
            for mask, alpha, width in ((~emphasised, FAINT_ALPHA, 1.0), (emphasised, 1.0, 1.6)):
                if mask.any():
                    ax.vlines(peaks.mz[mask], 0, peaks.sign * peaks.rel[mask], colors=color, linewidth=width, alpha=alpha)

        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xlabel("m/z")
        ax.set_ylabel("Relative intensity (%, each spectrum scaled to its most abundant fragment)")
        ax.grid(True, alpha=0.2)
        limit = 110.0
        ax.set_ylim(-limit, limit)
        if self._peaks:
            low = min(p.mz.min() for p in self._peaks)
            high = max(p.mz.max() for p in self._peaks)
            pad = max((high - low) * 0.05, 1.0)
            ax.set_xlim(low - pad, high + pad)
        if old_xlim is not None:
            ax.set_xlim(old_xlim)
        apply_intensity_scale(ax, self._scale_combo.currentText(), absolute_labels=True)
        ax.set_ylim(-limit, limit)
        ax.text(0.01, 0.98, "A", transform=ax.transAxes, color=COLOR_A, fontweight="bold", va="top")
        ax.text(0.01, 0.02, "B", transform=ax.transAxes, color=COLOR_B, fontweight="bold", va="bottom")
        self._keep_xlim = True

        for side, mz in sorted(self._pins):
            peaks = next((p for p in self._peaks if p.side == side), None)
            if peaks is None:
                continue
            index = np.flatnonzero(peaks.mz == mz)
            if index.size:
                self._annotate(peaks, int(index[0]), pinned=True)
        self._fig.tight_layout()
        self._canvas.draw_idle()

    def _annotate(self, peaks: _Peaks, index: int, pinned: bool, text: Optional[str] = None) -> Any:
        mz, height = float(peaks.mz[index]), float(peaks.rel[index]) * peaks.sign
        offset = (0, 4) if peaks.sign > 0 else (0, -4)
        if pinned:
            return self._ax.annotate(
                f"{mz:.4f}",
                xy=(mz, height),
                xytext=offset,
                textcoords="offset points",
                ha="center",
                va="bottom" if peaks.sign > 0 else "top",
                fontsize=8,
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#888888", alpha=0.9),
                zorder=9,
            )
        return self._ax.annotate(
            text,
            xy=(mz, height),
            xytext=(10, 10 if peaks.sign > 0 else -10),
            textcoords="offset points",
            va="bottom" if peaks.sign > 0 else "top",
            fontsize=9,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="lightyellow", edgecolor="#aaaaaa", alpha=0.95),
            zorder=10,
        )

    # ------------------------------------------------------------------ interaction
    def _find_fragment(self, event: Any) -> Optional[Tuple[_Peaks, int]]:
        """Returns the fragment whose stem is within a few pixels of the mouse."""
        if event.inaxes is not self._ax or event.x is None:
            return None
        transform = self._ax.transData.transform
        best: Optional[Tuple[float, _Peaks, int]] = None
        for peaks in self._peaks:
            x_pixels = transform(np.column_stack([peaks.mz, np.zeros_like(peaks.mz)]))[:, 0]
            base_pixels = transform(np.column_stack([peaks.mz, np.zeros_like(peaks.mz)]))[:, 1]
            top_pixels = transform(np.column_stack([peaks.mz, peaks.sign * peaks.rel]))[:, 1]
            low = np.minimum(base_pixels, top_pixels) - HOVER_PIXELS
            high = np.maximum(base_pixels, top_pixels) + HOVER_PIXELS
            candidates = np.flatnonzero((np.abs(x_pixels - event.x) <= HOVER_PIXELS) & (event.y >= low) & (event.y <= high))
            for index in candidates:
                distance = abs(float(x_pixels[index]) - event.x)
                if best is None or distance < best[0]:
                    best = (distance, peaks, int(index))
        return None if best is None else (best[1], best[2])

    def _fragment_text(self, peaks: _Peaks, index: int) -> str:
        spectra = self._current_spectra()
        other = spectra[1 - peaks.side]
        if other is None:
            category = ""
        else:
            category = "\nmatched in other spectrum" if peaks.matched[index] else f"\nunique to {'A' if peaks.side == SLOT_A else 'B'}"
        return f"m/z {peaks.mz[index]:.4f}\nrel. intensity {peaks.rel[index]:.1f} %{category}"

    def _set_hover(self, key: Optional[Tuple[int, int]]) -> None:
        if key == self._hover_key:
            return
        for artist in self._hover_artists:
            try:
                artist.remove()
            except Exception:
                pass
        self._hover_artists = []
        self._hover_key = key
        if key is not None:
            peaks = next(p for p in self._peaks if p.side == key[0])
            index = key[1]
            color = COLOR_A if peaks.side == SLOT_A else COLOR_B
            self._hover_artists.append(self._ax.vlines(peaks.mz[index], 0, peaks.sign * peaks.rel[index], colors=color, linewidth=4.5, zorder=5))
            self._hover_artists.append(self._annotate(peaks, index, pinned=False, text=self._fragment_text(peaks, index)))
        self._canvas.draw_idle()

    def _on_hover(self, event: Any) -> None:
        found = self._find_fragment(event)
        self._set_hover(None if found is None else (found[0].side, found[1]))

    def _on_click(self, event: Any) -> None:
        if event.button != 1 or getattr(self._toolbar, "mode", ""):
            return
        found = self._find_fragment(event)
        if found is None:
            return
        peaks, index = found
        pin = (peaks.side, float(peaks.mz[index]))
        self._pins.symmetric_difference_update({pin})
        self._redraw()
        self._hover_key = None
        self._set_hover((peaks.side, index))

    def _clear_pins(self) -> None:
        self._pins.clear()
        self._redraw()
