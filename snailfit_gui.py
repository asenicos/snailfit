# -*- coding: utf-8 -*-
"""
GUI for the snailfit electrophysiology pipeline (Qt6: PySide6 or PyQt6).

Requires (install once):
    pip install numpy scipy matplotlib pyabf PySide6

Run with ``snailfit.py`` in the same folder as this file:
    python snailfit_gui.py

Screens / controls
-------------------
  * Upload ABF     load a .abf file and run the pipeline on it: APs detected
                      once per sweep (find_all_aps), then rise/decay taus +
                      AHP + ISI attached per spike (calculate_ap_tau /
                      calculate_ahp_parameters). Shows every analyzed sweep in
                      a waterfall view with all detected spikes marked.
  * Marker regions  editable steady-state and tau-calculation windows. They
                      are written into the pipeline module constants, so the
                      passive-property calculation uses them as well; they are
                      drawn as shaded bands on the waterfall.
  * AP Browser     Previous / Next arrows step through every detected spike,
                      showing its figure plus all measured parameters, and a
                      sweep combo to jump between sweeps.
  * Passive        single-exponential fit of the passive membrane response for
                      any chosen sweep number, with Rin / Cm / tau readouts.
  * Options…       detection thresholds, excluded sweeps, cell id/condition,
                      figure DPI. Applied live; a loaded file is re-analyzed.
  * Save Figures   waterfall + all-AP summary grid + mean-AP overlay
                      (+ a figure of the currently displayed spike).
  * Save CSV       master per-AP table (same layout as save_results_to_csv).

All computation runs in a background QThread; the window stays responsive and
progress is shown in the status bar. Figures saved to disk are written by the
pipeline's own plotting code with interactive display disabled, so nothing
blocks the GUI.
"""
from __future__ import annotations

import os
import sys
import csv
import contextlib
import traceback

import numpy as np

# --------------------------------------------------------------- Qt binding --
try:
    from PySide6 import QtCore, QtWidgets
except ImportError:
    try:
        from PyQt6 import QtCore, QtWidgets
    except ImportError:
        raise SystemExit("Qt not found. Install with:  pip install PySide6")

Signal = QtCore.Signal
QThread = QtCore.QThread

import matplotlib
matplotlib.use("QtAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import (
    FigureCanvasQTAgg as FigureCanvas,
)

# ------------------------------------------------ pipeline module import ------
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    import snailfit as sf
except ModuleNotFoundError:
    raise SystemExit(
        "snailfit.py not found next to this GUI file. "
        "Put both files in the same folder and run again.")

# ------------------------------------------------------------ shared tables ---
AP_DISPLAY_ORDER = [
    ("resting_baseline", "Resting baseline", "mV"),
    ("local_baseline", "Local baseline", "mV"),
    ("threshold_voltage", "Threshold V", "mV"),
    ("threshold_time", "Threshold t", "ms"),
    ("threshold20_voltage", "Threshold(20) V", "mV"),
    ("threshold20_time", "Threshold(20) t", "ms"),
    ("peak_voltage", "Peak V", "mV"),
    ("peak_time", "Peak t", "ms"),
    ("amplitude", "Amplitude", "mV"),
    ("rise_time", "Rise time", "ms"),
    ("rise_tau_10_90", "Tau rise 10-90%", "ms"),
    ("rise_tau_20_80", "Tau rise 20-80%", "ms"),
    ("rise_tau_50_90", "Tau rise 50-90%", "ms"),
    ("decay_tau_90_50", "Tau decay 90-50%", "ms"),
    ("decay_tau_90_10", "Tau decay 90-10%", "ms"),
    ("half_width", "Half width", "ms"),
    ("width_20", "Width @20%", "ms"),
    ("fall_time", "Fall time to half", "ms"),
    ("max_dvdt", "Max dV/dt", "mV/ms"),
    ("min_dvdt", "Min dV/dt", "mV/ms"),
    ("time_to_half_rise", "t to half rise", "ms"),
    ("time_to_max_rise_slope", "t max rise slope", "ms"),
    ("time_to_max_decay_slope", "t max decay slope", "ms"),
    ("area_under_ap", "Area under AP", "mV*ms"),
    ("baseline_to_baseline_area", "B2B area", "mV*ms"),
    ("ahp_found", "AHP found", ""),
    ("ahp_min_voltage", "AHP min V", "mV"),
    ("ahp_min_time", "AHP min t", "ms"),
    ("ahp_amplitude", "AHP amplitude", "mV"),
    ("peak_to_ahp_amplitude", "Peak->AHP amp", "mV"),
    ("ahp_latency", "AHP latency", "ms"),
    ("threshold_to_ahp_latency", "Thr->AHP latency", "ms"),
    ("apd20", "APD20 (peak->AHP min)", "ms"),
    ("apd50", "APD50 (peak->AHP min)", "ms"),
    ("apd90", "APD90 (peak->AHP min)", "ms"),
    ("ahp_duration", "AHP duration", "ms"),
    ("ahp_return_time", "AHP return t", "ms"),
    ("total_ap_duration", "Total AP duration", "ms"),
    ("ahp_area", "AHP area", "mV*ms"),
    ("ahp_recovery_speed", "Recovery speed", "mV/ms"),
    ("ahp_max_recovery_dvdt", "Max recovery dV/dt", "mV/ms"),
    ("ahp_recovery_tau", "Recovery tau", "ms"),
    ("isi_ms", "ISI", "ms"),
]

PASSIVE_DISPLAY_ORDER = [
    ("tau_ms", "Tau (fit)", "ms"),
    ("rin_MOhm", "Input resistance R_in", "MOhm"),
    ("cm_nF", "Membrane capacitance C_m", "nF"),
    ("A_mV", "Fit amplitude A", "mV"),
    ("C_mV", "Fit offset C", "mV"),
    ("dv_mV", "dV (steady - baseline)", "mV"),
    ("di_nA", "dI", "nA"),
]

_NO_CHANNEL = 999    # combo data value meaning "no current channel"

fmt = sf._fmt        # console-safe number formatting, straight from pipeline


class MplCanvas(QtWidgets.QFrame):
    """Embeddable matplotlib widget: one figure, one axis."""

    def __init__(self, fig_w=7.0, fig_h=4.5):
        super().__init__()
        self.fig = Figure(figsize=(fig_w, fig_h), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvas(self.fig)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.canvas)

    def refresh(self):
        self.canvas.draw()


class _LogSink:
    """Minimal sys.stdout stand-in: forwards every write() to a Signal so the
    pipeline's own print() calls (find_all_aps debug lines, ISI summary,
    first-AP annotation) end up in the GUI log panel instead of the console."""

    def __init__(self, emit):
        self._emit = emit

    def write(self, s):
        if s:
            try:
                self._emit(s)
            except Exception:
                pass
        return len(s)


class _Quiet:
    """sys.stdout stand-in that discards everything (used when 'details' is off).
    Progress and status are signal-driven, so they still show up."""

    def write(self, s):
        return len(s or "")


# =========================================================== analysis thread ==
class AnalysisWorker(QThread):
    """Runs the pipeline off the GUI thread. Per sweep: find_all_aps ->
    calculate_ap_tau + calculate_ahp_parameters, then ISI/accommodation stats.
    Mirrors sf.process_all_sweeps() so every downstream function (figures,
    CSV export) sees exactly the dicts it expects."""

    progress = Signal(int, str)
    finished_ok = Signal(object)      # {'results': [...], 'stats': {...}}
    failed = Signal(str)
    log_line = Signal(str)            # one line of redirected pipeline output

    def __init__(self, abf, detect_opts: dict | None = None,
                 filename: str = "results", out_dir: str = os.getcwd(),
                 v_channel: int = 0, i_channel: int | None = None,
                 ahp_kw: dict | None = None, debug_flag: bool = False):
        super().__init__()
        self.abf = abf
        self._opts = dict(detect_opts or {})
        self.filepath = filename        # CSV names of the first-AP trace
        self.out_dir = out_dir          # output folder for that trace
        self.v_channel = v_channel      # voltage recording channel
        self.i_channel = i_channel      # current recording channel (None ok)
        self._ahp_kw = dict(ahp_kw or {})   # kwargs for calculate_ahp_parameters
        self.debug_flag = debug_flag    # find_all_aps debug -> log panel
        self._stop = False

    def stop(self):
        self._stop = True

    def run(self):
        old_stdout = sys.stdout
        # every pipeline print lands in the log panel only when 'details' is on;
        # progress/status updates are signal-driven and always shown
        sys.stdout = (_LogSink(self.log_line.emit) if self.debug_flag
                      else _Quiet())
        try:
            if self.abf is None or not hasattr(self.abf, "sweepList"):
                raise RuntimeError(
                    "ABF object is None or has no sweepList — the file was "
                    "not loaded correctly")
            n_sweeps = max(len(self.abf.sweepList), 1)
            results: list[dict] = []
            for k, sn in enumerate(self.abf.sweepList):
                if self._stop:
                    return
                if sn in sf.EXCLUDED_SWEEPS:
                    self.progress.emit(int(100 * (k + 1) / n_sweeps),
                                        f"skip sweep {sn} (excluded)")
                    continue
                time_, voltage = sf._read_sweep(self.abf, sn, self.v_channel)
                aps = sf.find_all_aps(time_, voltage,
                                       dvdt_min=sf.DVDT_THRESHOLD,
                                       debug=self.debug_flag, **self._opts)
                for i, ap in enumerate(aps):
                    nxt = aps[i + 1] if i + 1 < len(aps) else None
                    npt = nxt["peak_time"] if nxt is not None else None
                    ap.update(sf.calculate_ap_tau(time_, voltage, ap,
                                                   next_peak_time=npt))
                    ap.update(sf.calculate_ahp_parameters(
                        time_, voltage, ap, next_peak_time=npt, next_ap=nxt,
                        **self._ahp_kw))
                    if i > 0:
                        ap["isi_ms"] = float(ap["peak_time"] -
                                             aps[i - 1]["peak_time"])
                results.append({"sweep_number": sn, "ap_data": aps,
                                "num_aps": len(aps), "time": time_,
                                "voltage": voltage})
                self.progress.emit(int(100 * (k + 1) / n_sweeps),
                                   f"sweep {sn}: {len(aps)} spike(s)")

            stats = sf.calculate_accommodation_and_isi(results)
            try:
                # one file-level annotation: |mean steady-state current| of the
                # first-AP sweep (same as STEP 2 of snailfit main()); its trace
                # CSV lands in the output folder like every other figure
                sf.add_first_ap_steady_state_current(
                    self.abf, results,
                    filename=self.filepath, path=self.out_dir)
            except Exception:
                pass
            self.finished_ok.emit({"results": results, "stats": stats})
        except Exception:
            tb = traceback.format_exc()
            print("[snailfit-gui] analysis failed:\n", tb, file=sys.stderr)
            self.failed.emit(tb)
        finally:
            sys.stdout = old_stdout


# =============================================================== CSV import ==
class CsvABF:
    """Minimal ABF-like object for CSV inputs: first column = time, remaining
    columns = channels; blank-line-separated blocks become separate sweeps.
    Values are used as-is (no unit rescaling)."""

    def __init__(self, blocks):
        self.blocks = blocks      # [(time_array, [channel arrays...]), ...]
        self.sweepList = list(range(len(blocks)))
        nch = max(len(cols) for _, cols in self.blocks)
        self.channelNames = [f"Channel {i}" for i in range(nch)]
        self._t, self._y = blocks[0][0], blocks[0][1][0]

    def setSweep(self, sweepNumber, channel=0):
        t, cols = self.blocks[int(sweepNumber)]
        self._t = t
        self._y = cols[min(int(channel), len(cols) - 1)]

    @property
    def sweepX(self):
        return self._t

    @property
    def sweepY(self):
        return self._y


def _parse_csv(path):
    """Parse CSV/TSV/TXT where the first column is time and the remaining
    columns are channels; blank lines separate sweeps. Raises ValueError with
    a readable message on bad input."""
    rows_acc, blocks = [], []

    def flush():
        if rows_acc:
            times = np.array([r[0] for r in rows_acc], dtype=float)
            ncols = len(rows_acc[0][1])
            cols = [np.array([r[1][i] for r in rows_acc], dtype=float)
                    for i in range(ncols)]
            blocks.append((times, cols))

    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row or all(not v.strip() for v in row):
                flush(); rows_acc.clear()
                continue
            try:
                t0 = float(row[0])
            except ValueError:
                if rows_acc or blocks:
                    raise ValueError(
                        f"Non-numeric time value '{row[0]}' in column 1")
                continue                     # header row at top: skip
            vals = [float(v) for v in row[1:] if v.strip() != ""]
            if not vals:
                raise ValueError("File has a time column but no channel columns")
            rows_acc.append((t0, vals))
    flush()
    if not blocks:
        raise ValueError("No numeric data found in the file")
    return blocks


# ================================================================== main window
class MainWindow(QtWidgets.QMainWindow):

    # ------------------------------------------------------------------ setup --
    def __init__(self):
        super().__init__(windowTitle="SnailFit GUI")
        self.abf = None
        self.abf_path: str | None = None
        self.results: list[dict] = []     # per-sweep result dicts (worker)
        self.stats: dict = {}             # global ISI stats
        self.ap_list: list[tuple[int, int]] = []   # (sweep_idx, ap_idx)
        self.cur_ap = -1                  # index into ap_list
        self.passive_props: dict = {}     # last passive measurement (CSV cols)
        self.out_dir = os.getcwd()       # output folder for figures / CSV
        self.worker: AnalysisWorker | None = None
        self._detect_opts: dict = {}      # extras passed to find_all_aps
        self._ahp_opts: dict = {}         # kwargs for calculate_ahp_parameters
        self._v_ch: int | None = None     # selected voltage channel
        self._i_ch: int | None = None     # selected current channel (None ok)
        self._raw: dict = {}              # {sweep_no: (time, voltage)} before detection
        self._options_dlg: QtWidgets.QDialog | None = None   # non-modal options window
        self._mean_cv: MplCanvas | None = None    # canvas of the Mean AP dialog
        self._time_coef_before_csv: float | None = None  # coef saved by CSV import
        self._markers_applied = False     # gates the overview marker bands:
        # hidden while no current channel is selected AND 'Apply markers'
        # has not been pressed this session; shown otherwise

        self._build_ui()
        self.update_out_lbl()

    def _build_ui(self):
        top = QtWidgets.QHBoxLayout()
        self.btn_upload = QtWidgets.QPushButton("Load ABF")
        self.btn_upload.setToolTip(
            "Open an .abf file; raw voltage traces show immediately, "
            "detection runs when you press 'Detect APs'")
        self.btn_upload.clicked.connect(self.choose_abf)

        self.btn_loadcsv = QtWidgets.QPushButton("Load CSV")
        self.btn_loadcsv.setToolTip(
            "Import plain-text data: first column = time, remaining columns "
            "= channels; blank lines separate sweeps")
        self.btn_loadcsv.clicked.connect(self.load_csv)
        self.btn_options = QtWidgets.QPushButton("Options…")
        self.btn_options.clicked.connect(self.show_options)
        self.btn_savefig = QtWidgets.QPushButton("Save Figures")
        self.btn_savefig.clicked.connect(self.save_figures)
        self.btn_savecsv = QtWidgets.QPushButton("Save CSV")
        self.btn_savecsv.clicked.connect(self.save_csv)
        for b in (self.btn_upload, self.btn_loadcsv, self.btn_options,
                  self.btn_savefig, self.btn_savecsv):
            top.addWidget(b)

        self.out_lbl = QtWidgets.QLabel()
        top.addStretch(2)
        out_btn = QtWidgets.QPushButton("…")
        out_btn.setFixedWidth(30)
        out_btn.clicked.connect(self.choose_outdir)
        top.addWidget(self.out_lbl)
        top.addWidget(out_btn)

        tabs = QtWidgets.QTabWidget()
        tabs.addTab(self._build_sweeps_tab(), "Sweeps & APs")
        tabs.addTab(self._build_ap_tab(), "AP Browser")
        tabs.addTab(self._build_passive_tab(), "Passive Properties")

        central = QtWidgets.QWidget(self)
        cl = QtWidgets.QVBoxLayout(central)
        cl.setContentsMargins(6, 4, 6, 6)
        cl.addLayout(top)
        cl.addWidget(tabs)
        self.setCentralWidget(central)

    def _status(self, msg):
        self.statusBar().showMessage(msg)

    def _set_running(self, running):
        """Show / hide the hourglass and reset progress while an analysis runs."""
        if not hasattr(self, "busy_timer"):
            return
        if running:
            try:
                self.prog.setValue(0)
            except Exception:
                pass
            self._busy_idx = 0
            self.busy_lbl.setText("◐")
            self.busy_timer.start()
        else:
            try:
                self.busy_timer.stop()
            except Exception:
                pass
            try:
                self.prog.setValue(100)
            except Exception:
                pass
            self.busy_lbl.setText("")

    def _spin_busy(self):
        """Frame animation for the hourglass while detection runs."""
        self._busy_idx = (self._busy_idx + 1) % 4
        self.busy_lbl.setText("◐◑●○"[self._busy_idx])

    # ------------------------------------------------ tab 1: sweeps + markers --
    def _build_sweeps_tab(self):
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)

        # ---- channel selection (first screen) --------------------------------
        ch_row = QtWidgets.QHBoxLayout()
        self.combo_vch = QtWidgets.QComboBox()
        self.combo_vch.setToolTip("Voltage recording channel (dV/dt, APs)")
        self.combo_ich = QtWidgets.QComboBox()
        self.combo_ich.setToolTip(
            "Current recording channel (steady-state current, passive "
            "properties); '— none —' disables both")
        ch_row.addWidget(QtWidgets.QLabel("Voltage channel"))
        ch_row.addWidget(self.combo_vch)
        ch_row.addWidget(QtWidgets.QLabel("Current channel"))
        ch_row.addWidget(self.combo_ich)
        ch_apply = QtWidgets.QPushButton("Apply channels")
        ch_apply.clicked.connect(self.apply_channels)
        ch_row.addWidget(ch_apply)
        lay.addLayout(ch_row)

        # ---- detection button + live feedback ----------------------------------
        det_row = QtWidgets.QHBoxLayout()
        self.btn_detect = QtWidgets.QPushButton("Detect APs")
        self.btn_detect.clicked.connect(self.start_analysis)
        det_row.addWidget(self.btn_detect)

        self.prog = QtWidgets.QProgressBar()
        self.prog.setRange(0, 100); self.prog.setValue(0)
        self.prog.setMaximumWidth(200)
        self.prog.setToolTip("Detection progress across sweeps")
        det_row.addWidget(self.prog)

        self.busy_lbl = QtWidgets.QLabel("◐")      # animated while running
        self.busy_lbl.setMinimumWidth(22)
        self.busy_timer = QtCore.QTimer(self)
        self.busy_timer.timeout.connect(self._spin_busy)
        self._busy_idx = 0
        det_row.addWidget(self.busy_lbl)

        self.chk_logdet = QtWidgets.QCheckBox("details")
        self.chk_logdet.setChecked(True)
        self.chk_logdet.setToolTip(
            "Show find_all_aps detection details (thresholds, per-sweep "
            "rejections, per-AP features) plus analysis output in the log "
            "panel. Off = silent log; progress still updates.")
        det_row.addWidget(self.chk_logdet)

        lbl = QtWidgets.QLabel(
            "Loading an ABF shows the raw voltage traces first — detection "
            "(and everything downstream) runs only after pressing this button.")
        lbl.setWordWrap(True)
        det_row.addStretch(1)
        det_row.addWidget(lbl, stretch=2)
        lay.addLayout(det_row)

        grp = QtWidgets.QGroupBox(
            "Marker regions (used by the passive calculation; empty = auto)")
        g = QtWidgets.QGridLayout(grp)
        self.ss_start, self.ss_end = self._marker_fields(g, 0,
                                                          "Steady-state start",
                                                          "Steady-state end")
        self.tau_start, self.tau_end = self._marker_fields(g, 1,
                                                           "Tau-fit start",
                                                           "Tau-fit end")
        btn = QtWidgets.QPushButton("Apply markers")
        btn.clicked.connect(self.apply_markers)
        btn.setFixedWidth(130)           # text-sized, not screen-wide
        mrow = QtWidgets.QHBoxLayout()
        mrow.addStretch(1); mrow.addWidget(btn)
        g.addLayout(mrow, 2, 0, 1, 4)

        lay.addWidget(grp)
        self.cv_overview = MplCanvas(fig_w=8.5, fig_h=6.0)
        lay.addWidget(self.cv_overview)

        # ---- analysis log (pipeline output redirected here) --------------------
        self.log_view = QtWidgets.QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumHeight(120)
        self.log_view.setPlaceholderText(
            "Analysis log — per-sweep detection details appear here after "
            "pressing 'Detect APs' (with the details checkbox on).")
        lay.addWidget(self.log_view)

        return w

    def _marker_fields(self, g, row, lab_l, lab_r):
        """Two side-by-side QLineEdits; empty text means auto (None)."""
        le_l = QtWidgets.QLineEdit("")
        le_r = QtWidgets.QLineEdit("")
        for le in (le_l, le_r):
            le.setPlaceholderText("auto")
            le.setMaximumWidth(120)
        g.addWidget(QtWidgets.QLabel(lab_l), row, 0)
        g.addWidget(le_l, row, 1)
        g.addWidget(QtWidgets.QLabel(lab_r), row, 2)
        g.addWidget(le_r, row, 3)
        return le_l, le_r

    @staticmethod
    def _marker_text(x):
        return "" if x is None else f"{x:g}"

    @staticmethod
    def _marker_parse(le):
        t = le.text().strip()
        if not t:
            return None
        try:
            return float(t)
        except ValueError:
            raise ValueError(f"Invalid marker value: '{t}'")

    def apply_markers(self):
        """Write the four windows into the pipeline module constants (the
        passive calculation resolves them at call time) and redraw."""
        try:
            s0 = self._marker_parse(self.ss_start)
            s1 = self._marker_parse(self.ss_end)
            f0 = self._marker_parse(self.tau_start)
            f1 = self._marker_parse(self.tau_end)
        except ValueError as e:
            QtWidgets.QMessageBox.warning(self, "Marker regions", str(e))
            return
        sf.STEADY_STATE_START_MS = s0
        sf.STEADY_STATE_END_MS = s1
        sf.TAU_FIT_START_MS = f0
        sf.TAU_FIT_END_MS = f1
        self._markers_applied = True     # marker bands now always drawn
        self._draw_overview()
        self._status("Markers applied (steady-state / tau-calculation windows)")

    def _fill_marker_fields(self):
        for le, val in ((self.ss_start, sf.STEADY_STATE_START_MS),
                        (self.ss_end, sf.STEADY_STATE_END_MS),
                        (self.tau_start, sf.TAU_FIT_START_MS),
                        (self.tau_end, sf.TAU_FIT_END_MS)):
            le.setText(self._marker_text(val))

    def _fill_channel_combos(self):
        """Populate the voltage/current channel combos from the ABF (pyabf's
        channelList if exposed, else 0..9) and select the configured ones."""
        chs = getattr(self.abf, "channelList", None) \
            or getattr(self.abf, "channelNames", None)
        if not chs:
            try:
                n = int(getattr(self.abf, "channelCount", 8))
            except (TypeError, ValueError):
                n = 8
            chs = list(range(max(1, min(n, 10))))
        for combo, cur in ((self.combo_vch, sf.VOLTAGE_CHANNEL),
                            (self.combo_ich, sf.CURRENT_CHANNEL)):
            combo.blockSignals(True)
            combo.clear()
            for i_, c in enumerate(chs):
                try:                      # numeric channel number or name
                    ci = int(c)
                except (TypeError, ValueError):
                    ci = i_               # named channel -> its index is data
                label = c if isinstance(c, str) else f"Channel {c}"
                combo.addItem(label, ci)
            if combo is self.combo_ich:
                # current channel can always be cleared, whatever the module
                # global currently holds (voltage channel stays mandatory)
                combo.addItem("— none —", _NO_CHANNEL)
            target = _NO_CHANNEL if cur is None else int(cur)
            if target not in [combo.itemData(i) for i in range(combo.count())]:
                combo.addItem("— none —" if cur is None else f"Channel {target}",
                              target)
            idx = next((i for i in range(combo.count())
                        if combo.itemData(i) == target), 0)
            combo.setCurrentIndex(idx)
            combo.blockSignals(False)

    def apply_channels(self):
        """Set the recording channels for this session and re-read raw traces."""
        if self.combo_vch.count() == 0 or self.combo_ich.count() == 0:
            return                  # not loaded yet — nothing to change
        v_ch = int(self.combo_vch.currentData() or 0)
        i_data = int(self.combo_ich.currentData() or _NO_CHANNEL)
        i_ch = None if i_data == _NO_CHANNEL else i_data
        if v_ch == i_ch:
            QtWidgets.QMessageBox.warning(
                self, "Channels",
                "Voltage and current channel are the same — pick two "
                "different channels (or set current to '— none —' for raw "
                "plots only).")
            return
        self._v_ch, self._i_ch = v_ch, i_ch
        try:
            sf.VOLTAGE_CHANNEL = v_ch
            sf.CURRENT_CHANNEL = i_ch          # let 'none' stick
        except Exception:
            pass
        try:
            self._read_raw()
            self._draw_overview()
            self._status(f"Channels applied (V={v_ch}, "
                         f"I={'none' if i_ch is None else i_ch})")
        except Exception:
            QtWidgets.QMessageBox.critical(self, "Could not re-read sweeps",
                                           traceback.format_exc())

    def _read_raw(self):
        """Read raw V-channel traces of every non-excluded sweep (no detection)
        into self._raw — used for the waterfall shown right after loading."""
        self._raw = {}
        if self.abf is None or self._v_ch is None:
            return
        for sn in self.abf.sweepList:
            if sn in sf.EXCLUDED_SWEEPS:
                continue
            t, v = sf._read_sweep(self.abf, sn, self._v_ch)
            self._raw[sn] = (np.asarray(t), np.asarray(v))

    def _draw_overview(self):
        """Waterfall of every sweep. After detection: analyzed traces + spike
        dots + marker bands. Before detection (raw mode): plain voltage traces."""
        ax = self.cv_overview.ax
        ax.clear()
        have_analysis = bool(self.results)
        src = []
        if have_analysis:
            src = [(sr["sweep_number"], np.asarray(sr["time"]),
                    np.asarray(sr["voltage"]), sr["ap_data"])
                   for sr in self.results]
        elif getattr(self, "_raw", None):
            src = [(sn, t, v, None) for sn, (t, v) in self._raw.items()]
        if not src:
            ax.text(0.5, 0.5, "No ABF loaded",
                    ha="center", va="center", fontsize=14)
            self.cv_overview.refresh()
            return

        # Waterfall offset is DATA-RELATIVE, not a fixed mV constant: after a
        # VOLTAGE_COEFFICIENT change (e.g. x1000) every sweep would collapse
        # into one blob under the old 120 mV step and no traces would be
        # distinguishable.
        off_min = min(float(np.min(np.asarray(v))) for _, _, v, _ in src)
        off_max = max(float(np.max(np.asarray(v))) for _, _, v, _ in src)
        offset_step = max(120.0, 1.3 * (off_max - off_min))
        total_aps = 0
        x_min = None
        for k, (sn, t, v, aps) in enumerate(src):
            off = offset_step * (k + 1)
            ax.plot(t, v + off, color="C0", lw=0.8, alpha=0.75)
            if aps:
                for ap in aps:
                    ax.plot(ap["peak_time"], ap["peak_voltage"] + off,
                            "ro", ms=4, zorder=6)
                total_aps += len(aps)
            x_min = float(t[0]) if x_min is None else min(x_min, float(t[0]))
            ax.text(float(t[0]), off + 8,
                    f"Sweep {sn}", fontsize=9, color="darkblue",
                    fontweight="bold", va="bottom", ha="left")

        x_max = max(float(t[-1]) for _, t, _, _ in src) if src else None
        # Marker bands: drawn only when a current channel is selected (they
        # feed the passive calculation) OR once 'Apply markers' has been
        # pressed this session; otherwise hidden to keep the raw view clean.
        # An explicit region outside every loaded sweep's time range would be
        # invisible with no explanation -- report it on the debug panel in red
        # instead of failing silently, so a wrong time base / unit is known.
        show_marks = (self._i_ch is not None
                      or getattr(self, "_markers_applied", False))
        missing_bands = []
        if show_marks:
            for s0, s1, col, lab in ((sf.STEADY_STATE_START_MS,
                                     sf.STEADY_STATE_END_MS, "green",
                                     "steady-state"),
                                    (sf.TAU_FIT_START_MS, sf.TAU_FIT_END_MS,
                                     "darkorange", "tau-fit")):
                if s0 is None or s1 is None:      # auto: nothing to draw
                    continue
                if x_min is not None and x_max is not None \
                        and s0 < s1 and x_min <= s0 and s1 <= x_max:
                    ax.axvspan(s0, s1, color=col, alpha=0.15)
                else:
                    missing_bands.append((lab, s0, s1))
        if missing_bands:
            txt = "; ".join(f"{lab} {s0:.0f}\u2013{s1:.0f} ms"
                            for lab, s0, s1 in missing_bands)
            # red one-off entry in the debug panel (deduplicated: a redraw
            # with the same out-of-range values must not spam the log)
            if getattr(self, "_band_warn_key", None) != txt:
                self._band_warn_key = txt
                try:
                    self.log_view.appendHtml(
                        "<span style='color:#cc0000'>[markers] Marker region(s) "
                        f"outside the loaded sweeps' time range ({txt}) &mdash; "
                        "band not drawn. Check the marker values / time base."
                    )
                except Exception:
                    self.log_view.appendPlainText(
                        f"[markers] Marker region(s) outside the sweeps' time "
                        f"range ({txt})")

        ax.get_yaxis().set_visible(False)
        ax.set_xlabel("Time (ms)", fontsize=12)
        if have_analysis:
            title = (f"{os.path.basename(self.abf_path or 'data')} — "
                     f"{len(self.results)} sweeps analyzed, {total_aps} spikes detected")
        else:
            title = (f"{os.path.basename(self.abf_path or 'data')} — "
                     f"raw voltage traces ({len(src)} sweeps); "
                     f"press 'Detect APs' to analyze")
        ax.set_title(title, fontsize=13, fontweight="bold")
        self.cv_overview.refresh()

    # ------------------------------------------------------- tab 2: AP browser --
    def _build_ap_tab(self):
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)      # vertical: figure over the table

        nav_row = QtWidgets.QHBoxLayout()
        self.btn_prev = QtWidgets.QPushButton("◀ Previous")
        self.btn_next = QtWidgets.QPushButton("Next ▶")
        self.btn_prev.clicked.connect(self.prev_ap)
        self.btn_next.clicked.connect(self.next_ap)
        nav_row.addWidget(self.btn_prev)
        nav_row.addWidget(self.btn_next)
        self.btn_saveap = QtWidgets.QPushButton("Save AP figure")
        self.btn_saveap.setToolTip(
            "Save the currently displayed spike as PNG/SVG in the output folder")
        self.btn_saveap.clicked.connect(self.save_current_ap)
        nav_row.addWidget(self.btn_saveap)

        skip_btn = QtWidgets.QPushButton("Skip this AP")
        skip_btn.setToolTip(
            "Remove the currently displayed spike from analysis and export; "
            "remaining spikes shift up in the browser")
        skip_btn.clicked.connect(self.skip_current_ap)
        nav_row.addWidget(skip_btn)

        mean_btn = QtWidgets.QPushButton("Mean AP")
        mean_btn.setToolTip(
            "Overlay the average of all detected spikes, aligned at their "
            "peaks (GUI version of visualize_mean_ap_overlaid). Open in a "
            "separate window.")
        mean_btn.clicked.connect(self.show_mean_ap)
        nav_row.addWidget(mean_btn)

        self.combo_sweep = QtWidgets.QComboBox()
        self.combo_sweep.setToolTip("Jump to a different sweep")
        self.combo_sweep.currentIndexChanged.connect(self._jump_sweep)
        nav_row.addWidget(QtWidgets.QLabel("Sweep"))
        nav_row.addWidget(self.combo_sweep, stretch=1)
        lay.addLayout(nav_row)

        # plot on the left, parameters table on the right
        split = QtWidgets.QHBoxLayout()
        left_col = QtWidgets.QVBoxLayout()
        self.cv_ap = MplCanvas(fig_w=6.5, fig_h=4.2)
        left_col.addWidget(self.cv_ap)
        self.ap_label = QtWidgets.QLabel("— no spike selected —")
        self.ap_label.setWordWrap(True)
        left_col.addWidget(self.ap_label)
        split.addLayout(left_col)

        self.param_table = QtWidgets.QTableWidget(0, 2)
        try:
            from PySide6.QtWidgets import QAbstractItemView
            self.param_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        except Exception:
            pass
        self.param_table.setColumnWidth(0, 195)
        self.param_table.setColumnWidth(1, 125)
        lay2 = QtWidgets.QVBoxLayout()
        lay2.addWidget(self.param_table)
        split.addLayout(lay2)
        lay.addLayout(split)
        return w

    def _ap_display_window(self, sr, ai):
        """Display window (ps, pe) in ms around one spike, scaled to the
        spike's own duration. Extends the pipeline's crossing-based window
        (sf._ap_plot_window), so seconds-scale plant APs fit fully -- takeoff
        through AHP recovery, not just a sliver around the peak; never runs
        past a neighbouring peak midpoint or outside the sweep.
        Inputs: sweep result dict + AP index; Output: (ps, pe)."""
        ap = sr["ap_data"][ai]
        aps = sr["ap_data"]
        t_ = np.asarray(sr["time"], dtype=float)
        v_ = np.asarray(sr["voltage"], dtype=float)
        prev_pt = float(aps[ai - 1]["peak_time"]) if ai > 0 else None
        next_pt = (float(aps[ai + 1]["peak_time"])
                   if ai + 1 < len(aps) else None)
        ps, pe = sf._ap_plot_window(t_, v_, ap, prev_pt, next_pt)

        pk_t = float(ap["peak_time"])
        thr_val = float(ap.get("threshold_time", np.nan))
        # the spike's own scale (ms): half-width threshold-to-threshold, or
        # rise+fall span; also cover the rise itself with margin so the
        # threshold marker always stays in view
        dur = max(float(ap.get("half_width", np.nan)), 0.0)
        rt_, ft_ = (float(ap.get("rise_time", np.nan)),
                    float(ap.get("fall_time", np.nan)))
        if np.isfinite(rt_) and np.isfinite(ft_):
            dur = max(dur, rt_ + ft_)
        if np.isfinite(thr_val) and pk_t > thr_val:
            dur = max(dur, 1.4 * (pk_t - thr_val))   # rise + ~40% margin
        if not np.isfinite(dur) or dur <= 0.0:
            dur = 50.0                                # minimal sane window

        ps_w = pk_t - 1.6 * dur                       # takeoff side, generous
        pe_w = pk_t + 1.5 * dur                       # repolarisation tail
        ahp_at = float(ap.get("ahp_min_time", np.nan))
        ahp_ret = float(ap.get("ahp_return_time", np.nan))
        if np.isfinite(ahp_at) and ahp_at > pk_t:
            pe_w = max(pe_w, 1.7 * (ahp_at - pk_t))   # trough + margin
        if np.isfinite(ahp_ret) and ahp_ret > pk_t:
            pe_w = max(pe_w, 1.4 * (ahp_ret - pk_t))  # baseline return + margin

        lo_bound, hi_bound = float(t_[0]), float(t_[-1])
        if prev_pt is not None:                      # never into the previous AP
            lo_bound = max(lo_bound, 0.5 * (prev_pt + pk_t))
        if next_pt is not None:
            hi_bound = min(hi_bound, 0.5 * (pk_t + next_pt))
        ps_w, pe_w = max(ps_w, lo_bound), min(pe_w, hi_bound)
        if pe_w > ps_w:                              # extend only within bounds
            ps = max(float(t_[0]), min(ps, ps_w))
            pe = min(float(t_[-1]), max(pe, pe_w))
        dt_s = float(np.median(np.diff(t_))) if t_.size > 1 else 1.0
        if pe <= ps:                                 # last-resort degenerate guard
            mid = 0.5 * (pe + ps)
            ps, pe = max(float(t_[0]), mid - 20 * dt_s), \
                min(float(t_[-1]), mid + 20 * dt_s)
        return ps, pe

    def save_current_ap(self):
        """Save the currently displayed spike figure through a Save dialog.
        PNG + SVG are written under the chosen stem; on OK the browser keeps
        its window, Cancel does nothing."""
        if not self.ap_list or self.cur_ap < 0 or self.abf_path is None:
            QtWidgets.QMessageBox.information(
                self, "Save AP figure",
                "Run detection and select a spike first.")
            return
        si, ai = self.ap_list[self.cur_ap]
        sr = self.results[si]
        ap = sr["ap_data"][ai]
        t_, v_ = np.asarray(sr["time"]), np.asarray(sr["voltage"])
        stem_base = os.path.splitext(os.path.basename(self.abf_path or ""))[0] \
            or "spike"
        default_name = (f"{stem_base}_sweep{int(sr['sweep_number'])}_"
                        f"AP{int(float(ap.get('ap_number', ai + 1) or 0))}.png")
        path_, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save AP figure",
            os.path.join(self.out_dir, default_name),
            "PNG (*.png); an SVG with the same name is written alongside")
        if not path_:
            return                                   # user cancelled
        ext = os.path.splitext(path_)[1].lower()
        if ext not in (".png", ".svg"):
            path_ += ".png"; ext = ".png"
        base = os.path.splitext(path_)[0]
        try:
            dpi = max(72, min(int(getattr(sf, "FIG_DPI", 600)), 1200))
        except (TypeError, ValueError):
            dpi = 600
        written: list[str] = []
        from matplotlib import pyplot as _plt    # plt isn't imported at top level

        def _save_figures(fig, save_base=None, path=None):
            # plot_ap_result hands the finished figure back here; write the
            # PNG/SVG pair under the name chosen in the dialog and close it
            try:
                fig.savefig(base + ".png", format="png", dpi=dpi,
                            bbox_inches="tight")
                fig.savefig(base + ".svg", format="svg", bbox_inches="tight")
                written.extend([base + ".png", base + ".svg"])
            finally:
                _plt.close(fig)

        orig_fin = sf._finalize_figure
        try:
            sf._finalize_figure = _save_figures
            ps, pe = self._ap_display_window(sr, ai)
            sf.plot_ap_result(t_, v_, ap, t_start=ps, t_end=pe,
                              ap_number=int(ap.get("ap_number", ai + 1)),
                              sweep_number=sr["sweep_number"],
                              filename=os.path.basename(path_),
                              save=False, path=None)
        except Exception:
            tb = traceback.format_exc()
            print("[snailfit-gui] Save AP figure failed:\n", tb,
                  file=sys.stderr)
            QtWidgets.QMessageBox.critical(self, "Save AP figure failed", tb)
        finally:
            sf._finalize_figure = orig_fin
        if written:
            self._status("AP figure saved: " + ", ".join(written))
        else:
            self._status("Save AP figure cancelled or failed")

    def next_ap(self):
        if self.ap_list:
            self.cur_ap = (self.cur_ap + 1) % len(self.ap_list)
            self._show_current_ap()

    def prev_ap(self):
        if self.ap_list:
            self.cur_ap = (self.cur_ap - 1) % len(self.ap_list)
            self._show_current_ap()

    def skip_current_ap(self):
        """Remove the currently displayed spike from analysis and export.
        The AP is popped from its sweep's ap_data (so Save CSV / figures /
        ISI downstream exclude it), then the browser list is rebuilt."""
        if not self.ap_list or self.cur_ap < 0:
            QtWidgets.QMessageBox.information(
                self, "Skip this AP", "Run detection and select a spike first.")
            return
        si, ai = self.ap_list[self.cur_ap]
        sr = self.results[si]
        removed_sn = int(sr["sweep_number"])
        sr["ap_data"].pop(ai)          # gone from CSV / figures downstream
        sr["num_aps"] = len(sr["ap_data"])
        # rebuild the flat browser list (sweep order, unchanged within sweeps)
        self.ap_list = [(s2, a2) for s2 in range(len(self.results))
                        for a2 in range(len(self.results[s2]["ap_data"]))]
        if not self.ap_list:
            self.cur_ap = -1
            self.combo_sweep.clear(); self.combo_passive.clear()
            self.cv_ap.ax.clear(); self.cv_ap.refresh()
            self.param_table.setRowCount(0)
            self.ap_label.setText("— no spikes left —")
            self._draw_overview()
            self._status("All spikes skipped — re-run 'Detect APs' to restore")
            return
        # stay on the same sweep (next remaining spike), else clamp
        same = [i for i, (s2, _) in enumerate(self.ap_list)
                if int(self.results[s2]["sweep_number"]) == removed_sn]
        self.cur_ap = (same[0] if same else
                       max(0, min(self.cur_ap, len(self.ap_list) - 1)))
        # refresh sweep-combo labels (spike counts changed)
        for i in range(self.combo_sweep.count()):
            sn_i = int(self.combo_sweep.itemData(i))
            sr2 = next((r for r in self.results
                        if int(r["sweep_number"]) == sn_i), None)
            if sr2 is not None:
                try:
                    self.combo_sweep.setItemText(
                        i, f"Sweep {sn_i} ({len(sr2['ap_data'])} spikes)")
                except Exception:
                    pass
        n_left = len(self.ap_list)
        self._show_current_ap()
        self._draw_overview()          # waterfall dots update too
        self._status(f"Spike skipped — {n_left} spikes remain in the file")

    def _jump_sweep(self, idx):
        data_ = self.combo_sweep.itemData(idx)
        if data_ is None:          # e.g. combo just cleared -> signal fires
            return
        sn = int(data_)
        for i, (si, _) in enumerate(self.ap_list):
            if self.results[si]["sweep_number"] == sn:
                self.cur_ap = i
                self._show_current_ap()
                return

    def _show_current_ap(self):
        """Draw the current spike figure + fill its parameter table."""
        if not self.ap_list:
            self.cv_ap.ax.clear()
            self.cv_ap.refresh()
            return
        si, ai = self.ap_list[self.cur_ap]
        sr = self.results[si]
        ap = sr["ap_data"][ai]
        self.cv_ap.ax.clear()          # never accumulate old spike drawings
        time_, voltage = np.asarray(sr["time"]), np.asarray(sr["voltage"])
        aps = sr["ap_data"]
        # event-scale display window (seconds-scale plant APs fit fully):
        ps, pe = self._ap_display_window(sr, ai)
        m = (time_ >= ps) & (time_ <= pe)
        ax = self.cv_ap.ax
        ax.plot(time_[m], voltage[m], "k-", lw=1.5)

        thr_t = float(ap["threshold_time"])
        thr_v = float(ap["threshold_voltage"])
        pk_t = float(ap["peak_time"])
        pk_v = float(ap["peak_voltage"])
        # resting/local baseline lines, same as the saved figure
        # (plot_ap_result draws both; the browser was missing them)
        rb = float(ap.get("resting_baseline", np.nan))
        lb = float(ap.get("local_baseline", np.nan))
        if np.isfinite(rb):
            ax.axhline(rb, color="darkgray", ls=":", lw=1.5,
                       label=f"Rest baseline ({rb:.1f} mV)")
        if np.isfinite(lb):
            ax.axhline(lb, color="cyan", ls="--", lw=1.5,
                       label=f"Local baseline ({lb:.1f} mV)")
        ax.plot(pk_t, pk_v, "r^", ms=10, label=f"Peak ({pk_v:.1f} mV)")
        ax.plot(thr_t, thr_v, "go", ms=10,
                label=f"Threshold ({thr_v:.1f} mV)")
        ax.axvline(thr_t, color="green", ls="--", alpha=0.35)
        hv = thr_v + (pk_v - thr_v) / 2.0
        ax.axhline(hv, color="orange", ls="--", lw=1.5,
                   label=f"Half-amplitude ({hv:.1f} mV)")
        ax.axvspan(thr_t, pk_t, color="blue", alpha=0.12,
                   label=f"Rise {fmt(ap.get('rise_time'))} ms")

        if ap.get("ahp_found", False):
            at = float(ap["ahp_min_time"])
            av = float(ap["ahp_min_voltage"])
            ax.plot(at, av, "bv", ms=10,
                    label=f"AHP min ({av:.1f} mV)")
            ax.axvspan(pk_t, at, color="red", alpha=0.15,
                       label=f"Repolarization {at - pk_t:.2f} ms")
            ret = ap.get("ahp_return_time")
            if ret is not None and np.isfinite(float(ret)) and float(ret) > at:
                ax.axvspan(at, min(pe, float(ret)), color="purple",
                           alpha=0.15,
                           label=f"AHP {fmt(ap.get('ahp_duration'))} ms")
            else:
                # no baseline return detected within the search window -- still
                # shade the AHP tail like the saved figure does, so the period
                # never silently disappears from the browser
                ax.axvspan(at, min(pe, at + 500.0), color="purple", alpha=0.10,
                           label="AHP (no recovery detected)")

        ax.set_xlim(ps, pe)
        ax.set_xlabel("Time (ms)", fontsize=11)
        ax.set_ylabel("Voltage (mV)", fontsize=11)
        ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
        ax.grid(alpha=0.3)
        ax.text(0.98, 0.02,
                f"Sweep {sr['sweep_number']} · AP "
                f"{int(float(ap.get('ap_number', ai + 1) or 0))}",
                transform=ax.transAxes, fontsize=10, fontweight="bold",
                ha="right", va="bottom",
                bbox=dict(boxstyle="round,pad=0.5", facecolor="wheat",
                          alpha=0.8))
        self.cv_ap.refresh()

        # measured parameters (from calculate_ap_tau / calculate_ahp_parameters)
        keys = [(k, lab, unit) for k, lab, unit in AP_DISPLAY_ORDER if k in ap]
        self.param_table.setRowCount(len(keys))
        for r, (key, lab, unit) in enumerate(keys):
            val = ap[key]
            txt = fmt(val)
            try:
                if np.isfinite(float(val)) and unit:
                    txt += f" {unit}"
            except (TypeError, ValueError):
                pass
            self.param_table.setItem(r, 0, QtWidgets.QTableWidgetItem(lab))
            self.param_table.setItem(r, 1,
                                     QtWidgets.QTableWidgetItem(txt))

        n_total = len(self.ap_list)
        self.ap_label.setText(
            f"Sweep {sr['sweep_number']} · AP "
            f"{int(float(ap.get('ap_number', ai + 1) or 0))} "
            f"of sweep ({ai + 1}/{len(aps)}) — file position "
            f"{self.cur_ap + 1}/{n_total}")

    def show_mean_ap(self):
        """GUI twin of sf.visualize_mean_ap_overlaid(): overlay every detected
        spike aligned at its peak, average them, plot per-AP traces (grey) +
        the mean curve (red) with baseline/threshold/peak/AHP markers in a
        dialog window. Analysis parameters are re-measured on the mean trace
        and reported to the log."""
        if not self.results:
            QtWidgets.QMessageBox.information(
                self, "Mean AP", "Run detection (Load ABF / Detect APs) first.")
            return

        t_context = 1000.0      # +/- context averaged around each peak (ms)
        t_before_disp, t_after_disp = 100.0, 150.0   # display window (ms)

        # ---- gather one clipped, peak-aligned snippet per AP ----------------
        snips = []              # (dt_ms, t_rel, v_rel)
        n_bad_sweeps = n_skip = 0
        for sr in self.results:
            time_ = np.asarray(sr["time"], dtype=float)
            voltage = np.asarray(sr["voltage"], dtype=float)
            if time_.size != voltage.size or time_.size < 3:
                n_bad_sweeps += 1
                continue
            dt = float(np.median(np.diff(time_)))
            if not np.isfinite(dt) or dt <= 0:
                n_bad_sweeps += 1
                continue
            pt_scale = 1.0
            if dt < 0.005:                          # seconds-based -> ms
                time_, dt, pt_scale = time_ * 1000.0, dt * 1000.0, 1000.0
            for ap in sr.get("ap_data") or []:
                pt = ap.get("peak_time")
                if pt is None or not np.isfinite(float(pt)):
                    n_skip += 1
                    continue
                pk = int(np.argmin(np.abs(time_ - float(pt) * pt_scale)))
                a = max(pk - int(round(t_context / dt)), 0)     # clip, don't skip
                b = min(pk + int(round(t_context / dt)), time_.size)
                if b - a < max(6, int(round(2.0 / dt))):
                    n_skip += 1                     # peak (almost) at the edge
                    continue
                snips.append((dt, time_[a:b] - float(pt) * pt_scale,
                              voltage[a:b]))

        if not snips:
            QtWidgets.QMessageBox.information(
                self, "Mean AP",
                f"No usable AP snippets found ({n_skip} skipped, "
                f"{n_bad_sweeps} sweep(s) with bad time/voltage).")
            return

        # ---- common peak-aligned grid + running sum / count -----------------
        dt_grid = snips[0][0]
        grid = np.arange(-int(round(t_context / dt_grid)),
                          int(round(t_context / dt_grid))) * dt_grid
        sums, counts = np.zeros(grid.size), np.zeros(grid.size)
        aligned = []                                # (first grid index, values)
        n_resampled = 0
        half = 0.5 * dt_grid
        for dt_s, t_rel, v_rel in snips:
            gmask = (grid >= t_rel[0] - half) & (grid <= t_rel[-1] + half)
            if not gmask.any():
                n_skip += 1
                continue
            vals = np.interp(grid[gmask], t_rel, v_rel)
            i0 = int(np.flatnonzero(gmask)[0])
            sums[i0:i0 + vals.size] += vals
            counts[i0:i0 + vals.size] += 1
            aligned.append((i0, vals))
            if abs(dt_s - dt_grid) > 0.01 * dt_grid:
                n_resampled += 1                    # other sampling interval

        # ---- mean over the region the data actually cover --------------------
        covered = counts > 0
        i_lo = int(np.argmax(covered))
        i_hi = len(covered) - int(np.argmax(covered[::-1]))       # exclusive
        time_axis = grid[i_lo:i_hi]
        mean_trace = np.full(time_axis.size, np.nan)
        nz = counts[i_lo:i_hi] > 0
        mean_trace[nz] = sums[i_lo:i_hi][nz] / counts[i_lo:i_hi][nz]
        if not np.isfinite(mean_trace).all():       # gappy-sweep guard
            good = np.isfinite(mean_trace)
            mean_trace = np.interp(time_axis, time_axis[good], mean_trace[good])

        # ---- resting baseline from the first analyzed sweep ------------------
        t0_, v0_ = self.results[0]["time"], self.results[0]["voltage"]
        dt0_ = float(np.median(np.diff(t0_))) if len(t0_) > 1 else 0.0
        rest_bl = float("nan")
        if dt0_ > 0:
            n0 = min(len(v0_), max(100, int(round(1000.0 / dt0_))))
            if dt0_ < 0.005:                        # seconds-based -> ms
                v0_ = np.asarray(v0_, dtype=float) * 1000.0
            rest_bl = float(np.mean(np.asarray(v0_, dtype=float)[:n0]))

        # ---- re-analyze the mean trace exactly like the pipeline does --------
        m, err = None, ""
        try:
            mean_aps = sf.find_all_aps(time_axis, mean_trace,
                                       dvdt_min=sf.DVDT_THRESHOLD)
            if mean_aps:
                mm = min(mean_aps, key=lambda a: abs(a["peak_time"]))
                mm["resting_baseline"] = rest_bl
                mm.update(sf.calculate_ap_tau(time_axis, mean_trace, mm))
                mm.update(sf.calculate_ahp_parameters(time_axis,
                                                      mean_trace, mm))
                m = mm
        except Exception as e:
            err = str(e)

        # ---- log the summary (same numbers the pipeline prints) --------------
        msg = (f"Mean AP: averaged {len(aligned)} spike(s); trace covers "
               f"{time_axis[0]:.1f} .. {time_axis[-1]:.1f} ms around the peak")
        if n_resampled:
            msg += f" ({n_resampled} resampled onto {dt_grid:g} ms grid)"
        if n_skip or n_bad_sweeps:
            msg += f" [{n_skip} skipped, {n_bad_sweeps} bad sweeps]"
        self._append_log(msg)
        if m is not None:
            self._append_log(
                f"  Resting baseline: {fmt(m['resting_baseline'])} mV | "
                f"Peak {fmt(m['peak_voltage'])} mV @ {fmt(m['peak_time'])} ms"
                + (f" | AHP min {fmt(m['ahp_min_voltage'])} mV @ "
                   f"{fmt(m['ahp_min_time'])} ms, tau rise/dec "
                   f"{fmt(m.get('rise_tau'))}/{fmt(m.get('decay_tau'))} ms"
                   if m.get("ahp_found", False) else " | no AHP detected") + (
                       f"  [mean-trace analysis failed: {err}]" if err else ""))
        elif err:
            self._append_log(f"  Mean-trace analysis failed: {err}")

        # ---- draw in a dialog window (embedded canvas, no plt.show) ----------
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("Mean AP — all detected spikes overlaid")
        dlg.resize(1000, 720)
        dlay = QtWidgets.QVBoxLayout(dlg)
        cv = MplCanvas(fig_w=10.5, fig_h=6.3)
        dlay.addWidget(cv)

        ax = cv.ax
        disp = (time_axis >= -t_before_disp) & (time_axis <= t_after_disp)
        for i0_, vals_ in aligned:                       # grey: per-AP snippets
            off = i0_ - i_lo
            seg_t = time_axis[off:off + vals_.size]
            dm = (seg_t >= -t_before_disp) & (seg_t <= t_after_disp)
            if dm.any():
                ax.plot(seg_t[dm], vals_[dm], color="gray", alpha=0.3,
                        lw=1.2)
        ax.plot(time_axis[disp], mean_trace[disp], "r-", lw=3,
                label=f"Mean AP (n={len(aligned)})")

        if rest_bl is not None and np.isfinite(rest_bl):
            ax.axhline(rest_bl, color="darkgray", ls=":", lw=1.5, alpha=0.8,
                       label=f"Resting baseline ({rest_bl:.1f} mV)")
        if m is not None:
            lb = m.get("local_baseline")
            if lb is not None and np.isfinite(float(lb)):
                ax.axhline(float(lb), color="cyan", ls="--", lw=1.5,
                           label=f"Local baseline ({float(lb):.1f} mV)")
            thr_t, thr_v = float(m["threshold_time"]), float(m["threshold_voltage"])
            pk_t, pk_v = float(m["peak_time"]), float(m["peak_voltage"])
            half_v = thr_v + (pk_v - thr_v) / 2.0
            ax.axhline(half_v, color="orange", ls="-.", lw=1.5,
                       label=f"Half-amplitude ({half_v:.1f} mV)")
            ax.plot(thr_t, thr_v, "go", ms=9,
                    label=f"Threshold ({thr_v:.1f} mV @ {thr_t:.0f} ms)")
            ax.axvline(thr_t, color="green", ls="--", alpha=0.3)
            ax.plot(pk_t, pk_v, "y^", ms=9, label=f"Peak ({pk_v:.1f} mV)")
            ax.axvspan(thr_t, pk_t, color="blue", alpha=0.15,
                       label=f"Rise ({pk_t - thr_t:.2f} ms)")
            if m.get("ahp_found", False):
                ahp_t = float(m["ahp_min_time"])
                ax.axvspan(pk_t, min(ahp_t, t_after_disp), color="orange",
                           alpha=0.15,
                           label=f"Repolarization ({ahp_t - pk_t:.2f} ms)")
                ax.plot(ahp_t, float(m["ahp_min_voltage"]), "bv", ms=9,
                        label=f"AHP min ({float(m['ahp_min_voltage']):.1f} mV @ "
                               f"{ahp_t:.0f} ms)")
                ret = m.get("ahp_return_time")
                if ret is not None and np.isfinite(float(ret)) \
                        and float(ret) > ahp_t:
                    ax.axvline(min(float(ret), t_after_disp), color="purple",
                               ls="--", alpha=0.5,
                               label=f"Baseline return ({float(ret):.1f} ms)")
        ax.axvline(0, color="black", ls="--", lw=1, alpha=0.5,
                   label="Peak (t = 0)")
        ax.set_xlabel("Time relative to peak (ms)", fontsize=12)
        ax.set_ylabel("Voltage (mV)", fontsize=12)
        ax.set_title(f"Mean Action Potential — {len(self.results)} analyzed "
                     f"sweep(s), dvdt_min={sf.DVDT_THRESHOLD:g} mV/ms",
                     fontsize=13, fontweight="bold")
        ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
        ax.set_xlim(-t_before_disp, t_after_disp)
        cv.refresh()

        info = QtWidgets.QLabel(
            f"{len(aligned)} spikes averaged · display window "
            f"{t_before_disp:.0f}/{t_after_disp:.0f} ms around the peak")
        info.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        info.setStyleSheet("color: gray; font-size: 10pt;")
        dlay.addWidget(info)
        save_btn = QtWidgets.QPushButton("Save figure")
        save_btn.setToolTip("Save the Mean AP overlay as PNG + SVG in the "
                            "output folder of the current file")
        save_btn.clicked.connect(self.save_mean_figure)
        close_btn = QtWidgets.QPushButton("Close")
        close_btn.clicked.connect(dlg.close)
        btn_row = QtWidgets.QHBoxLayout()
        btn_row.addStretch(1); btn_row.addWidget(save_btn)
        btn_row.addWidget(close_btn)
        dlay.addLayout(btn_row)

        self._mean_cv = cv         # canvas for 'Save figure'
        self._mean_dlg = dlg      # keep a reference until closed
        try:
            dlg.closed.connect(lambda: setattr(self, "_mean_dlg", None))
        except Exception:
            pass
        dlg.show()

    def save_mean_figure(self):
        """Ask where to store the Mean AP overlay (PNG or SVG by extension)."""
        if getattr(self, "_mean_dlg", None) is None \
                or getattr(self, "_mean_cv", None) is None:
            QtWidgets.QMessageBox.information(
                self, "Save figure", "Open 'Mean AP' first.")
            return
        base = os.path.splitext(os.path.basename(self.abf_path or "data"))[0]
        stem = f"{base}_mean_AP"
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save Mean AP figure",
            os.path.join(self.out_dir, stem + ".png"),
            "PNG images (*.png); SVG vector image (*.svg)")
        if not path:
            return                          # user cancelled the dialog
        try:
            dpi = int(getattr(sf, "FIG_DPI", 600))
        except (TypeError, ValueError):
            dpi = 600
        dpi = max(72, min(dpi, 1200))       # same clamp as the options dialog
        ext = os.path.splitext(path)[1].lower()
        fmt = "svg" if ext == ".svg" else "png"
        try:
            self._mean_cv.fig.savefig(path, dpi=dpi, format=fmt)
        except Exception:
            QtWidgets.QMessageBox.critical(
                self, "Save figure failed", traceback.format_exc())
            return
        self._status(f"Mean AP figure saved: {os.path.basename(path)}")

    # ------------------------------------------------------ tab 3: passive ----
    def _build_passive_tab(self):
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        row = QtWidgets.QHBoxLayout()
        self.combo_passive = QtWidgets.QComboBox()
        self.combo_passive.setMinimumWidth(100)
        row.addWidget(QtWidgets.QLabel("Sweep number"))
        row.addWidget(self.combo_passive)
        btn = QtWidgets.QPushButton("Plot fit & measure")
        btn.clicked.connect(self.run_passive)
        row.addWidget(btn)
        row.addStretch(1)
        self.passive_lbl = QtWidgets.QLabel(
            "Load an ABF first — uses the marker regions from the first tab.")
        self.passive_lbl.setWordWrap(True)
        row.addWidget(self.passive_lbl, stretch=1)
        lay.addLayout(row)

        # plot on the left, parameters table on the right
        split = QtWidgets.QHBoxLayout()
        self.cv_passive = MplCanvas(fig_w=6.5, fig_h=4.2)
        split.addWidget(self.cv_passive)
        self.passive_table = QtWidgets.QTableWidget(0, 2)
        try:
            from PySide6.QtWidgets import QAbstractItemView
            self.passive_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        except Exception:
            pass
        self.passive_table.setColumnWidth(0, 185)
        self.passive_table.setColumnWidth(1, 130)
        split.addWidget(self.passive_table)
        lay.addLayout(split)
        return w

    def measure_passive(self, sweep_number):
        """Mirror of sf.calculate_passive_membrane_properties(): R_in = |dV/dI|
        (MOhm), exponential-fit tau (ms), C_m = tau / R_in (nF) from the
        baseline / steady-state windows — but it returns the fit parameters too
        so we can draw the curve, and prints nothing. `None` marker windows are
        auto-derived from the sweep duration, exactly like in the pipeline."""
        v_ch = (self._v_ch if self._v_ch is not None
                else int(sf.VOLTAGE_CHANNEL))
        i_ch = self._i_ch
        if i_ch is None or i_ch == _NO_CHANNEL:
            raise ValueError(
                "No current channel selected — passive properties need a "
                "current-recording channel (choose it on the first screen)")
        if v_ch == i_ch:
            raise ValueError(
                f"Voltage and current channel are the same ({v_ch}) — pick "
                "two different channels")
        t_v, v = sf._read_sweep(self.abf, sweep_number, v_ch)
        t_i, i = sf._read_sweep(self.abf, sweep_number, i_ch)

        duration = float(t_v[-1] - t_v[0])
        b0 = float(t_v[0]) if sf.BASELINE_START_MS is None \
            else float(sf.BASELINE_START_MS)
        b1 = t_v[0] + 0.1 * duration if sf.BASELINE_END_MS is None \
            else float(sf.BASELINE_END_MS)
        s0 = t_v[-1] - 0.2 * duration if sf.STEADY_STATE_START_MS is None \
            else float(sf.STEADY_STATE_START_MS)
        s1 = float(t_v[-1]) if sf.STEADY_STATE_END_MS is None \
            else float(sf.STEADY_STATE_END_MS)
        f0 = b1 if sf.TAU_FIT_START_MS is None else float(
            sf.TAU_FIT_START_MS)
        f1 = s0 if sf.TAU_FIT_END_MS is None else float(sf.TAU_FIT_END_MS)

        bm = (t_v >= b0) & (t_v <= b1)
        sm = (t_v >= s0) & (t_v <= s1)
        if not np.any(bm) or not np.any(sm):
            raise ValueError("Empty baseline/steady-state window — check the "
                             "marker regions")

        vb, ib = float(np.mean(v[bm])), float(np.mean(i[bm]))
        vs, is_ = float(np.mean(v[sm])), float(np.mean(i[sm]))
        dv, di = vs - vb, is_ - ib
        rin = abs(dv / di) if abs(di) > 1e-3 else np.nan

        i0_, i1_ = int(np.argmin(np.abs(t_v - f0))), \
            int(np.argmin(np.abs(t_v - f1)))
        tr = sf.calculate_tau(t_v, v, i0_, i1_, plot=False, debug=False)
        tau = tr["tau"]
        cm = tau / rin if (np.isfinite(rin) and np.isfinite(tau)
                          and rin > 0) else np.nan

        return {"res": {
            "tau_ms": tau, "rin_MOhm": rin, "cm_nF": cm,
            "A_mV": tr["A"], "C_mV": tr["C"],
            "dv_mV": dv, "di_nA": di,
            "v_baseline_mV": vb, "v_steady_mV": vs,
            "i_baseline_nA": ib, "i_steady_nA": is_},
            "fit": tr, "windows": dict(b0=b0, b1=b1, s0=s0, s1=s1,
                                        f0=f0, f1=f1), "tau_fit_idx": (i0_, i1_)}

    def run_passive(self):
        if self.abf is None:
            QtWidgets.QMessageBox.information(self, "Passive properties",
                                               "Load an ABF file first.")
            return
        sn = int(self.combo_passive.currentData())
        try:
            meas = self.measure_passive(sn)
            res, tr = meas["res"], meas["fit"]
        except Exception:
            self.passive_lbl.setText("Measurement failed — see the log.")
            QtWidgets.QMessageBox.critical(self, "Passive measurement",
                                           traceback.format_exc())
            return

        # --- plot: voltage + fit curve, zoomed to the tau/steady windows ----
        v_ch = (self._v_ch if self._v_ch is not None
                else int(sf.VOLTAGE_CHANNEL))
        t_v, v = sf._read_sweep(self.abf, sn, v_ch)
        w = meas["windows"]

        # zoom: only the tau-calculation + steady-state regions (+ margins)
        lo_w, hi_w = min(w["f0"], w["s0"]), max(w["f1"], w["s1"])
        pad = max(30.0, 0.15 * max(hi_w - lo_w, 1.0))   # some margins
        x_lo = max(float(t_v[0]), lo_w - pad)
        x_hi = min(float(t_v[-1]), hi_w + pad)

        ax = self.cv_passive.ax
        ax.clear()                                # never accumulate old plots
        ax.plot(t_v, v, "k.-", ms=2, lw=1.0, label="Voltage")

        if np.isfinite(tr["tau"]):
            i0_, i1_ = meas["tau_fit_idx"]
            tf = t_v[i0_:max(i1_, i0_ + 1)]
            ax.plot(tf,
                    sf.exponential_decay(tf - tf[0], tr["A"], tau=tr["tau"],
                                         c=tr["C"]),
                    "r--", lw=2, label=f"Fit: tau = {fmt(tr['tau'])} ms")

        # marker regions: steady-state (green), tau-calculation (orange)
        ax.axvspan(max(x_lo, w["s0"]), min(x_hi, w["s1"]),
                   color="green", alpha=0.12)
        ax.axvspan(max(x_lo, w["f0"]), min(x_hi, w["f1"]),
                   color="darkorange", alpha=0.15)
        ax.set_xlim(x_lo, x_hi)          # zoomed to tau + steady windows

        # adaptive y-axis from the visible data (+ fit curve), 10% margin
        vm = (t_v >= x_lo) & (t_v <= x_hi)
        vrange = v[vm] if np.any(vm) else v
        ymin, ymax = float(np.nanmin(vrange)), float(np.nanmax(vrange))
        if np.isfinite(tr["tau"]):
            i0_, i1_ = meas["tau_fit_idx"]
            tfm = t_v[i0_:max(i1_, i0_ + 1)]
            vfit = sf.exponential_decay(tfm - tfm[0], tr["A"], tau=tr["tau"],
                                        c=tr["C"])
            fm = (tfm >= x_lo) & (tfm <= x_hi)
            if np.any(fm):
                ymin = min(ymin, float(np.nanmin(vfit[fm])))
                ymax = max(ymax, float(np.nanmax(vfit[fm])))
        ymargin = 0.1 * max(ymax - ymin, 1e-6)
        ax.set_ylim(ymin - ymargin, ymax + ymargin)

        ax.set_title(f"Passive response — sweep {sn}", fontsize=12,
                     fontweight="bold")
        ax.grid(alpha=0.3)
        self.cv_passive.refresh()

        # --- parameters table --------------------------------------------------
        rows = [(k, lab, unit) for k, lab, unit in PASSIVE_DISPLAY_ORDER
                if k in res]
        self.passive_table.setRowCount(len(rows))
        for r, (key, lab, unit) in enumerate(rows):
            val = float(res[key])
            txt = fmt(val)
            if np.isfinite(val):
                txt += f" {unit}"
            self.passive_table.setItem(r, 0, QtWidgets.QTableWidgetItem(lab))
            self.passive_table.setItem(r, 1,
                                       QtWidgets.QTableWidgetItem(txt))

        # keep for the CSV export (keys match PASSIVE_COLUMNS of the pipeline)
        self.passive_props = dict(res)
        self.passive_lbl.setText(
            f"Sweep {sn}: tau = {fmt(res['tau_ms'])} ms, "
            f"R_in = {fmt(res['rin_MOhm'])} MOhm, "
            f"C_m = {fmt(res['cm_nF'], '.4f')} nF")
        self._status(f"Passive properties measured (sweep {sn})")

    # -------------------------------------------------------------- actions --
    def choose_abf(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Select ABF file", self.out_dir,
            "Axiograph binary files (*.abf)")
        if not path:
            return
        try:
            abf_obj = sf.pyabf.ABF(path)
        except Exception:
            QtWidgets.QMessageBox.critical(self, "Could not open ABF file",
                                           traceback.format_exc())
            self.abf = None
            return
        self._file_loaded(abf_obj, path)

    def load_csv(self):
        """Import plain-text data: first column = time, remaining columns are
        channels; blank-line-separated blocks become separate sweeps."""
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Load CSV data", self.out_dir,
            "CSV / TSV / text files (*.csv *.tsv *.txt)")
        if not path:
            return
        try:
            blocks = _parse_csv(path)
        except Exception:
            QtWidgets.QMessageBox.critical(self, "Could not read CSV",
                                           traceback.format_exc())
            return
        self._file_loaded(CsvABF(blocks), path, note="CSV")

    def _reset_analysis_widgets(self):
        """Empty the AP-browser and Passive-properties panels (canvases,
        tables, labels) so a freshly loaded file never shows stale figures
        from the previous ABF/CSV.  Inputs: none; Output: None."""
        self._band_warn_key = None    # allow a fresh marker warning per file
        self.combo_sweep.clear()
        self.cv_ap.ax.clear(); self.cv_ap.refresh()
        self.param_table.setRowCount(0)
        self.ap_label.setText("— no spike selected —")
        self.combo_passive.clear()
        self.cv_passive.ax.clear(); self.cv_passive.refresh()
        self.passive_table.setRowCount(0)
        self.passive_props = {}
        self.passive_lbl.setText(
            "Load an ABF first \u2014 uses the marker regions from the first tab.")

    def _file_loaded(self, abf_obj, path, note=""):
        """Common post-load steps for any loader."""
        self.abf = abf_obj
        self.abf_path = path
        base_dir = os.path.dirname(os.path.abspath(path)) or \
            os.path.dirname(os.path.abspath(sys.argv[0]))
        self.out_dir = base_dir
        self.update_out_lbl()
        # unit time scaling must match the file type: CSV samples are already
        # in ms (no extra multiplication); ABF samples come in seconds and get
        # scaled by TIME_COEFFICIENT. Remember what a previous CSV import
        # overrode, so loading an ABF afterwards puts it back — otherwise the
        # stale 1.0 shrinks every sweep to ~seconds-long "ms" traces and the
        # marker bands silently fall outside their range.
        if isinstance(abf_obj, CsvABF):
            if self._time_coef_before_csv is None:
                self._time_coef_before_csv = float(
                    getattr(sf, "TIME_COEFFICIENT", 1000.0))
            sf.TIME_COEFFICIENT = 1.0
        elif self._time_coef_before_csv is not None:
            sf.TIME_COEFFICIENT = self._time_coef_before_csv
            self._time_coef_before_csv = None
        self._fill_marker_fields()      # show the active windows on the tab

        # fresh state: raw voltage traces only — detection runs on button press
        self.results = []
        self.ap_list = []
        self.cur_ap = -1
        self._markers_applied = False    # marker bands hidden until pressed
        self.combo_sweep.clear()
        self.combo_passive.clear()
        self._reset_analysis_widgets()   # no stale spikes / fits from the
                                        # previous file linger in either tab
        self._fill_channel_combos()     # let the user pick V / I channels
        # adopt the freshly selected channels right away so the waterfall
        # shows up immediately ('Apply channels' can still refine them later)
        self._v_ch = int(self.combo_vch.currentData() or 0)
        _i_data = int(self.combo_ich.currentData() or _NO_CHANNEL)
        self._i_ch = None if _i_data == _NO_CHANNEL else _i_data
        try:
            self._read_raw()            # raw V-channel traces of all sweeps
        except Exception:
            QtWidgets.QMessageBox.critical(self, "Could not read sweeps",
                                           traceback.format_exc())
            return
        self._draw_overview()
        n = len(getattr(self, "_raw", {}))
        self._status(f"{n} sweeps loaded — press 'Detect APs' to analyze")

    def start_analysis(self):
        """Run (or re-run) detection + full measurement for the loaded file."""
        if self.abf is None:
            QtWidgets.QMessageBox.information(
                self, "Detect APs", "Load an ABF file first.")
            return
        # keep pipeline module globals in sync with the selected channels
        v_ch = (self._v_ch if self._v_ch is not None
                else int(sf.VOLTAGE_CHANNEL))
        i_ch = (self._i_ch if self._i_ch is not None
                and self._i_ch != _NO_CHANNEL else None)
        try:
            sf.VOLTAGE_CHANNEL = v_ch
            sf.CURRENT_CHANNEL = i_ch          # let 'none' stick
        except Exception:
            pass
        if self.worker is not None and self.worker.isRunning():
            self.worker.stop()
            self.worker.wait(3000)
        base_name = os.path.basename(self.abf_path or "results")
        debug_flag = getattr(self, "chk_logdet", None) is not None and \
            self.chk_logdet.isChecked()
        self.worker = AnalysisWorker(self.abf, detect_opts=self._detect_opts,
                                     filename=base_name, out_dir=self.out_dir,
                                     v_channel=v_ch, i_channel=i_ch,
                                     ahp_kw=self._ahp_opts,
                                     debug_flag=debug_flag)
        self.worker.progress.connect(self._on_progress)
        self.worker.finished_ok.connect(self._on_finished)
        self.worker.failed.connect(self._on_failed)
        if hasattr(self, "log_view"):
            self.log_view.clear()
        self.worker.log_line.connect(self._append_log)
        self._set_running(True)
        self.worker.start()

    def _on_progress(self, pct, msg):
        if hasattr(self, "prog"):
            try:
                self.prog.setValue(int(pct))
            except Exception:
                pass
        if self.isVisible():
            self.statusBar().showMessage(f"{pct}% — {msg}", 0)

    def _append_log(self, line):
        """One redirected pipeline output line into the log panel."""
        if hasattr(self, "log_view"):
            try:
                self.log_view.appendPlainText(line.rstrip())
            except Exception:
                pass

    def _on_failed(self, text):
        self._set_running(False)
        self.abf = None
        self.results = []
        QtWidgets.QMessageBox.critical(self, "Analysis failed", text)

    def _on_finished(self, data):
        self.results = list(data.get("results", []))
        self.stats = dict(data.get("stats", {}))

        # flat AP list (sweep order as in abf.sweepList)
        self.ap_list = []
        for si, sr in enumerate(self.results):
            for ai in range(len(sr["ap_data"])):
                self.ap_list.append((si, ai))

        # rebuild the two combos (AP-browser jump + passive sweep picker)
        for combo, label_fn in ((self.combo_sweep,
                                  lambda sr: f"Sweep {sr['sweep_number']} "
                                             f"({len(sr['ap_data'])} spikes)"),
                                 (self.combo_passive,
                                  lambda sr: str(sr["sweep_number"]))):
            combo.blockSignals(True)
            combo.clear()
            for sr in self.results:
                combo.addItem(label_fn(sr), sr["sweep_number"])
            if combo is self.combo_sweep and self.ap_list:
                sn = self.results[self.ap_list[0][0]]["sweep_number"]
                idx = [combo.itemData(i) == sn for i in
                       range(combo.count())].index(True)
                combo.setCurrentIndex(idx)
            combo.blockSignals(False)

        self.cur_ap = 0 if self.ap_list else -1
        if self.cur_ap >= 0:
            self._show_current_ap()
        self._draw_overview()
        n_aps = len(self.ap_list)
        self._set_running(False)
        self._status(f"{len(self.results)} sweeps analyzed, "
                     f"{n_aps} spikes detected")

    # ----------------------------------------------------------- output ------
    def update_out_lbl(self):
        self.out_lbl.setText("Output: " + self.out_dir)

    def choose_outdir(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Select output folder", self.out_dir)
        if d:
            self.out_dir = d
            self.update_out_lbl()

    def save_csv(self):
        """Export the per-AP table through a save dialog (editable name
        and folder; the pipeline appends its '_AP_results.csv' stem)."""
        if not self.results or self.abf_path is None:
            QtWidgets.QMessageBox.information(self, "Save CSV",
                                               "Load an ABF file first.")
            return
        stem = os.path.splitext(os.path.basename(self.abf_path))[0]
        default = os.path.join(self.out_dir, f"{stem}_AP_results.csv")
        chosen, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save CSV output", default, "CSV files (*.csv)")
        if not chosen:
            return                                    # cancelled
        folder = os.path.dirname(chosen) or self.out_dir
        fname = os.path.basename(chosen)
        if not fname.lower().endswith(".csv"):
            fname += ".csv"
        base_name = os.path.splitext(fname)[0]        # pipeline adds the suffix
        try:
            csv_path = sf.save_results_to_csv(
                self.results, base_name, folder,
                self.stats, self.passive_props)
            QtWidgets.QMessageBox.information(self, "Save CSV",
                                               f"Saved:\n{csv_path}")
            self._status(f"CSV saved: {csv_path}")
        except Exception:
            QtWidgets.QMessageBox.critical(self, "Save CSV failed",
                                           traceback.format_exc())

    def save_figures(self):
        if not self.results or self.abf_path is None:
            QtWidgets.QMessageBox.information(self, "Save Figures",
                                               "Load an ABF file first.")
            return
        base = os.path.splitext(os.path.basename(self.abf_path))[0]
        # ask where the figure files go; the pipeline appends its own
        # descriptive suffixes (_all_sweeps_AP_peaks / _all_AP_overlaid,
        # plus a mean-AP CSV) to the chosen stem, writing PNG+SVG pairs
        chosen, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save Figures — choose file name",
            os.path.join(self.out_dir, base + "_all_sweeps_AP_peaks.png"),
            "PNG images (*.png); SVG vector images (*.svg)")
        if not chosen:
            return                                  # user cancelled
        out_dir = os.path.dirname(chosen) or self.out_dir
        stem = os.path.splitext(os.path.basename(chosen))[0]
        old_fn, old_path = sf.FILENAME, sf.PATH
        old_show = sf.SHOW_PLOTS
        try:
            # the pipeline's figure functions save via _finalize_figure();
            # disable its interactive plt.show() so nothing blocks the GUI
            sf.FILENAME, sf.PATH = stem, out_dir
            sf.SHOW_PLOTS = False
            try:
                sf.visualize_all_sweeps_with_peaks(self.results)
                sf.visualize_mean_ap_overlaid(self.results)
            finally:
                sf.SHOW_PLOTS = old_show
                sf.FILENAME, sf.PATH = old_fn, old_path
            self._status(f"Figures saved to {out_dir}")
        except Exception:
            sf.SHOW_PLOTS = old_show
            sf.FILENAME, sf.PATH = old_fn, old_path
            QtWidgets.QMessageBox.critical(self, "Save Figures failed",
                                           traceback.format_exc())

    # -------------------------------------------------------------- options --
    def show_options(self):
        try:
            prev = getattr(self, "_options_dlg", None)
            if prev is not None and prev.isVisible():
                # already open — just bring it to the front
                prev.raise_(); prev.activateWindow()
                return
            dlg = OptionsDialog(sf)
            dlg._owner = self          # sub-dialogs write back into the window
            self._options_dlg = dlg    # keep alive; 'Apply' writes settings itself
            dlg.show()                 # non-modal: sub-dialogs open freely on top
            self._status("Options dialog open — press 'Apply' to take effect")
        except Exception:
            QtWidgets.QMessageBox.critical(self, "Options",
                                           "Could not open the options dialog:\n"
                                           + traceback.format_exc())


# ================================================================== options ===
def _const_float(mod, attr, default):
    try:
        return float(getattr(mod, attr))
    except (TypeError, ValueError):
        return float(default)


class ApFindDialog(QtWidgets.QDialog):
    """Tunable parameters of AP detection (find_all_aps) and/or AHP
    measurement (calculate_ahp_parameters). mode="det" builds only the
    detection fields, mode="ahp" only the AHP ones, "both" everything.
    On OK the matching module constants and owner's opts dicts are updated."""

    def __init__(self, sf_module, init_opts: dict | None = None,
                 ahp_init: dict | None = None, owner=None, mode="both"):
        super().__init__()
        self._sf = sf_module
        self._owner = owner
        self._mode = mode
        if mode == "det":
            self.setWindowTitle("AP finding parameters")
        elif mode == "ahp":
            self.setWindowTitle("AHP measurement parameters")
        else:
            self.setWindowTitle("AP & AHP finding parameters")
        # default size, but capped to what fits on the user's screen
        # (protects small displays and DPI scaling)
        try:
            _sg = QtWidgets.QApplication.primaryScreen().availableGeometry()
            hcap = max(320, min(840, _sg.height() - 90))
            wcap = min(620, max(480, _sg.width() - 100))
        except Exception:
            wcap, hcap = 620, 780
        self.resize(int(wcap), int(hcap))
        lay = QtWidgets.QVBoxLayout(self)

        # scrollable body — the dialog now carries every AHP tuning constant
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        inner = QtWidgets.QWidget()
        g = QtWidgets.QGridLayout(inner)
        g.setColumnStretch(1, 1)
        self._scroll = scroll          # keep a reference (parented via setWidget)
        init_opts = dict(init_opts or {})
        ahp_init = dict(ahp_init or {})   # defaults for the AHP fields below

        def row(r, label, widget):
            if isinstance(widget, QtWidgets.QLayout):
                g.addLayout(widget, r, 1)
            elif label:
                g.addWidget(QtWidgets.QLabel(label), r, 0, 1, 1)
                g.addWidget(widget, r, 1, 1, 1)

        def _opt(key, default):
            """Value the owner kept from this dialog's last OK,
            falling back to a fresh-session default."""
            try:
                return float(init_opts[key]) if key in init_opts else float(default)
            except (TypeError, ValueError):
                return float(default)

        if self._mode in ("det", "both"):
            self.dvdt = QtWidgets.QDoubleSpinBox(self)
            self.dvdt.setRange(0.0, 50.0); self.dvdt.setSingleStep(0.1)
            self.dvdt.setValue(_const_float(sf_module, "DVDT_THRESHOLD", 2.0))
            row(0, "Dv/dt threshold [mV/ms]", self.dvdt)

            self.minamp = QtWidgets.QDoubleSpinBox(self)
            self.minamp.setRange(0.0, 200.0); self.minamp.setValue(
                float(init_opts.get("min_amplitude",
                                     _const_float(sf_module,
                                                  "MIN_AP_AMPLITUDE_MV", 10.0))))
            row(1, "Min AP amplitude [mV]", self.minamp)

            self.maxrise = QtWidgets.QDoubleSpinBox(self)
            self.maxrise.setRange(1.0, 5000.0); self.maxrise.setValue(
                float(init_opts.get("max_rise_ms",
                                     _const_float(sf_module, "MAX_RISE_MS", 100.0))))
            row(2, "Max rise time [ms]", self.maxrise)

            self.smooth = QtWidgets.QDoubleSpinBox(self)
            self.smooth.setRange(0.0, 20.0); self.smooth.setValue(
                float(init_opts.get("smoothing_ms", 0.5)))
            row(3, "Smoothing window [ms] (0 = off)", self.smooth)

            self.prom = QtWidgets.QDoubleSpinBox(self)
            self.prom.setRange(0.0, 200.0)
            self.prom.setValue(_opt("prominence", 15.0))
            self.use_prom = QtWidgets.QCheckBox("prominence floor")
            self.use_prom.setChecked("prominence" in init_opts)
            wp = QtWidgets.QHBoxLayout(); wp.addWidget(self.use_prom)
            wp.addWidget(QtWidgets.QLabel("[mV]")); wp.addWidget(self.prom)
            row(4, "", wp)

            # NB: never name a widget 'width'/'height' — that shadows the
            # QWidget.width()/height() methods and breaks dialogs built on them
            self.min_width = QtWidgets.QDoubleSpinBox(self)
            self.min_width.setRange(0.0, 100.0)
            self.min_width.setValue(_opt("min_width_ms", 5.0))
            self.use_width = QtWidgets.QCheckBox("min half-width")
            self.use_width.setChecked("min_width_ms" in init_opts)
            ww = QtWidgets.QHBoxLayout(); ww.addWidget(self.use_width)
            ww.addWidget(QtWidgets.QLabel("[ms]")); ww.addWidget(self.min_width)
            row(5, "", ww)

            self.upst = QtWidgets.QDoubleSpinBox(self)
            self.upst.setRange(-100.0, 200.0)
            self.upst.setValue(_opt("min_upstroke", 1.0))
            self.use_up = QtWidgets.QCheckBox("min upstroke")
            self.use_up.setChecked("min_upstroke" in init_opts)
            wu = QtWidgets.QHBoxLayout(); wu.addWidget(self.use_up)
            wu.addWidget(QtWidgets.QLabel("[mV/ms]")); wu.addWidget(self.upst)
            row(6, "", wu)

            self.dnst = QtWidgets.QDoubleSpinBox(self)
            self.dnst.setRange(-200.0, 50.0)
            self.dnst.setValue(_opt("min_downstroke", -2.0))
            self.use_dn = QtWidgets.QCheckBox("min downstroke")
            self.use_dn.setChecked("min_downstroke" in init_opts)
            wd = QtWidgets.QHBoxLayout(); wd.addWidget(self.use_dn)
            wd.addWidget(QtWidgets.QLabel("[mV/ms]")); wd.addWidget(self.dnst)
            row(7, "", wd)

            # NB: foot-snap is a pipeline-internal option of this module
            # (find_all_aps decides); no GUI control -- it always follows the
            # module's own default.
            self.extended = QtWidgets.QCheckBox("extended keys (inspection only)")
            self.extended.setChecked(bool(init_opts.get("extended")))
            row(8, "", self.extended)

        if self._mode in ("ahp", "both"):
            # ---- AHP measurement (calculate_ahp_parameters) ---------------------
            ahp_lab = QtWidgets.QLabel("AHP measurement")
            try:
                f = ahp_lab.font(); f.setWeight(75); ahp_lab.setFont(f)
            except Exception:
                pass
            row(12, "", ahp_lab)

            self.ahp_search = QtWidgets.QDoubleSpinBox(self)
            self.ahp_search.setRange(50.0, 10000.0); self.ahp_search.setSingleStep(50.0)
            self.ahp_search.setValue(_const_float(sf_module, "AHP_MAX_SEARCH_MS", 500.0))
            row(13, "Max search after peak [ms]", self.ahp_search)

            self.ahp_minamp = QtWidgets.QDoubleSpinBox(self)
            self.ahp_minamp.setRange(0.01, 50.0); self.ahp_minamp.setSingleStep(0.1)
            self.ahp_minamp.setValue(_const_float(sf_module, "AHP_MIN_AMPLITUDE", 1.0))
            row(14, "Min AHP amplitude [mV]", self.ahp_minamp)

            self.ahp_trunc = QtWidgets.QCheckBox(
                "allow truncated AHP (cut at the next spike)")
            self.ahp_trunc.setChecked(bool(ahp_init.get("allow_truncated", True)))
            row(15, "", self.ahp_trunc)

            # ---- all remaining AHP tuning constants -----------------------------
            # These module constants are read at call time by the pipeline's AHP
            # code, so editing them here changes every subsequent measurement.
            _AHP_CONSTS = [
                ("AHP_SMOOTH_MS", "Detection smoothing [ms]",
                 "Moving-average width for trough detection (1.5-2 if noisy)."),
                ("AHP_MIN_PROM_MV", "Min trough prominence [mV]",
                 "Effective floor = max(this, 4 sigma)."),
                ("AHP_RISE_MIN_MV", "Min rise after trough [mV]",
                 "Effective floor = max(this, 3 sigma)."),
                ("AHP_SUSTAIN_MS", "Sustained-rise window [ms]",
                 "Rise required after a trough to accept it."),
                ("AHP_REPOL_FRAC", "Repolarisation finished (x peak |dV/dt|)",
                 "Downstroke 'done' when |dV/dt| < this x peak |dV/dt|."),
                ("AHP_SLOW_SLOPE", "'Slow' slope floor [mV/ms]",
                 "Absolute floor for the repolarisation-end test."),
                ("AHP_HOLD_MS", "Slow-slope hold time [ms]",
                 "Slope condition must hold this long (noise guard)."),
                ("AHP_BL_HOLD_MS", "Baseline-return hold [ms]",
                 "How long a return to baseline must hold to end the AHP epoch."),
                ("AHP_READMIT_MV", "ADP re-dip depth [mV]",
                 "Reject 'returns' if V later dives this deep again."),
                ("AHP_STRONG_FRAC", "Late trough: rise (x depth)",
                 "Late troughs need recovery >= max(STRONG_MIN, frac x depth)."),
                ("AHP_STRONG_MIN_MV", "Late trough: min rise [mV]", ""),
                ("AHP_KNEE_FRAC", "Knee slope (x downstroke speed)",
                 "Passive-decay test for monotone ramps/steps."),
                ("AHP_KNEE_ABS", "Knee absolute cap [mV/ms]", ""),
                ("AHP_HW_FACTOR", "Fallback window x half-width",
                 "Fallback search window = clip(this x half_width, MIN, MAX)."),
                ("AHP_MIN_WIN_MS", "Fallback window min [ms]", ""),
                ("AHP_MAX_WIN_MS", "Fallback window max [ms]", ""),
                ("AHP_MAX_LATENCY_MS", "Max peak->trough latency [ms]",
                 "Hard cap for the fallback branches only."),
                ("AHP_TAKEOFF_SLOPE", "Next-upstroke takeoff slope [mV/ms]",
                 "Sustained fast rise marking the next upstroke (truncated AHPs)."),
                ("AHP_PRE_REST_MS", "Sweep-start rest estimate [ms]",
                 "Window median used as resting level for amplitude fallback."),
            ]
            sec = QtWidgets.QLabel("Tuning constants")
            try:
                f_ = sec.font(); f_.setWeight(75); sec.setFont(f_)
            except Exception:
                pass
            row(16, "", sec)
            self._ahp_spins = {}
            r_row = 17
            for name_, label_, tip_ in _AHP_CONSTS:
                try:
                    dflt = float(getattr(sf_module, name_))
                except (TypeError, ValueError):
                    dflt = 0.5
                sp_ = QtWidgets.QDoubleSpinBox(self)
                sp_.setRange(-1e6, 1e6)
                sp_.setDecimals(4 if abs(dflt) < 1 else 2)
                sp_.setSingleStep(0.1 if abs(dflt) < 5 else 1.0)
                try:
                    sp_.setValue(max(-1e5, min(float(dflt), 1e5)))
                except (TypeError, ValueError):
                    sp_.setValue(0.5)
                sp_.setToolTip(f"{name_} — {tip_}" if tip_ else name_)
                self._ahp_spins[name_] = sp_
                row(r_row, label_, sp_)
                r_row += 1

        if self._mode in ("det", "both"):
            self.use_upfrac = QtWidgets.QCheckBox("upstroke consistency")
            self.use_upfrac.setChecked(bool(init_opts.get("min_upstroke_frac")))
            self.upfrac = QtWidgets.QDoubleSpinBox(self)
            self.upfrac.setRange(0.01, 1.0); self.upfrac.setValue(
                float(init_opts.get("min_upstroke_frac", 0.15)))
            w1 = QtWidgets.QHBoxLayout(); w1.addWidget(self.use_upfrac)
            w1.addWidget(QtWidgets.QLabel("x median")); w1.addWidget(self.upfrac)
            row(11, "", w1)

            self.use_ampfrac = QtWidgets.QCheckBox("amplitude consistency")
            self.use_ampfrac.setChecked(bool(init_opts.get("min_amplitude_frac")))
            self.ampfrac = QtWidgets.QDoubleSpinBox(self)
            self.ampfrac.setRange(0.01, 1.0); self.ampfrac.setValue(
                float(init_opts.get("min_amplitude_frac", 0.4)))
            w2 = QtWidgets.QHBoxLayout(); w2.addWidget(self.use_ampfrac)
            w2.addWidget(QtWidgets.QLabel("x median")); w2.addWidget(self.ampfrac)
            row(10, "", w2)

        # floating hints for every option (tooltip on hover)
        # floating hints — applied only to the widgets this mode built
        _HINTS = [
            ("dvdt", "dV/dt-foot level used to position the AP threshold "
                     "(foot = max(0.5, this)). NOT a noise filter; also "
                     "syncs the module constant DVDT_THRESHOLD."),
            ("minamp", "Hard amplitude floor (min_amplitude). An explicit "
                     "value overrides the detector default of 30 mV."),
            ("maxrise", "Upper bound on threshold->peak rise time; events "
                     "longer than this are rejected ('rise_too_long')."),
            ("smooth", "Savitzky-Golay smoothing window for candidates and "
                     "slopes. 0 disables smoothing."),
            ("prom", "Absolute prominence floor on the smoothed trace (mV, "
                     "not %). Also raises the min-amplitude floor."),
            ("min_width", "Reject narrower than this many ms — kills spike-like "
                     "stimulus artifacts; keep off for neuronal data."),
            ("upst", "Explicit peak upstroke slope gate [mV/ms]; also gates "
                     "the sustained mean upstroke at 0.25x of it."),
            ("dnst", "Extra slope gate on repolarisation — applied in "
                     "addition to the drop-based check if set."),
            ("upfrac", "Reject validated candidates whose peak upstroke is "
                     "below this x median across the sweep "
                     "('inconsistent_upstroke')."),
            ("ampfrac", "Reject validated candidates whose amplitude is "
                     "below this x median across the sweep "
                     "('inconsistent_amplitude')."),
            ("extended", "Append extra keys (flags, apd50/90, cycle_length, "
                     "snr, threshold_method) to AP dicts. Not exported "
                     "in CSV; enable for inspection only."),
        ]
        for attr_, tip_ in _HINTS:
            w_ = getattr(self, attr_, None)
            if w_ is not None:
                try:
                    w_.setToolTip(tip_)
                except Exception:
                    pass

        btns = QtWidgets.QHBoxLayout()
        ok = QtWidgets.QPushButton("OK")
        ok.clicked.connect(self._do_ok)
        cancel = QtWidgets.QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        btns.addStretch(1); btns.addWidget(ok); btns.addWidget(cancel)
        # wire the scroll body into the dialog (was orphaned before — the
        # unparented inner widget got garbage-collected together with all its
        # fields, hence 'C++ object already deleted' crashes)
        scroll.setWidget(inner)
        lay.addWidget(scroll, 1)
        lay.addLayout(btns)

    def _do_ok(self):
        det = self._mode in ("det", "both")
        ahp = self._mode in ("ahp", "both")
        if det:
            try:      # keep the module constant in sync (CSV column uses it)
                self._sf.DVDT_THRESHOLD = self.dvdt.value()
            except Exception:
                pass
            try:
                self._sf.MIN_AP_AMPLITUDE_MV = self.minamp.value()
                self._sf.MAX_RISE_MS = self.maxrise.value()
            except Exception:
                pass
        if ahp:
            try:
                self._sf.AHP_MAX_SEARCH_MS = self.ahp_search.value()
                self._sf.AHP_MIN_AMPLITUDE = self.ahp_minamp.value()
            except Exception:
                pass
            for name_, spin_ in getattr(self, "_ahp_spins", {}).items():
                try:
                    setattr(self._sf, name_, float(spin_.value()))
                except Exception:
                    pass
        if self._owner is not None:
            if det:
                self._owner._detect_opts = self.result_opts()
            if ahp:
                self._owner._ahp_opts = {
                    "max_search_ms": self.ahp_search.value(),
                    "min_ahp_amplitude": self.ahp_minamp.value(),
                    "allow_truncated": self.ahp_trunc.isChecked()}
        self.accept()

    def result_opts(self):
        opts = {"min_amplitude": self.minamp.value(),
                "smoothing_ms": self.smooth.value(),
                "max_rise_ms": self.maxrise.value()}
        if self.use_prom.isChecked():
            opts["prominence"] = self.prom.value()
        if self.use_width.isChecked():
            opts["min_width_ms"] = self.min_width.value()
        if self.use_up.isChecked():
            opts["min_upstroke"] = self.upst.value()
        if self.use_dn.isChecked():
            opts["min_downstroke"] = self.dnst.value()
        if self.use_upfrac.isChecked():
            opts["min_upstroke_frac"] = self.upfrac.value()
        if self.use_ampfrac.isChecked():
            opts["min_amplitude_frac"] = self.ampfrac.value()
        if self.extended.isChecked():
            opts["extended"] = True
        return opts



class OptionsDialog(QtWidgets.QDialog):
    """Main options dialog: sweeps / identity / figure output, plus buttons
    that open the AP-finding and AHP parameter sub-dialogs."""

    _DEFAULTS = {"EXCLUDED_SWEEPS": [], "CELL_ID": None, "CONDITION": "Ctrl",
                 "FIG_DPI": 600}
    _owner = None        # set by MainWindow.show_options; sub-dialogs use it

    def __init__(self, sf_module):
        super().__init__()
        self._sf = sf_module
        self.setWindowTitle("Analysis Options")
        self.resize(470, 320)
        lay = QtWidgets.QVBoxLayout(self)
        g = QtWidgets.QGridLayout()
        g.setColumnStretch(1, 1)

        def add_row(r, label, widget):
            if isinstance(widget, QtWidgets.QLayout):
                g.addLayout(widget, r, 1)
            elif label:
                g.addWidget(QtWidgets.QLabel(label), r, 0, 1, 1)
                g.addWidget(widget, r, 1, 1, 1)

        try:
            exc_txt = ", ".join(str(x) for x in
                                getattr(sf_module, "EXCLUDED_SWEEPS", []))
        except TypeError:
            exc_txt = ""
        self.excluded = QtWidgets.QLineEdit(exc_txt)
        self.excluded.setPlaceholderText("comma separated, e.g. 14, 15, 16")
        add_row(0, "Excluded sweeps", self.excluded)

        self.cell_id = QtWidgets.QLineEdit(
            str(getattr(sf_module, "CELL_ID", "") or ""))
        add_row(1, "Cell ID", self.cell_id)

        self.condition = QtWidgets.QLineEdit(
            str(getattr(sf_module, "CONDITION", "") or ""))
        add_row(2, "Condition", self.condition)

        try:
            dpi_val = int(getattr(sf_module, "FIG_DPI", 600))
        except (TypeError, ValueError):
            dpi_val = 600
        dpi_val = max(72, min(dpi_val, 1200))
        self.dpi = QtWidgets.QSpinBox(self)
        self.dpi.setRange(72, 1200); self.dpi.setValue(dpi_val)
        add_row(3, "Figure DPI (PNG)", self.dpi)

        # ---- unit scaling coefficients --------------------------------------
        def _coef(attr, default):
            try:
                return float(getattr(sf_module, attr))
            except (TypeError, ValueError):
                return float(default)

        self.time_coef = QtWidgets.QDoubleSpinBox(self)
        self.time_coef.setRange(1e-6, 1e7); self.time_coef.setDecimals(5)
        self.time_coef.setValue(_coef("TIME_COEFFICIENT", 1000.0))
        self.time_coef.setToolTip(
            "Multiplier applied to sweepX when reading samples (pyabf stores "
            "time in seconds).")
        add_row(4, "Time coefficient ×", self.time_coef)

        self.volt_coef = QtWidgets.QDoubleSpinBox(self)
        self.volt_coef.setRange(1e-6, 1e7); self.volt_coef.setDecimals(5)
        self.volt_coef.setValue(_coef("VOLTAGE_COEFFICIENT", 1.0))
        self.volt_coef.setToolTip("Multiplier applied to voltage samples.")
        add_row(5, "Voltage coefficient ×", self.volt_coef)

        self.cur_coef = QtWidgets.QDoubleSpinBox(self)
        self.cur_coef.setRange(1e-6, 1e7); self.cur_coef.setDecimals(5)
        self.cur_coef.setValue(_coef("CURRENT_COEFFICIENT", 0.001))
        self.cur_coef.setToolTip(
            "Multiplier applied to current samples (e.g. pA -> nA).")
        add_row(6, "Current coefficient ×", self.cur_coef)

        hint = QtWidgets.QLabel(
            "Detection and AHP parameters live in the two sub-dialogs; they "
            "take effect on the next 'Detect APs' run. Unit coefficients apply "
            "to sample reads made after this dialog closes.")
        hint.setWordWrap(True)
        add_row(7, "", hint)

        btnrow = QtWidgets.QHBoxLayout()
        b_det = QtWidgets.QPushButton("AP finding parameters…")
        b_det.setToolTip(
            "Thresholds and gates of find_all_aps (detection). "
            "Takes effect on the next 'Detect APs' run.")
        b_det.clicked.connect(lambda: self._open_apfind("det"))
        btnrow.addWidget(b_det)
        b_ahp = QtWidgets.QPushButton("AHP parameters…")
        b_ahp.setToolTip(
            "Measurement parameters of calculate_ahp_parameters (search "
            "window, amplitude floor, tuning constants). "
            "Takes effect on the next 'Detect APs' run.")
        b_ahp.clicked.connect(lambda: self._open_apfind("ahp"))
        btnrow.addWidget(b_ahp)
        add_row(8, "", btnrow)

        btns = QtWidgets.QHBoxLayout()
        ok = QtWidgets.QPushButton("Apply")
        ok.clicked.connect(self.apply_and_close)   # write settings, then close
        cancel = QtWidgets.QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        btns.addStretch(1); btns.addWidget(ok); btns.addWidget(cancel)
        lay.addLayout(g)
        lay.addLayout(btns)

    def _open_apfind(self, mode="both"):
        """Open the AP-finding or AHP-parameters sub-dialog (mode)."""
        if not hasattr(self, "_apfind_subd"):
            self._apfind_subd = {}      # one reference per mode
        prev = self._apfind_subd.get(mode)
        if prev is not None and prev.isVisible():
            # already open — just bring it to the front
            prev.raise_(); prev.activateWindow()
            self._status_note("AP & AHP parameters already open")
            return
        try:
            d = ApFindDialog(self._sf, mode=mode,
                             init_opts=self._owner._detect_opts,
                             ahp_init=self._owner._ahp_opts, owner=self._owner)
            # plain TOP-LEVEL window (no setParent): child dialogs of a
            # visible dialog fail to materialize on some Windows/DPI setups,
            # while this pattern works — it is exactly how the Mean AP dialog
            # opens. The reference must outlive this Options window, so keep
            # it both here and on the owner (the main window).
            self._apfind_subd[mode] = d
            if self._owner is not None:
                try:
                    setattr(self._owner, f"_apfind_{mode}_dlg", d)
                except Exception:
                    pass
            self._fit_screen(d)
            d.show()
            d.raise_(); d.activateWindow()    # bring to front, take focus
            self._status_note("AP & AHP parameters opened")
        except Exception:
            QtWidgets.QMessageBox.critical(
                self, "AP & AHP parameters",
                "Could not open the parameter dialog:\n"
                + traceback.format_exc())

    def _status_note(self, msg):
        """Route a small status hint to the main window's status bar
        (OptionsDialog itself has no status bar)."""
        o = self._owner
        if o is not None and hasattr(o, "_status"):
            try:
                o._status(msg)
            except Exception:
                pass

    def _fit_screen(self, dlg):
        """Resize a dialog so it fits the visible screen and center it over
        this window (or the screen) — protects small displays / DPI scaling."""
        try:
            screen = QtWidgets.QApplication.primaryScreen()
            geo = screen.availableGeometry() if screen is not None else None
        except Exception:
            geo = None
        # NOTE: dlg.size().width()/height(), never dlg.width()/height()
        sw, sh = dlg.sizeHint().width(), dlg.sizeHint().height()
        if geo is not None and geo.isValid():
            sw = min(sw, max(420, geo.width() - 100))
            sh = min(sh, max(300, geo.height() - 90))
        dlg.resize(int(max(420, sw)), int(max(300, sh)))
        pg = self.geometry()
        if not (pg.isValid() and pg.width() > 1):
            pg = geo
        if pg is None or not pg.isValid():
            return                              # leave default position
        x = pg.x() + max(0, (pg.width() - sw) // 2)
        y = pg.y() + max(0, (pg.height() - sh) // 2)
        dlg.move(int(x), int(y))

    def apply_and_close(self):
        """'Apply': push settings into the pipeline, then close."""
        self.apply()
        self.accept()

    def apply(self):
        """Write identity / sweeps / DPI / unit coefficients into the pipeline."""
        sf = self._sf
        try:
            sf.EXCLUDED_SWEEPS = [int(x) for x in
                self.excluded.text().replace(" ", "").split(",") if x.strip()]
        except ValueError:
            pass
        sf.CELL_ID = self.cell_id.text() or None
        sf.CONDITION = self.condition.text() or None
        try:
            sf.FIG_DPI = int(self.dpi.value())
        except Exception:
            pass
        # unit scaling coefficients (read at call time by _read_sweep)
        for attr, spin in (("TIME_COEFFICIENT", self.time_coef),
                            ("VOLTAGE_COEFFICIENT", self.volt_coef),
                            ("CURRENT_COEFFICIENT", self.cur_coef)):
            try:
                setattr(sf, attr, float(spin.value()))
            except AttributeError:
                pass



# ==================================================================== entry ===
def main():
    app = QtWidgets.QApplication(sys.argv)
    w = MainWindow()
    w.resize(1200, 800)
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()