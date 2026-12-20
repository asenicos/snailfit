
# -*- coding: utf-8 -*-
"""
Electrophysiology Analysis Pipeline (TECC / current-clamp ABF recordings)
Detects action potentials (APs), measures AP shape / kinetics / AHP,
ISI & accommodation statistics, passive membrane properties (Rin, Cm, tau),
and produces console reports, figures (SVG/PNG) and a per-AP CSV table.

(c) asenic 2026
"""
#pip install numpy scipy matplotlib pyabf
from __future__ import annotations
import os
import csv
import warnings
from typing import List, Dict, Optional, Any
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks, savgol_filter, peak_widths, peak_prominences
from scipy.optimize import curve_fit
from scipy.integrate import trapezoid   # NumPy-2-safe replacement for np.trapz
import pyabf
try:
    _trapezoid = np.trapezoid          # numpy >= 2.0
except AttributeError:                 # numpy < 2.0
    _trapezoid = np.trapz

# ============================================================
# USER DEFINED CONSTANTS
# ============================================================
PATH     = "d:/2020/snails/results/rats/sim/Pyr/"
FILENAME = "24n29001.abf"   # Input ABF file

# Cell identification (None if not applicable)
CELL_ID   = "Pyr"
CONDITION = "Ctrl"                   # e.g. "Control", "Drug_X_10uM"

VOLTAGE_CHANNEL = 0                # Voltage recording channel
CURRENT_CHANNEL = 1                # Current channel (None if not available)

# --- Sweeps to exclude everywhere (0-indexed) ----------------
EXCLUDED_SWEEPS = []   # e.g. [14, 15, ...] -- sweeps skipped everywhere


# Unit conversion (multiply raw data by these)
TIME_COEFFICIENT    = 1000.0       # -> ms
VOLTAGE_COEFFICIENT = 1.0          # -> mV
CURRENT_COEFFICIENT = 1.0         # -> nA (e.g. 1000.0 for pA -> nA)

# --- AP detection / validation -------------------------------
DVDT_THRESHOLD      = 2.0          # mV/ms, foot (threshold) dV/dt criterion
MAX_RISE_MS         = 100.0        # ms, maximum threshold->peak rise time
MIN_AP_AMPLITUDE_MV = 10.0         # mV, minimum AP amplitude (vs rest)

# --- Passive membrane properties (time windows in ms) --------
# None = auto-detect from sweep duration
#rats
BASELINE_START_MS     = None       # None = start of sweep
BASELINE_END_MS       = 100.0     # None = first 10% of sweep
STEADY_STATE_START_MS = 1270.00     # None = last 20% of sweep
STEADY_STATE_END_MS   = 1319.0     # None = end of sweep
TAU_FIT_START_MS      = 1221.0     # None = BASELINE_END_MS
TAU_FIT_END_MS        = 1256.0     # None = STEADY_STATE_START_MS
PASSIVE_SWEEP_NUMBER  = 5         # sweep used for passive properties

# --- Output / behaviour --------------------------------------
SHOW_PLOTS = True                  # display figures on screen
FIG_DPI    = 600                   # PNG resolution
DEBUG      = True                # verbose per-AP debug messages

# --- AHP trough-detection tuning ------------------------------
AHP_SMOOTH_MS      = 1.0     # moving-average width for DETECTION only (1.5-2 if noisy)
AHP_MIN_PROM_MV    = 0.5     # min trough prominence; effective = max(this, 4*sigma)
AHP_RISE_MIN_MV    = 0.5     # min rise after trough; effective = max(this, 3*sigma)
AHP_SUSTAIN_MS     = 1.5     # ... within this time after the trough
AHP_REPOL_FRAC     = 0.10    # downstroke "finished" when |dV/dt| < this * peak |dV/dt|
AHP_SLOW_SLOPE     = 0.25    # mV/ms absolute floor for the test above
AHP_HOLD_MS        = 0.5     # slope condition must hold this long (noise guard)
AHP_HW_FACTOR      = 10.0    # fallback window = clip(this * half_width, MIN, MAX)
AHP_MIN_WIN_MS     = 1
AHP_MAX_WIN_MS     = 500.0
AHP_MAX_LATENCY_MS = 100.0   # hard peak->trough cap for fallback branches only
AHP_BL_HOLD_MS     = 2.0     # V must stay above baseline this long to end the AHP
AHP_READMIT_MV     = 1.0     # reject ADP "returns" if V later dives this deep again
AHP_STRONG_FRAC    = 0.25    # late troughs need recovery >= max(STRONG_MIN, FRAC*depth)
AHP_STRONG_MIN_MV  = 1.0
AHP_KNEE_FRAC      = 0.03    # "passive decay" slope = max(SLOW_SLOPE, min(FRAC*peak, ABS))
AHP_KNEE_ABS       = 1.0

_UNSET = object()   # sentinel: "read the USER CONSTANT at CALL time"

# ============================================================
# SMALL HELPERS
# ============================================================

# ------------------------------------------------------------------
# _fmt
# Goal:   safe console formatting of numbers/strings
# Inputs: value, fmt=None
# Output: string ('N/A', finite float/int str, or the value itself)
# ------------------------------------------------------------------

def _fmt(value: Any, spec: str = ".2f") -> str:
    """Safe numeric formatting: 'N/A' for None/non-finite, str(value) for non-numerics."""
    if value is None:
        return "N/A"
    try:
        if not np.isfinite(value):
            return "N/A"
        return format(float(value), spec)
    except (TypeError, ValueError):
        return str(value)



# ------------------------------------------------------------------
# csv_value
# Goal:   convert scalars to CSV-safe native types
# Inputs: value (any scalar)
# Output: int/float/bool/str or empty string for None/NaN/inf
# ------------------------------------------------------------------

def csv_value(v: Any) -> Any:
    """CSV-safe scalar: native types, empty cell for None/NaN/inf."""
    if v is None:
        return ''
    if isinstance(v, (bool, np.bool_)):      # np.bool was removed in NumPy >= 1.24
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return float(v) if np.isfinite(v) else ''
    return v



# ------------------------------------------------------------------
# _finalize_figure
# Goal:   single exit point for figures: save -> show -> close
# Inputs: fig, save_base or path
# Output: None (saves .svg/.png; shows only if SHOW_PLOTS)
# ------------------------------------------------------------------

def _finalize_figure(fig, save_base: Optional[str] = None,
                     path: Optional[str] = None) -> None:
    """Single exit point for every figure: save (SVG+PNG) -> show -> close."""
    if save_base is not None:
        path = path or PATH
        os.makedirs(path, exist_ok=True)
        svg_path = os.path.join(path, save_base + ".svg")
        png_path = os.path.join(path, save_base + ".png")
        fig.savefig(svg_path, format='svg', bbox_inches='tight')
        fig.savefig(png_path, format='png', dpi=FIG_DPI, bbox_inches='tight')
        print(f"  Saved: {svg_path}")
        print(f"  Saved: {png_path}")
    if SHOW_PLOTS:
        plt.show()
    plt.close(fig)



# ------------------------------------------------------------------
# _read_sweep
# Goal:   load one sweep from the ABF as working-unit arrays
# Inputs: abf, sweep_number, channel=VOLTAGE_CHANNEL
# Output: (time_ms, voltage_mV [, current_nA]) copies
# ------------------------------------------------------------------

def _read_sweep(abf: pyabf.ABF, sweep_number: int, channel: int = VOLTAGE_CHANNEL):
    """One sweep as independent array copies in working units (ms, mV or nA)."""
    abf.setSweep(sweep_number, channel=channel)
    time = np.array(abf.sweepX, copy=True) * TIME_COEFFICIENT
    coef = CURRENT_COEFFICIENT if channel == CURRENT_CHANNEL else VOLTAGE_COEFFICIENT
    data = np.array(abf.sweepY, copy=True) * coef
    return time, data



# ------------------------------------------------------------------
# _ap_plot_window
# Goal:   display window around one AP (bounded by neighbours)
# Inputs: t, v, peak-related indices/time + margins
# Output: (t0, t1) window for plotting
# ------------------------------------------------------------------

def _ap_plot_window(time, voltage, res, prev_peak_t=None, next_peak_t=None):
    """Display window around one AP from local-baseline crossings, bounded by
    neighbouring peaks, with 2x half-width margins."""
    peak_t = res['peak_time']
    thr_t  = res['threshold_time']
    peak_idx = int(np.argmin(np.abs(time - peak_t)))
    thr_idx  = int(np.argmin(np.abs(time - thr_t)))
    local_bl = res.get('local_baseline', np.nan)
    hw = res.get('half_width', 5.0)
    if hw is None or not np.isfinite(hw) or hw <= 0:
        hw = 5.0

    plot_start = peak_t - 10.0 * hw          # fallbacks
    plot_end   = peak_t + 40.0 * hw

    if np.isfinite(local_bl):
        # LEFT: last upward baseline crossing before threshold
        max_left_t = (prev_peak_t + thr_t) / 2.0 if prev_peak_t is not None else thr_t - 50.0
        left_crossing_t = None
        for j in range(thr_idx - 1, -1, -1):
            if time[j] < max_left_t:
                break
            if voltage[j] <= local_bl and voltage[j + 1] > local_bl:
                left_crossing_t = time[j]
                break

        # RIGHT: first upward baseline crossing after AHP minimum
        max_right_t = (peak_t + next_peak_t) / 2.0 if next_peak_t is not None else peak_t + 200.0
        ahp_min_t = res.get('ahp_min_time', np.nan)
        start_idx = int(np.argmin(np.abs(time - ahp_min_t))) if np.isfinite(ahp_min_t) else peak_idx
        right_crossing_t = None
        for j in range(start_idx, len(voltage) - 1):
            if time[j] > max_right_t:
                break
            if voltage[j] <= local_bl and voltage[j + 1] > local_bl:
                right_crossing_t = time[j + 1]
                break

        plot_start = (left_crossing_t - 2.0 * hw) if left_crossing_t is not None \
            else max(time[0], thr_t - 5.0 * hw)
        if right_crossing_t is not None:
            plot_end = right_crossing_t + 2.0 * hw
        else:
            ahp_ret = res.get('ahp_return_time', np.nan)
            plot_end = (ahp_ret + 5.0 * hw) if np.isfinite(ahp_ret) else peak_t + 40.0 * hw

    return max(time[0], plot_start), min(time[-1], plot_end)


# ============================================================
# SECTION 1: CORE AP DETECTION
# ============================================================
# The exact key set / order of the code_resolving 4.3 result dicts -- the
# default output format of find_all_aps (extra keys only with extended=True).
AP_RESULT_KEYS_43: tuple = ("found", "ap_number", "peak_time", "peak_voltage",
                            "threshold_time", "threshold_voltage", "amplitude",
                            "half_width", "width_20", "rise_time", "fall_time",
                            "max_dvdt", "min_dvdt", "resting_baseline",
                            "local_baseline", "half_amplitude_voltage",
                            "time_to_half_rise", "time_to_max_rise_slope",
                            "time_to_max_decay_slope", "local_bl_center_time",
                            "area_under_ap", "threshold20_time",
                            "threshold20_voltage")


# --------------------------------------------------------------------- helpers


# ------------------------------------------------------------------
# _odd
# Goal:   force an integer to be odd, clamped to a valid Savitzky-Golay range
# Inputs: win (and n when given)
# Output: int usable as SG window
# ------------------------------------------------------------------

def _odd(n: int) -> int:
    n = int(n)
    return n if n % 2 == 1 else n + 1



# ------------------------------------------------------------------
# _mad_sigma
# Goal:   robust noise level from median absolute deviation
# Inputs: x (array)
# Output: float sigma
# ------------------------------------------------------------------

def _mad_sigma(x: np.ndarray) -> float:
    """Robust sigma from the median absolute deviation (outlier-resistant)."""
    if x.size < 3:
        return 0.0
    med = np.median(x)
    return float(1.4826 * np.median(np.abs(x - med)))



# ------------------------------------------------------------------
# _savgol_window
# Goal:   usable odd SG window for filter width win on data of length n
# Inputs: win, n
# Output: int
# ------------------------------------------------------------------

def _savgol_window(win: int, n: int) -> int:
    return _odd(max(5, min(int(win), 501, n - 1 if n % 2 == 0 else n)))



# ------------------------------------------------------------------
# _savgol_smooth
# Goal:   Savitzky-Golay smoothing; identity when data too short
# Inputs: x, win
# Output: smoothed ndarray
# ------------------------------------------------------------------

def _savgol_smooth(x: np.ndarray, win: int) -> np.ndarray:
    n = x.size
    if n < 7:
        return x.astype(float).copy()
    return savgol_filter(x, _savgol_window(win, n), 2, mode="interp")



# ------------------------------------------------------------------
# _savgol_slope
# Goal:   Savitzky-Golay first derivative (less noise-biased)
# Inputs: x, win, dt
# Output: ndarray dV/dt
# ------------------------------------------------------------------

def _savgol_slope(x: np.ndarray, win: int, dt: float) -> np.ndarray:
    """Savitzky-Golay first derivative (far less noise-biased than np.gradient)."""
    n = x.size
    if n < 7:
        return np.gradient(x, dt)
    return savgol_filter(x, _savgol_window(win, n), 2, deriv=1, delta=dt,
                         mode="interp")


# ------------------------------------------------------------------ the detector


# ------------------------------------------------------------------
# find_all_aps
# Goal:   detect + measure every AP in a sweep (2-pass: candidates then validation)
# Inputs: time, voltage; optional window/validation params
# Output: list of per-AP dicts (4.3 layout: 23 keys by default); rejections -> reject_log if given
# ------------------------------------------------------------------

def find_all_aps(time: np.ndarray, voltage: np.ndarray,
                 t_start: Optional[float] = None, t_end: Optional[float] = None,
                 prominence: Optional[float] = None,
                 dvdt_min: Optional[float] = None,
                 foot_snap: bool = True,          # NEW in 5.9, default OFF:
                    # snap threshold to the negative peak / dV/dt sign change
                    # of biphasic extracellular spikes (see module docstring)
                 foot_snap_span_ms: float = 3.0,   # initial-deflection search window
                 max_rise_ms: Optional[float] = None,
                 min_upstroke: Optional[float] = None,
                 min_downstroke: Optional[float] = None,
                 debug: bool = False,
                 reject_log: Optional[List[Dict[str, Any]]] = None,
                 smoothing_ms: float = 0.5,
                 min_width_ms: Optional[float] = None,
                 min_upstroke_frac: Optional[float] = None,
                 min_amplitude_frac: Optional[float] = None,
                 min_amplitude: Optional[float] = None,
                 extended: bool = False) -> List[Dict[str, Any]]:
    """Detect and measure every AP in a sweep.

    Returns a list of per-AP dicts: by default EXACTLY the 23 keys of the
    4.3 output, in the original order, plain Python scalars (pass
    ``extended=True`` to append flags / apd50 / apd90 / cycle_length /
    snr / threshold_method).  Candidates that cannot be
    validated or measured are excluded from the list, but each rejection is
    appended to ``reject_log`` (if a list is passed) with a reason; set
    ``debug=True`` to print them.  See the module docstring for the full
    description of the adaptive parameters and units.
    """
    # ---------------------------------------------------------------- logging
    def _log(reason: str, detail: str = "", **extra: Any) -> None:
        rec = {"reason": reason, "detail": detail}
        rec.update(extra)
        if isinstance(reject_log, list):
            reject_log.append(rec)
        if debug:
            print(f"  [AP-det] {reason}" + (f" ({detail})" if detail else ""))

    # --------------------------------------------------- 0. input hygiene ----
    time = np.asarray(time, dtype=float).ravel()
    voltage = np.asarray(voltage, dtype=float).ravel()
    if time.size != voltage.size:
        raise ValueError(f"time and voltage must have the same length "
                         f"({time.size} vs {voltage.size})")
    if time.size < 2:
        return []

    ok = np.isfinite(time) & np.isfinite(voltage)
    if not ok.all():
        bad = np.where(~ok)[0]
        splits = np.where(np.diff(bad) > 1)[0]
        max_run = max(len(r) for r in np.split(bad, splits + 1))
        if bad.size <= 0.05 * time.size and max_run <= 50:
            # isolated holes -> linear interpolation keeps the uniform grid
            idx = np.arange(time.size)
            good = idx[ok]
            time = np.interp(idx, good, time[ok])
            voltage = np.interp(idx, good, voltage[ok])
            _log("nonfinite_interpolated",
                 f"{bad.size} samples filled by linear interpolation")
        else:
            time, voltage = time[ok], voltage[ok]
            _log("nonfinite_dropped", f"{bad.size} non-finite samples dropped")

    order = np.argsort(time, kind="stable")
    time, voltage = time[order], voltage[order]
    dt_arr = np.diff(time)
    if dt_arr.size and (dt_arr <= 0).any():          # duplicated timestamps
        keep = np.ones(time.size, bool)
        keep[1:] = dt_arr > 0
        time, voltage = time[keep], voltage[keep]

    t0 = time[0] if t_start is None else float(t_start)
    t1 = time[-1] if t_end is None else float(t_end)
    m = (time >= t0) & (time <= t1)
    t, v = time[m].copy(), voltage[m].copy()
    if t.size < 25:
        _log("window_too_short", f"{t.size} samples in the analysis window")
        return []
    dt = float(np.median(np.diff(t)))
    if not np.isfinite(dt) or dt <= 0:
        return []

    # ------------------------------------------- 1. units & sweep statistics -
    to_ms = 1000.0 if dt < 0.005 else 1.0            # seconds -> ms
    if to_ms != 1.0:
        t = t * to_ms
        dt = float(np.median(np.diff(t)))
        _log("time_units_rescaled",
             "time base looks like seconds -> converted to ms internally; "
             "outputs are converted back to the input units")
    out_scale = 1.0 / to_ms        # ms -> native units, for time-like outputs
    dvdt_scale = to_ms             # mV/ms -> mV per native time unit

    n = t.size
    sigma = max(_mad_sigma(np.diff(v)) / np.sqrt(2.0), 1e-6)
    resting_baseline = float(np.percentile(v, 10))
    if smoothing_ms and smoothing_ms > 0:
        sw = int(round(smoothing_ms / dt))
        v_s = _savgol_smooth(v, sw)
        dvdt_s = _savgol_slope(v, sw, dt)
        sg_eff = float(_savgol_window(sw, n))     # correlation length of dvdt_s
    else:                                          # smoothing disabled
        v_s = v.copy()
        dvdt_s = np.gradient(v, t)
        sg_eff = 2.0
    sigma_slope = _mad_sigma(dvdt_s)

    # ----------------------------------------------- 2. adaptive thresholds --
    min_amp = max(6.0 * sigma, 1.5,
                  float(prominence) if prominence is not None else 0.0,
                  float(min_amplitude) if min_amplitude is not None else 0.0)
    prom = (float(prominence) if prominence is not None
            else max(0.5 * min_amp, 4.0 * sigma, 0.5))
    up_gate = (float(min_upstroke) if min_upstroke is not None
               else max(0.15, 3.0 * sigma_slope))
    rise_max = float(max_rise_ms) if max_rise_ms is not None else 250.0
    rise_min = max(0.05, 2.0 * dt)
    # dV/dt-foot level for the AP threshold: the exact 4.3 formula
    # foot_thr = max(0.5, dvdt_min).  The auto default is the 4.3 constant
    # DVDT_THRESHOLD, raised to 3 sigma_slope on noisy sweeps so the
    # walk-back does not stop on slope noise.
    foot_thr = (max(0.5, float(dvdt_min)) if dvdt_min is not None
                else max(DVDT_THRESHOLD, 3.0 * sigma_slope))

    if debug:
        print(f"  [AP-det] sweep: n={n}, dt={dt:g} ms, sigma={sigma:.3f} mV, "
              f"baseline(p10)={resting_baseline:.1f} mV")
        print(f"  [AP-det] gates: prominence={prom:.2f} mV (ABSOLUTE voltage "
              f"units, not %) -- also the min-amplitude floor; "
              f"min_amp={min_amp:.2f} mV, "
              f"upstroke>={up_gate:.2f} mV/ms (sigma_slope={sigma_slope:.2f}), "
              f"rise=[{rise_min:.2f},{rise_max:.1f}] ms, "
              f"dvdt-foot={foot_thr:.2f} mV/ms (AP-threshold level, 4.3)"
              + (f", min_width={float(min_width_ms):g} ms"
                 if min_width_ms is not None else "")
              + (f", amplitude_consistency={float(min_amplitude_frac):g}x median"
                 if min_amplitude_frac is not None else "")
              + (f", upstroke_consistency={float(min_upstroke_frac):g}x median"
                 if min_upstroke_frac is not None else ""))

    # ------------------------------------------- 3. candidate detection ------
    # Candidates are searched on the SMOOTHED voltage: a single-sample noise
    # excursion that clears the prominence floor on the raw trace is not an
    # event at all (its smoothed prominence collapses well below the floor).
    peaks, _ = find_peaks(v_s, prominence=prom,
                          distance=max(1, int(round(0.05 / dt))))
    if peaks.size == 0:
        _log("no_peaks_found",
             f"prominence={prom:.2f} mV, sweep range={v.max() - v.min():.2f} mV")
        return []

    # merge plateau bumps: peaks separated by a sub-threshold drop are one AP
    cand = [int(peaks[0])]
    for curr in peaks[1:]:
        prev = cand[-1]
        seg_min = float(np.min(v[prev:curr + 1]))
        min_drop = max(3.0 * sigma, 0.05 * (float(v[prev]) - resting_baseline), 0.3)
        if float(v[prev]) - seg_min < min_drop:
            if v[curr] > v[prev]:
                cand[-1] = int(curr)
        else:
            cand.append(int(curr))

    # --------------------------------------------- 4. pass 1: validation -----
    end_guard = max(5, int(round(1.0 / dt)))         # need a few samples after peak
    probe = max(end_guard, int(round(1000.0 / dt)))  # repolarisation probe window
    up_span = max(end_guard, int(round(200.0 / dt)))  # where an upstroke can live

    def _valley(p: int, left: int):
        """Index and robust voltage of the diastolic valley before peak p."""
        if p - left < 1:
            left = max(0, p - 1)
        vl = left + int(np.argmin(v[left:p]))
        w = max(1, int(round(2.0 / dt)))             # +/- 2 ms around the valley
        a, b = max(0, vl - w), min(n, vl + w + 1)
        if b <= a:
            a, b = max(0, vl - 1), min(n, vl + 1)
        return vl, float(np.median(v[a:b])), a, b

    accepted: List[int] = []
    ups: List[float] = []        # peak upstroke slope of each accepted peak
    amps_gate: List[float] = []  # amplitude vs local valley of each accepted
    for i, p in enumerate(cand):
        pt = t[p] * out_scale                        # native units for reports
        if p > n - end_guard:
            _log("too_close_to_end", f"peak @ {pt:.1f}", peak_time=pt)
            continue
        left = 0 if i == 0 else cand[i - 1] + 1
        u_lo = max(left, p - up_span)
        if u_lo >= p:
            _log("slow_upstroke", f"peak @ {pt:.1f}", peak_time=pt)
            continue
        _, bl_gate, _, _ = _valley(p, left)
        amp_gate = float(v[p]) - bl_gate

        # --- gate 1: PEAK upstroke slope (classic, 4.3 semantics) --------
        u_val = float(np.max(dvdt_s[u_lo:p]))
        if u_val < up_gate:
            _log("slow_upstroke",
                 f"peak @ {pt:.1f}: max dV/dt {u_val:.3g} mV/ms < "
                 f"{up_gate:.3g} mV/ms", peak_time=pt)
            continue

        # --- gate 2 (NEW in 5.4): SUSTAINED upstroke slope ----------------
        # The max of dV/dt over a window of N samples is noise-biased by
        # ~sigma_slope * sqrt(2 ln N): on a noisy trace a slow ramp shows a
        # large instantaneous slope *somewhere* and beats any fixed max-
        # slope gate.  The MEAN slope over the measured rise cannot be faked
        # that way: both endpoints are read from the smoothed voltage, so
        # noise only moves them by sigma-level amounts.  A real AP in any
        # preparation rises its whole amplitude inside its rise time; a
        # ramp spreads a similar excursion over 10-100x longer.  The auto
        # gate is 2 standard errors of the mean slope (scaled by the sweep
        # noise, so it is tight on clean traces and strict on noisy ones);
        # an explicit min_upstroke raises it to 0.25x the given value (a
        # real AP's mean slope is 10-75% of its peak, 0.25 keeps every
        # genuine shape while still rejecting ramps by a wide margin).
        # NEW in 5.6 -- window-consistent numerator: v_s[p] - v_s[q] is the
        # rise ACTUALLY accumulated inside the measured window [q, p].
        # The old 0.9 * amp_gate credited the candidate with its full
        # excursion above the local diastolic valley even when that valley
        # lay far BEHIND the 200 ms upstroke window, so a slow ramp-end
        # showed 0.9 x 24 mV / 200 ms = 0.11 mV/ms and beat the 0.05 floor
        # on a clean sweep (only the pass-2 rise bound caught it, which a
        # larger max_rise_ms disables).  For a real AP the two numerators
        # coincide (v_s[q] sits at the 10% level by construction); for a
        # ramp-end the honest window rise is near zero.
        if amp_gate > 0.0:
            target_q = bl_gate + 0.10 * amp_gate
            seg = v_s[u_lo:p]
            below = np.where(seg <= target_q)[0]
            q = u_lo + int(below[-1]) if below.size else u_lo
            rise_g = max(float(t[p] - t[q]), 2.0 * dt)
            mean_up = float(v_s[p] - v_s[q]) / rise_g
            n_eff = max(1.0, (p - q) / sg_eff)
            mean_gate = max(0.05, 2.0 * sigma_slope / np.sqrt(n_eff),
                            0.25 * (float(min_upstroke)
                                    if min_upstroke is not None else 0.0))
            if mean_up < mean_gate:
                _log("slow_upstroke",
                     f"peak @ {pt:.1f}: sustained dV/dt {mean_up:.3g} < "
                     f"{mean_gate:.3g} mV/ms (max {u_val:.3g} is noise-biased)",
                     peak_time=pt)
                continue

        if amp_gate < min_amp:
            _log("small_amplitude",
                 f"peak @ {pt:.1f}: {amp_gate:.2f} mV < {min_amp:.2f} mV",
                 peak_time=pt)
            continue
        r_probe = min(n, p + probe)
        drop = float(v[p]) - float(np.min(v[p:r_probe]))
        if drop < max(0.25 * amp_gate, 3.0 * sigma):
            reason = "truncated_at_end" if r_probe >= n - 1 else "no_repolarization"
            _log(reason, f"peak @ {pt:.1f}: dropped {drop:.1f} of "
                         f"{amp_gate:.1f} mV", peak_time=pt)
            continue
        if min_downstroke is not None and \
                float(np.min(dvdt_s[p:r_probe])) > float(min_downstroke):
            _log("slow_repolarization", f"peak @ {pt:.1f}", peak_time=pt)
            continue
        accepted.append(p)
        ups.append(u_val)
        amps_gate.append(amp_gate)

    # --- amplitude consistency gate (NEW in 5.3) --------------------------
    # Amplitude twin of the upstroke gate below: rejects *minority outliers*
    # in event size.  A 10-25 mV subthreshold bump or EAD shoulder clears
    # every ABSOLUTE gate on a clean trace (prominence and min_upstroke are
    # just floors); what separates it from the real APs is that it is 3-6x
    # smaller than the sweep's own AP population.  The reference is the
    # median of the validated candidates, so an all-small sweep (smooth
    # muscle) keeps every event.  Applied before the upstroke gate; needs
    # >= 2 validated candidates.  If small events outnumber the big ones
    # the median itself is small and nothing is rejected -- by design.
    if min_amplitude_frac is not None and len(accepted) >= 2:
        amp_frac = float(min_amplitude_frac)
        med_amp_g = float(np.median(amps_gate))
        keep_a: List[int] = []
        keep_u: List[float] = []
        keep_g: List[float] = []          # keep amps_gate aligned with accepted
        for p, a_g, u_v in zip(accepted, amps_gate, ups):
            if a_g >= amp_frac * med_amp_g:
                keep_a.append(p)
                keep_u.append(u_v)
                keep_g.append(a_g)
            else:
                pt = t[p] * out_scale
                _log("inconsistent_amplitude",
                     f"peak @ {pt:.1f}: amplitude {a_g:.3g} mV < "
                     f"{amp_frac:g} x median {med_amp_g:.3g} mV",
                     peak_time=pt)
        accepted, ups, amps_gate = keep_a, keep_u, keep_g

    # --- upstroke consistency gate (NEW in 5.2, preparation-independent) --
    # Rejects *minority outliers* in upstroke dynamics: an ADP / EAD-like
    # hump riding on a train of real APs is 10-100x slower than the sweep's
    # own AP population, whatever the preparation.  The reference is the
    # median of the validated candidates, so an all-slow sweep (smooth
    # muscle, iPSC-CM) keeps every event: the gate adapts, it is not an
    # absolute constant.  Needs >= 2 validated candidates.  If slow events
    # outnumber the fast ones the median itself is slow and nothing is
    # rejected -- by design, they are then not outliers.
    if min_upstroke_frac is not None and len(accepted) >= 2:
        up_frac = float(min_upstroke_frac)
        med_up = float(np.median(ups))
        keep = []
        keep_g = []                     # keep amps_gate aligned with accepted
        for p, u, a_g in zip(accepted, ups, amps_gate):
            if u >= up_frac * med_up:
                keep.append(p)
                keep_g.append(a_g)
            else:
                pt = t[p] * out_scale
                _log("inconsistent_upstroke",
                     f"peak @ {pt:.1f}: upstroke {u:.3g} mV/ms < "
                     f"{up_frac:g} x median {med_up:.3g} mV/ms",
                     peak_time=pt)
        accepted, amps_gate = keep, keep_g

    # --- low-floor diagnostic (NEW in 5.5, debug only) --------------------
    # The classic confusion: prominence / min_amplitude are ABSOLUTE floors,
    # so a 10 mV floor happily keeps 10-40 mV bumps next to 100 mV APs.  When
    # the accepted population itself splits that way, say so and name the
    # knobs -- instead of letting it read as 'prominence was ignored'.
    if debug and len(accepted) >= 2:
        a_med = float(np.median(amps_gate))
        a_min = float(np.min(amps_gate))
        if a_min < 0.5 * a_med and min_amp < 0.33 * a_med:
            print(f"  [AP-det] NOTE: accepted amplitudes span "
                  f"{a_min:.1f}-{np.max(amps_gate):.1f} mV "
                  f"(median {a_med:.1f}); the floor min_amp={min_amp:.1f} mV "
                  f"is only {100.0 * min_amp / a_med:.0f}% of the median, so "
                  f"low-amplitude bumps pass. prominence/min_amplitude are "
                  f"ABSOLUTE mV, not %. Fix: min_amplitude_frac=0.4 "
                  f"(relative) or min_amplitude/prominence ~ "
                  f"{0.3 * a_med:.0f} mV (absolute).")

    if not accepted:
        _log("no_valid_aps", f"{len(cand)} candidate(s), all rejected")
        return []

    # --------------------------------------------- 5. pass 2: measurement ----
    results: List[Dict[str, Any]] = []

    def _local_bl_43(v_loc: np.ndarray, thr_idx: int):
        """4.3 _local_baseline: median of the 12...2 ms window before the
        threshold (the pre-AP takeoff level); single sample 5 ms before it
        when that window is empty.  Returns (value, a, b) with LOCAL indices.
        """
        a = min(max(0, thr_idx - int(round(12.0 / dt))), len(v_loc) - 1)
        b = min(max(0, thr_idx - int(round(2.0 / dt))), len(v_loc))
        if b > a:
            return float(np.median(v_loc[a:b])), a, b
        kk = max(0, min(thr_idx - int(round(5.0 / dt)), len(v_loc) - 1))
        return float(v_loc[kk]), kk, kk + 1

    for k, p in enumerate(accepted):
        # 4.3-style local window: midpoints between ACCEPTED peaks (4.3 used
        # its raw candidates; accepted peaks keep the v5.x property that a
        # rejected bump does not truncate its neighbour's measurement).
        lo = 0 if k == 0 else (accepted[k - 1] + p) // 2
        r = accepted[k + 1] if k + 1 < len(accepted) else n
        hi = (p + r) // 2 if k + 1 < len(accepted) else n
        hi = min(n, max(hi, p + 5))
        t_loc, v_loc = t[lo:hi], v[lo:hi]
        lpk = p - lo

        peak_time = float(t[p])
        peak_v = float(v[p])
        amp = peak_v - resting_baseline          # 4.3 'amplitude' definition

        # --- threshold: the 4.3 dV/dt-foot walk-back -----------------------
        # Gradient of the LOCAL window, ~2 ms boxcar smoothing, max-slope
        # sample within the last max_rise_ms before the peak, walk back
        # sample-by-sample until the smoothed dV/dt drops below
        # foot_thr = max(0.5, dvdt_min); threshold = the sample AFTER that
        # crossing (stuck at the max-slope sample, 4.3, when it never drops).
        # The walk is bounded by the 4.3 local-window margin (midpoints
        # between peaks), so it can never run back into the previous AP --
        # v5.0-v5.6 additionally had the 10%-amplitude level as the PRIMARY
        # threshold, and 5.7 kept two escape hatches that are NOT in 4.3:
        # a fallback window clamped at the local VALLEY and a 'threshold =
        # valley' last resort, which put threshold_time at the inter-AP
        # minimum (EARLY IN TIME) on ramp / DC-step / AHP data.  Removed;
        # the max-slope sample is taken on the SMOOTHED slope (on a real
        # AP it sits within a sample of the raw-gradient argmax, but on a
        # noise-only slope the raw argmax is a random noise position), and
        # the walk-back is only trusted when the smoothed upstroke clears
        # the foot level by 3 sigma of the slope noise -- otherwise the
        # 'foot' is noise and the 10% fallback below measures the event
        # honestly so the rise bound can reject it.
        method, thr, m_idx = "dvdt_foot", p, lpk
        foot_snap_applied = False      # NEW 5.9: set True below when snap fires
        dv_loc = dv_s_loc = None
        search_start = 0
        foot_found = False
        if lpk >= 1 and hi - lo >= 5:
            dv_loc = np.gradient(v_loc, t_loc)
            win = max(3, int(round(2.0 / dt)))      # ~2 ms smoothing, as 4.3
            dv_s_loc = np.convolve(dv_loc, np.ones(win) / win, mode="same")
            search_start = max(0, lpk - int(round(rise_max / dt)))
            seg = dv_s_loc[search_start:lpk]        # smoothed, robust argmax
            if seg.size:
                m_idx = search_start + int(np.argmax(seg))
                sigma_box = sigma * np.sqrt(2.0) / (dt * np.sqrt(win))
                if float(np.max(seg)) >= foot_thr + 3.0 * sigma_box:
                    foot_found = True
                    thr_loc = m_idx
                    for i in range(m_idx - 1, search_start - 1, -1):
                        if dv_s_loc[i] < foot_thr:
                            thr_loc = i + 1
                            break
                    thr = lo + int(np.clip(thr_loc, 0, lpk))

                    # NEW in 5.9 (opt-in via foot_snap=True; default OFF -- every
                    # other call is bit-identical to 5.8).  Biphasic EXTRACELLULAR
                    # shape = fast initial NEGATIVE deflection before the rising
                    # phase.  There the smoothed dV/dt is already below foot_thr
                    # while the voltage still falls, so walk-back stops inside the
                    # deflection (mid-dip) instead of at its sign-change point.
                    # Fix: within a window of foot_snap_span_ms right before the
                    # steepest-slope sample (m_idx), locate the deflection minimum
                    # dm; when it is a REAL below-baseline dip, move the threshold
                    # to dm+1 -- the sample after the sign change of dV/dt = the
                    # negative peak / start of the rising phase.
                    if foot_snap:
                        _hi_w = min(m_idx - 1, lpk - 1)   # deflection is pre-rise
                        _lo_w = max(0, _hi_w - int(round(float(foot_snap_span_ms) / dt)))
                        if _lo_w < _hi_w:
                            _dm = _lo_w + int(np.argmin(v_loc[_lo_w:_hi_w + 1]))
                            _depth = resting_baseline - float(v_loc[_dm])
                            if _depth > max(2.5 * sigma, 0.10 * amp):  # real dip?
                                thr = lo + int(np.clip(_dm + 1, 0, lpk - 1))
                                foot_snap_applied = True
                                if debug:
                                    print(f"    [AP-det] foot_snap @ {pt:.1f}: threshold moved "
                                          f"to dip sign-change t={float(t[lo + _dm + 1]):.4g} "
                                          f"(dip depth {_depth:.2f} mV, window "
                                          f"{_hi_w - _lo_w + 1} samples)")
        rise = peak_time - float(t[thr])

        # --- 4.3 fallback: voltage threshold at 10% of amplitude ----------
        # Fires when the foot is not real (trust gate above) or the measured
        # rise is implausibly short (4.3 guards against a too-short rise time).
        # Walks back from the max-slope sample to the 10% level of the
        # amplitude above resting_baseline (4.3's level), reaching at most
        # 2x max_rise_ms back but never before the LOCAL WINDOW start, so a
        # slow event's 10% level can be measured honestly and judged by the
        # rise bound -- while a real AP's 10% level (well inside max_rise_ms)
        # lands exactly where 4.3's own fallback would put it.  When the
        # level is not found there the threshold stays put and the rise
        # gates below reject the event (4.3 behaviour).
        if dv_loc is not None and (not foot_found or rise < rise_min):
            method = "amp10"
            target = resting_baseline + 0.10 * amp   # 4.3's level
            f_lo = max(lo, p - int(round(2.0 * rise_max / dt)))
            thr_loc = int(thr - lo)
            for i in range(m_idx - 1, f_lo - lo - 1, -1):
                if v_loc[i] <= target:
                    thr_loc = i + 1
                    break
            thr = lo + int(np.clip(thr_loc, 0, lpk))
            rise = peak_time - float(t[thr])

        # --- final sanity gates -------------------------------------------
        if amp < min_amp:
            _log("small_amplitude", f"peak @ {peak_time * out_scale:.1f}: "
                 f"{amp:.2f} mV < {min_amp:.2f} mV", peak_time=peak_time * out_scale)
            continue
        if rise > rise_max:
            _log("rise_too_long", f"peak @ {peak_time * out_scale:.1f}: "
                 f"rise={rise:.2f} ms", peak_time=peak_time * out_scale)
            continue
        if rise < rise_min:
            _log("rise_too_short", f"peak @ {peak_time * out_scale:.1f}: "
                 f"rise={rise:.3f} ms", peak_time=peak_time * out_scale)
            continue

        # --- 4.3 local baseline: median of the 12...2 ms window BEFORE the
        # (final) threshold = the pre-AP takeoff level.  v5.0-v5.7 reported
        # the inter-AP VALLEY here, which on AHP sweeps is the PREVIOUS
        # AP's AHP trough: downstream AHP code then measures
        # ahp_amplitude = local_baseline - ahp_min_voltage ~ 0 mV and
        # reports ahp_found=False.  4.3 semantics restored in 5.8.
        local_bl, bl_a, bl_b = _local_bl_43(v_loc, int(thr - lo))

        flags: List[str] = []
        if foot_snap_applied:
            flags.append("foot_snap")
        if local_bl - resting_baseline > max(0.25 * amp, 3.0 * sigma):
            flags.append("elevated_baseline")

        thr_v = float(v[thr])

        def _up(level: float) -> int:                 # upstroke crossing
            seg = v[thr:p]
            if seg.size == 0:
                return max(0, p - 1)
            hit = np.where(seg >= level)[0]
            return thr + int(hit[0]) if hit.size else max(0, p - 1)

        def _down(level: float) -> Optional[int]:      # repolarisation crossing
            seg = v[p:r]
            if seg.size == 0:
                return None
            hit = np.where(seg <= level)[0]
            return p + int(hit[0]) if hit.size else None

        # --- widths (threshold-relative, as in 4.3) ------------------------
        half_v = thr_v + 0.5 * (peak_v - thr_v)
        up_h, dn_h = _up(half_v), _down(half_v)
        if dn_h is None:
            half_width, fall_time = np.nan, np.nan
            flags.append("no_half_crossing")
        else:
            half_width = float(t[dn_h] - t[up_h])
            fall_time = float(t[dn_h] - peak_time)

        v20 = thr_v + 0.20 * (peak_v - thr_v)
        up_20, dn_20 = _up(v20), _down(v20)
        width_20 = float(t[dn_20] - t[up_20]) if dn_20 is not None else np.nan

        # --- width gate (NEW in 5.1): kills spike-like artifacts -------------
        # opt-in via min_width_ms; cardiac APD50 is orders of magnitude above
        # any artifact half-width, neuronal APs are NOT -- hence the default.
        if min_width_ms is not None and (
                not np.isfinite(half_width) or half_width < float(min_width_ms)):
            hw_txt = (f"{half_width:.2f} ms" if np.isfinite(half_width)
                      else "nan (no half crossing)")
            _log("too_narrow", f"peak @ {peak_time * out_scale:.1f}: "
                 f"half_width={hw_txt} < {float(min_width_ms):g} ms",
                 peak_time=peak_time * out_scale)
            continue

        # --- APD50 / APD90 (diastolic-valley-relative, v5.x definition) ----
        # v5.x extra keys: conventional APD from the local diastolic valley
        # (the 4.3 keys amplitude / local_baseline / area are NOT involved).
        _, bl_valley, _, _ = _valley(p, lo)
        apd = {}
        for name, frac in (("apd50", 0.5), ("apd90", 0.9)):
            lvl = bl_valley + (1.0 - frac) * (peak_v - bl_valley)
            dnx = _down(lvl)
            if dnx is None:
                apd[name] = np.nan
                flags.append(f"no_{name}")
            else:
                apd[name] = float(t[dnx] - t[_up(lvl)])

        # --- slopes ---------------------------------------------------------
        if p > thr:
            seg = dvdt_s[thr:p]
            max_dvdt = float(np.max(seg))
            k_m = thr + int(np.argmax(seg))
            time_to_max_rise = float(t[k_m] - t[thr])
        else:
            max_dvdt, time_to_max_rise = np.nan, np.nan
        mid = (p + r) // 2 if r < n else n
        if mid > p:
            seg = dvdt_s[p:mid]
            min_dvdt = float(np.min(seg))
            k_d = p + int(np.argmin(seg))
            time_to_max_decay = float(t[k_d] - peak_time)
        else:
            min_dvdt, time_to_max_decay = np.nan, np.nan

        # --- alternative threshold: first dV/dt >= 20 mV/ms (4.3) ----------
        # the 4.3 'threshold20' definition: the first sample on the rise
        # whose dV/dt reaches 20 mV/ms, NaN when the upstroke never does
        # (v5.x wrongly used min(20, 10% of max_dvdt), which reports a
        # crossing even for slow APs that never reach 20 mV/ms).
        t20_t, t20_v = np.nan, np.nan
        if dv_s_loc is not None and p > thr >= lo:
            seg = dv_s_loc[thr - lo:lpk]     # 4.3: first dV/dt >= 20 mV/ms
            hit = np.where(seg >= 20.0)[0]
            if hit.size:
                j20 = thr + int(hit[0])
                t20_t, t20_v = float(t[j20]), float(v[j20])

        # --- area above the resting baseline, threshold -> return (4.3) ----
        ret = _down(thr_v)                             # return to threshold
        if ret is None:                                 # never re-crossed
            flags.append("area_truncated")
            ret = p + int(np.argmin(v[p:r])) if r > p + 1 else p
        if ret > thr + 1:
            area = float(_trapezoid(v[thr:ret + 1] - resting_baseline,
                                    t[thr:ret + 1]))
        else:
            area = np.nan

        cyc = float(peak_time - t[accepted[k - 1]]) if k > 0 else np.nan
        bl_c = int(np.clip(lo + (bl_a + bl_b) // 2, 0, n - 1))
        if np.isfinite(half_width) and half_width < 0.5:
            flags.append("narrow")

        # ---- result dict: EXACTLY the 23-key 4.3 format by default --------
        # (original order, plain Python scalars: bool / int / float, NaN for
        # unmeasurable metrics) so 4.3-style accumulation / serialisation
        # code keeps working; the six v5.x extra keys are opt-in
        # (extended=True).
        rec = {
            "found": True,
            "ap_number": len(results) + 1,      # sequential over RETURNED APs
            "peak_time": peak_time,
            "peak_voltage": peak_v,
            "threshold_time": float(t[thr]),
            "threshold_voltage": thr_v,
            "amplitude": float(amp),
            "half_width": half_width,
            "width_20": width_20,
            "rise_time": float(rise),
            "fall_time": fall_time,
            "max_dvdt": max_dvdt,
            "min_dvdt": min_dvdt,
            "resting_baseline": resting_baseline,
            "local_baseline": float(local_bl),
            "half_amplitude_voltage": float(half_v),
            "time_to_half_rise": float(t[up_h] - t[thr]),
            "time_to_max_rise_slope": time_to_max_rise,
            "time_to_max_decay_slope": time_to_max_decay,
            "local_bl_center_time": float(t[bl_c]),
            "area_under_ap": area,
            "threshold20_time": float(t20_t),
            "threshold20_voltage": float(t20_v),
        }
        # internal ms -> native units of the input time array
        for key in ("peak_time", "threshold_time", "rise_time", "fall_time",
                    "half_width", "width_20", "time_to_half_rise",
                    "time_to_max_rise_slope", "time_to_max_decay_slope",
                    "local_bl_center_time", "area_under_ap",
                    "threshold20_time"):
            rec[key] = float(rec[key]) * out_scale
        if np.isfinite(rec["max_dvdt"]):
            rec["max_dvdt"] = float(rec["max_dvdt"]) * dvdt_scale
        if np.isfinite(rec["min_dvdt"]):
            rec["min_dvdt"] = float(rec["min_dvdt"]) * dvdt_scale
        if extended:               # the six v5.x keys, appended after the 23
            rec["flags"] = list(flags)
            rec["apd50"] = float(apd["apd50"]) * out_scale
            rec["apd90"] = float(apd["apd90"]) * out_scale
            rec["cycle_length"] = float(cyc) * out_scale
            rec["snr"] = float(amp / sigma)
            rec["threshold_method"] = method
        results.append(rec)

        if debug:
            # one feature line per returned AP, in the units of the returned
            # dict -- exactly what you would write a filter on
            print(f"  [AP-det] AP#{rec['ap_number']} @ {rec['peak_time']:.4g}: "
                  f"amp={rec['amplitude']:.2f}, rise={rec['rise_time']:.4g}, "
                  f"max_dvdt={rec['max_dvdt']:.4g}, "
                  f"half_width={rec['half_width']:.4g}, "
                  f"apd50={float(apd['apd50']) * out_scale:.4g}, "
                  f"snr={float(amp / sigma):.1f}"
                  + (f", flags={flags}" if flags else ""))

    if debug:
        print(f"  [AP-det] {len(results)} AP(s) accepted, "
              f"{len(cand) - len(results)} candidate(s) rejected")
    return results

# ============================================================
# SECTION 2: AP KINETICS & AHP
# ============================================================

# ------------------------------------------------------------------
# calculate_ap_tau
# Goal:   fractional-level rise/decay time constants (tau = (t2-t1)/ln(f2/f1))
# Inputs: time, voltage, ap_result, next_peak_time=None
# Output: dict of 5 tau estimates (NaN where not measurable)
# ------------------------------------------------------------------

def calculate_ap_tau(time: np.ndarray, voltage: np.ndarray,
                     ap_result: Dict[str, Any],
                     next_peak_time: Optional[float] = None) -> Dict[str, float]:
    """Fractional-level rise/decay time estimates: tau = (t2-t1)/ln(f2/f1),
    threshold = 0%, peak = 100%; crossings linearly interpolated.
    Decay search capped at 500 ms and at the next peak. NOT exponential fits."""
    result = {k: np.nan for k in
              ("rise_tau_10_90", "rise_tau_20_80", "rise_tau_50_90",
               "decay_tau_90_50", "decay_tau_90_10")}
    if not ap_result.get("found", False):
        return result

    time = np.asarray(time, dtype=float)
    voltage = np.asarray(voltage, dtype=float)
    peak_idx = int(np.argmin(np.abs(time - ap_result["peak_time"])))
    thr_idx = int(np.argmin(np.abs(time - ap_result["threshold_time"])))
    v0 = ap_result["threshold_voltage"]          # 0% reference = threshold
    amp = ap_result["peak_voltage"] - v0
    if amp <= 0 or thr_idx >= peak_idx:
        return result

    dt = float(np.median(np.diff(time)))
    decay_end = min(len(time) - 1, peak_idx + int(round(500.0 / dt)))
    if next_peak_time is not None:               # don't run into the next AP
        decay_end = min(decay_end, int(np.argmin(np.abs(time - next_peak_time))))

    def crossing(start, end, level, direction):
        """Interpolated crossing time of a voltage level; flat segments skipped."""
        for i in range(start, end):
            va, vb = voltage[i], voltage[i + 1]
            if va == vb:
                continue
            if (direction == "rising" and va <= level <= vb) or \
               (direction == "falling" and va >= level >= vb):
                frac = (level - va) / (vb - va)
                return time[i] + frac * (time[i + 1] - time[i])
        return np.nan

    t10r = crossing(thr_idx, peak_idx, v0 + 0.10 * amp, "rising")
    t20r = crossing(thr_idx, peak_idx, v0 + 0.20 * amp, "rising")
    t50r = crossing(thr_idx, peak_idx, v0 + 0.50 * amp, "rising")
    t80r = crossing(thr_idx, peak_idx, v0 + 0.80 * amp, "rising")
    t90r = crossing(thr_idx, peak_idx, v0 + 0.90 * amp, "rising")
    if np.isfinite(t10r) and np.isfinite(t90r):
        result["rise_tau_10_90"] = (t90r - t10r) / np.log(0.90 / 0.10)
    if np.isfinite(t20r) and np.isfinite(t80r):
        result["rise_tau_20_80"] = (t80r - t20r) / np.log(0.80 / 0.20)
    if np.isfinite(t50r) and np.isfinite(t90r):
        result["rise_tau_50_90"] = (t90r - t50r) / np.log(0.90 / 0.50)

    t90d = crossing(peak_idx, decay_end, v0 + 0.90 * amp, "falling")
    t50d = crossing(peak_idx, decay_end, v0 + 0.50 * amp, "falling")
    t10d = crossing(peak_idx, decay_end, v0 + 0.10 * amp, "falling")
    if np.isfinite(t90d) and np.isfinite(t50d):
        result["decay_tau_90_50"] = (t50d - t90d) / np.log(0.90 / 0.50)
    if np.isfinite(t90d) and np.isfinite(t10d):
        result["decay_tau_90_10"] = (t10d - t90d) / np.log(0.90 / 0.10)
    return result


# ---- AHP trough-detection tuning (effective values; duplicate blocks merged)
AHP_MAX_SEARCH_MS = 500.0     # AHP search window after the peak
AHP_MIN_AMPLITUDE = 1.0       # mV below the reference for ahp_found=True
AHP_READMIT_MV = 0.3          # re-dip depth that re-opens the AHP epoch (ADP)
AHP_BL_HOLD_MS = 2.0          # ms a return to baseline must hold
AHP_MIN_PROM_MV = 0.2         # min trough prominence (noise floor)
AHP_SUSTAIN_MS = 2.0          # ms of sustained rise required after a trough
AHP_RISE_MIN_MV = 0.3         # min absolute rise after a trough
AHP_STRONG_MIN_MV = 1.0       # 'late' trough: min rise
AHP_STRONG_FRAC = 0.25        # 'late' trough: rise as fraction of depth
AHP_SMOOTH_MS = 2.0           # detection smoothing window
AHP_SLOW_SLOPE = 0.05         # mV/ms considered 'slow' (repolarisation end)
AHP_REPOL_FRAC = 0.15         # fraction of downstroke speed for rep_end
AHP_HOLD_MS = 1.0             # ms the slow-slope condition must hold
AHP_HW_FACTOR = 4.0           # fallback window = factor * half_width
AHP_MIN_WIN_MS = 20.0         # fallback window lower bound
AHP_MAX_WIN_MS = 200.0        # fallback window upper bound
AHP_MAX_LATENCY_MS = 500.0    # cap on the trough latency
AHP_KNEE_FRAC = 0.05          # knee: fraction of downstroke speed
AHP_KNEE_ABS = 0.5            # knee: absolute slope cap (mV/ms)
# --- new constants (no counterpart in your code) ---
AHP_TAKEOFF_SLOPE = 2.0       # mV/ms: sustained fast rise = next upstroke
                              # (well above any recovery ramp, far below a
                              #  real upstroke foot)
AHP_PRE_REST_MS = 100.0       # sweep-start rest estimate window



# ------------------------------------------------------------------
# exponential_decay
# Goal:   single-exponential decay + offset model (AHP / passive fits)
# Inputs: t, a, tau, c
# Output: a*exp(-t/tau)+c ndarray
# ------------------------------------------------------------------

def exponential_decay(t, a, tau, c):
    """a * exp(-t / tau) + c  (recovery fit target)."""
    return a * np.exp(-t / tau) + c


# ---------- internal AHP helpers (copied VERBATIM from code_resolving5.py) --
# Trough-detection strategy (first successful test wins):
#   anchor - end of the fast AP downstroke; never search before it;
#   normal - V returns to baseline: deepest point of the below-baseline epoch;
#   dip    - no return: deepest validated local minimum in a short window;
#   late   - deeper minimum later, accepted only with a strong recovery;
#   knee   - V never turns up (last spike of a ramp/step): repolarisation corner.
# Detection runs on a smoothed copy; REPORTED voltages come from the raw trace.


# ------------------------------------------------------------------
# _smooth
# Goal:   centred moving average with edge padding (detection only)
# Inputs: x, k
# Output: float ndarray
# ------------------------------------------------------------------

def _smooth(x, k):
    """Centred moving average with edge padding (detection only); k forced odd."""
    x = np.asarray(x, dtype=float)
    k = int(k) | 1
    if k < 3 or x.size < k:
        return x.copy()
    p = k // 2
    return np.convolve(np.pad(x, (p, p), mode='edge'), np.ones(k) / k, mode='valid')



# ------------------------------------------------------------------
# _runs
# Goal:   continuous True stretches in a boolean mask
# Inputs: mask, min_len
# Output: list of (start, end-exclusive) tuples
# ------------------------------------------------------------------

def _runs(mask, min_len):
    """Continuous True stretches in a boolean mask -> list of (start, end-exclusive)."""
    m = np.asarray(mask, dtype=np.int8)
    d = np.diff(np.concatenate(([0], m, [0])))
    s, e = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    ok = (e - s) >= min_len
    return list(zip(s[ok].tolist(), e[ok].tolist()))



# ------------------------------------------------------------------
# _ahp_epoch_end
# Goal:   end of AHP epoch = first LASTING return to local baseline
# Inputs: v_s, rep_end, baseline, dt
# Output: index or None
# ------------------------------------------------------------------

def _ahp_epoch_end(v_s, rep_end, baseline, dt):
    """End of the AHP epoch = first LASTING return to the local baseline.
    A short excursion above baseline (ADP) is skipped when V afterwards dives
    below baseline - AHP_READMIT_MV again: the real AHP comes later."""
    below = np.flatnonzero(v_s[rep_end:] < baseline)
    if not below.size:
        return None                                  # no AHP below baseline
    b = rep_end + int(below[0])
    hold = max(1, int(round(AHP_BL_HOLD_MS / dt)))
    suffix_min = np.minimum.accumulate(v_s[::-1])[::-1]   # suffix_min[j] = min(v_s[j:])
    for s, _e in _runs(v_s[b:] >= baseline, hold):
        j = b + s
        if suffix_min[j] < baseline - AHP_READMIT_MV:
            continue                                 # ADP: real AHP is later
        return j + 1
    return None



# ------------------------------------------------------------------
# _validated_troughs
# Goal:   local minima followed by a REAL sustained rise
# Inputs: v_s, dv, start, stop, sigma, dt, baseline, strong=False
# Output: list of candidate trough indices (empty if none pass the gates)
# ------------------------------------------------------------------

def _validated_troughs(v_s, dv, start, stop, sigma, dt, baseline, strong=False):
    """Local minima of the smoothed trace followed by a REAL, sustained rise.

    Three filters: prominence (noise), absolute rise, and sustained recovery.
    The recovery test is smoothing-lag tolerant: AHP_SMOOTH_MS keeps dv
    negative for ~1 kernel half-width after the true trough, so a candidate
    is accepted when V either rises on average over the sustain window OR
    ends that window above the trough.  Minima followed by a NET fall are
    still rejected."""
    seg = v_s[start:stop]
    if seg.size < 5:
        return []
    pk, _ = find_peaks(-seg,
                       prominence=max(AHP_MIN_PROM_MV, 4.0 * sigma),
                       distance=max(1, int(round(1.0 / dt))))
    need = max(2, int(round(AHP_SUSTAIN_MS / dt)))
    rise_min = max(AHP_RISE_MIN_MV, 3.0 * sigma)
    out = []
    for p in pk:
        j = start + int(p)                 # candidate trough (smoothed index)
        m = min(j + need, stop - 1)       # end of the sustain window
        if m <= j:
            continue
        rise = float(np.max(v_s[j:m + 1]) - v_s[j])
        # Slope guard, tolerant of smoothing lag: AHP_SMOOTH_MS keeps dv
        # negative for ~1 kernel half-width after the true trough (the rising
        # phase is slow, so the smoothed slope sign flips late).  On mean AP
        # 24n07000 the genuine trough (+1.76 ms) had mean(dv)=-0.69 mV/ms over
        # its 2 ms sustain window yet rose +1.3 mV net -- rejected by the old
        # test, letting 'trough_late' pick a far-away drift minimum instead.
        # Accept when V either rises on average OR ends the sustain window above
        # the trough; minima followed by a NET fall are still rejected.
        net_rise = float(v_s[m] - v_s[j])  # end of window vs trough
        rising_ok = (float(np.mean(dv[j:m])) > 0.0) or (net_rise > 0.0)
        if rise < rise_min or not rising_ok:
            continue
        if strong and rise < max(AHP_STRONG_MIN_MV,
                                 AHP_STRONG_FRAC * max(baseline - v_s[j], 0.0)):
            continue
        out.append(j)                      # candidate accepted
    return out
# ------------------------------------------------------------------
# _find_ahp_trough
# Goal:   locate the REAL AHP trough after one AP peak (anchor/normal/dip/late/knee)
# Inputs: t_after, v_after, dt, half_width, local_baseline
# Output: (index relative to peak, method label)
# ------------------------------------------------------------------

def _find_ahp_trough(t_after, v_after, dt, half_width, local_baseline):
    """Locate the REAL AHP trough after one AP peak.
    Returns (idx relative to peak, method label)."""
    n = int(v_after.size)
    if n < 5:
        return int(np.argmin(v_after)), 'short'

    k = max(3, int(round(AHP_SMOOTH_MS / dt))) | 1
    v_s = _smooth(v_after, k)                        # smoothed voltage
    dv = _smooth(np.gradient(v_s, t_after), k)       # smoothed dV/dt

    # robust noise estimate: MAD of the residual -> SD, /sqrt(k) for smoothing
    resid = v_after - v_s
    sigma = max(1.4826 * float(np.median(np.abs(resid - np.median(resid)))) / np.sqrt(k),
                1e-6)

    # --- 1. anchor: end of the fast AP downstroke -----------------------
    look = min(n, max(5, int(round(max(3.0 * half_width, 10.0) / dt))))
    rep = int(np.argmin(dv[:look]))                  # steepest repolarisation
    down = -float(dv[rep])
    if down <= 0.0:
        return int(np.argmin(v_s)), 'no_downstroke'
    fast_thr = max(AHP_SLOW_SLOPE, AHP_REPOL_FRAC * down)
    hold = max(1, int(round(AHP_HOLD_MS / dt)))
    r = _runs(dv[rep:] > -fast_thr, hold)
    rep_end = int(min((rep + r[0][0]) if r else (n - 1), n - 4))
    rep_end = max(rep_end, 1)

    # --- 2. normal AP: deepest point of the whole below-baseline epoch --
    if np.isfinite(local_baseline):
        bl_stop = _ahp_epoch_end(v_s, rep_end, local_baseline, dt)
        if bl_stop is not None and bl_stop - rep_end >= 3:
            return rep_end + int(np.argmin(v_s[rep_end:bl_stop])), 'trough'

    # --- fallback window: only used when V never returns to baseline ----
    win_ms = float(np.clip(AHP_HW_FACTOR * half_width, AHP_MIN_WIN_MS, AHP_MAX_WIN_MS))
    tight = min(rep_end + int(round(win_ms / dt)) + 1,
                int(round(AHP_MAX_LATENCY_MS / dt)) + 1, n)
    tight = min(max(tight, rep_end + 4), n)

    # --- 3. and 4. deepest validated dip: short window first, then late -
    early_start = min(rep, rep_end)
    for stop, strong, label in ((tight, False, 'trough'), (n, True, 'trough_late')):
        c = _validated_troughs(v_s, dv, early_start if not strong else rep_end,
                               stop, sigma, dt, local_baseline, strong)
        if c:
            return int(min(c, key=lambda j: v_s[j])), label

    # --- 5. monotone decay (last spike of a ramp/step) -> knee ----------
    knee_thr = max(AHP_SLOW_SLOPE, min(AHP_KNEE_FRAC * down, AHP_KNEE_ABS))
    hold2 = max(2, int(round(2.0 * AHP_HOLD_MS / dt)))
    r = _runs(dv[rep_end:tight] > -knee_thr, hold2)
    if r:
        return rep_end + r[0][0], 'knee'
    return rep_end + int(np.argmin(v_s[rep_end:tight])), 'window_min'



# ------------------------------------------------------------------
# _next_takeoff_idx
# Goal:   index where the NEXT upstroke takes off after the trough
# Inputs: t_seg, v_seg, dt
# Output: relative index or None
# ------------------------------------------------------------------

def _next_takeoff_idx(t_seg, v_seg, dt):
    """NEW: index (relative to t_seg) where the NEXT upstroke takes off --
    the start of a sustained fast rise after the AHP trough.  Used to cut a
    truncated AHP when only the next PEAK time is known.  None if no fast
    rise is found."""
    n = int(v_seg.size)
    if n < 5:
        return None
    k = max(3, int(round(AHP_SMOOTH_MS / dt))) | 1
    dv = _smooth(np.gradient(v_seg, t_seg), k)
    hold = max(1, int(round(AHP_BL_HOLD_MS / dt)))
    for s, _e in _runs(dv > AHP_TAKEOFF_SLOPE, hold):
        return int(s)
    return None



# ------------------------------------------------------------------
# _sweep_start_level
# Goal:   resting-level estimate = median of sweep start window
# Inputs: time, voltage, dt
# Output: float level (NaN if empty)
# ------------------------------------------------------------------

def _sweep_start_level(time, voltage, dt):
    """NEW: median of the first AHP_PRE_REST_MS of the sweep (the 4.3
    'resting baseline' semantics; valid when the sweep starts at rest)."""
    k = max(10, int(round(AHP_PRE_REST_MS / dt)))
    seg = np.asarray(voltage[:min(k, voltage.size)], dtype=float)
    seg = seg[np.isfinite(seg)]
    if seg.size == 0:
        return np.nan
    return float(np.median(seg))



# ------------------------------------------------------------------
# calculate_ahp_parameters
# Goal:   AHP analysis of ONE AP (detection + amplitude/durations)
# Inputs: time, voltage, ap_result; max_search_ms, min_ahp_amplitude, next_peak_time, next_ap, resting_level, allow_truncated
# Output: dict: original 15 AHP keys + ahp_truncated / ahp_amplitude_reference / ahp_end_time
# ------------------------------------------------------------------

def calculate_ahp_parameters(time, voltage, ap_result,
                             max_search_ms=AHP_MAX_SEARCH_MS,
                             min_ahp_amplitude=AHP_MIN_AMPLITUDE,
                             next_peak_time=None,
                             next_ap=None,
                             resting_level=None,
                             allow_truncated=True):
    """AHP analysis of ONE AP.  Always returns the same 15 keys as the
    original plus three new ones (ahp_truncated, ahp_amplitude_reference,
    ahp_end_time); stages not reached stay NaN.

    next_ap: result dict of the NEXT AP in the sweep (preferred) -- its
    threshold_time is the exact cut for a truncated AHP.  next_peak_time
    alone still works (the takeoff is then estimated from the slope).
    resting_level: explicit rest level for the amplitude fallback chain
    (skip it and the chain uses the sweep-start median, then
    ap_result['resting_baseline']).
    allow_truncated=False restores the original NaN behaviour for AHPs cut
    short by the next spike.

    Also returned: 'apd20' / 'apd50' / 'apd90' -- times from PEAK to the
    20% / 50% / 90% drop of the total peak->antipeak excursion (100% = the AHP
    minimum, i.e. ahp_latency); reported even when ahp_found is False, and
    they replace any detector-level valley-based 'apd50'/'apd90' present via
    extended=True once merged.
    """
    res = {
        'ahp_found': False,
        'ahp_min_voltage': np.nan, 'ahp_min_time': np.nan,
        'ahp_amplitude': np.nan, 'peak_to_ahp_amplitude': np.nan,
        'ahp_latency': np.nan, 'threshold_to_ahp_latency': np.nan,
        'ahp_duration': np.nan, 'ahp_return_time': np.nan,
        'ahp_recovery_speed': np.nan, 'ahp_max_recovery_dvdt': np.nan,
        'ahp_recovery_tau': np.nan, 'total_ap_duration': np.nan,
        'baseline_to_baseline_area': np.nan, 'ahp_area': np.nan,
        # --- APDs from peak to antipeak (see the APD block under STEP 1) --
        'apd20': np.nan, 'apd50': np.nan, 'apd90': np.nan,
        # --- new keys ---------------------------------------------------
        'ahp_truncated': False,
        'ahp_amplitude_reference': 'none',
        'ahp_end_time': np.nan,
    }
    if not ap_result.get('found', False):
        return res

    peak_time = ap_result.get('peak_time')
    threshold_time = ap_result.get('threshold_time')
    if peak_time is None or threshold_time is None:
        # BUG FIX: the original returned only a 2-key dict here.
        print("WARNING: Missing 'peak_time' or 'threshold_time' in ap_result. "
              "AHP parameters not computed.")
        return res

    time = np.asarray(time, dtype=float)
    voltage = np.asarray(voltage, dtype=float)
    if time.size < 3 or voltage.size < 3:
        return res
    dt = float(np.median(np.diff(time)))
    if not np.isfinite(dt) or dt <= 0:
        return res

    peak_voltage = float(ap_result.get('peak_voltage', np.nan))
    local_baseline = float(ap_result.get('local_baseline', np.nan))

    # next AP: full result dict (preferred) or bare peak time
    if next_ap is not None:
        npt = next_ap.get('peak_time')
        if npt is not None:
            next_peak_time = npt
    next_thr_time = (next_ap.get('threshold_time')
                     if isinstance(next_ap, dict) else None)
    has_next = next_peak_time is not None

    # search region: peak -> min(max_search_ms, next AP peak)
    peak_idx = int(np.argmin(np.abs(time - peak_time)))
    search_end = min(len(voltage), peak_idx + int(round(max_search_ms / dt)))
    if next_peak_time is not None:
        nxt = int(np.argmin(np.abs(time - next_peak_time)))
        if nxt > peak_idx:
            search_end = min(search_end, nxt)
    if search_end - peak_idx < max(8, int(round(2.0 / dt))):
        return res

    v_after = voltage[peak_idx:search_end]
    t_after = time[peak_idx:search_end]
    hw = ap_result.get('half_width', 5.0)
    if hw is None or not np.isfinite(hw) or hw <= 0:
        hw = 5.0

    # --- STEP 1: locate the REAL AHP trough -----------------------------
    min_local, method = _find_ahp_trough(t_after, v_after, dt, hw, local_baseline)
    ahp_idx = peak_idx + int(min_local)
    ahp_min_time = float(time[ahp_idx])
    ahp_min_voltage = float(voltage[ahp_idx])        # raw value at that sample
    # the trough and the repolarisation extent are ALWAYS reported now
    res['ahp_min_voltage'] = ahp_min_voltage
    res['ahp_min_time'] = ahp_min_time
    res['ahp_latency'] = float(ahp_min_time - peak_time)
    res['threshold_to_ahp_latency'] = float(ahp_min_time - threshold_time)
    if np.isfinite(peak_voltage):
        res['peak_to_ahp_amplitude'] = float(peak_voltage - ahp_min_voltage)

    # --- APD20 / APD50 / APD90 (user-defined) --------------------------------
    # Time from the PEAK to the moment the voltage has fallen 20% / 50% /
    # 90% of the TOTAL peak->antipeak excursion; 100% is the AHP minimum
    # itself (= ahp_latency). The levels are signed fractions of
    # (antipeak - peak), so events of either polarity work (an inverted AP's
    # 'fall' is a rise toward its antipeak above baseline). Crossing times are
    # linearly interpolated between samples; NaN when the excursion is
    # unusable. These keys REPLACE any detector-level 'apd50'/'apd90'
    # (valley-based, extended=True only) once this dict is merged into the AP.
    def _peak_to_level_time(level_frac):
        """Duration from PEAK to the first crossing of level_frac of the total
        peak->antipeak drop (ms); NaN when not measurable."""
        dv_tot = ahp_min_voltage - peak_voltage       # signed total excursion
        if not np.isfinite(dv_tot) or abs(dv_tot) < 1e-9:
            return np.nan
        seg = voltage[peak_idx:min(search_end + 1, len(voltage))]
        frac = (seg - peak_voltage) / dv_tot          # 0 at peak, 1 at antipeak
        hit = np.where(frac >= level_frac)[0]
        if not hit.size:
            return np.nan                               # level never reached
        i0 = int(hit[0])
        if i0 == 0:                                     # frac is 0 there; guard
            return np.nan
        f_prev, f_now = float(frac[i0 - 1]), float(frac[i0])
        t_prev = float(time[peak_idx + i0 - 1])
        t_now = float(time[peak_idx + i0])
        # DURATION from the peak (not an absolute time): subtract peak_time
        if f_now > f_prev:                              # interpolate the crossing
            return float(t_now - peak_time
                         - (t_now - t_prev) * (f_now - level_frac)
                         / (f_now - f_prev))
        return float(t_now - peak_time)                 # exactly on that sample

    res['apd20'] = _peak_to_level_time(0.20)
    res['apd50'] = _peak_to_level_time(0.50)
    res['apd90'] = _peak_to_level_time(0.90)

    # --- STEP 1b (NEW): reference level for the amplitude ----------------
    # local_baseline first (unchanged results for every sweep that worked),
    # then the explicit resting_level, the sweep-start median (4.3 rest
    # semantics), and ap_result['resting_baseline'] as the last resort.
    if np.isfinite(local_baseline):
        refs = [('local_baseline', local_baseline)]
    else:
        refs = []
    if resting_level is not None and np.isfinite(float(resting_level)):
        refs.append(('resting_level', float(resting_level)))
    sweep_start = _sweep_start_level(time, voltage, dt)
    if np.isfinite(sweep_start):
        refs.append(('sweep_start', sweep_start))
    rb = ap_result.get('resting_baseline', np.nan)
    if rb is not None and np.isfinite(float(rb)):
        refs.append(('resting_baseline', float(rb)))

    ref_name, ref_level = None, np.nan
    for name, lvl in refs:
        if lvl - ahp_min_voltage >= min_ahp_amplitude:
            ref_name, ref_level = name, float(lvl)
            break
    if ref_name is None:
        # honest: no afterhyperpolarisation below ANY reference level; the
        # trough itself stays reported above.
        if DEBUG:
            print(f"  NOTE: trough {ahp_min_voltage:.2f} mV clears no reference "
                  f"level -> no AHP")
        return res

    res['ahp_found'] = True
    res['ahp_amplitude'] = float(ref_level - ahp_min_voltage)
    res['ahp_amplitude_reference'] = ref_name
    if DEBUG:
        print(f"  AHP trough [{method}] ref={ref_name}: t={ahp_min_time:.2f} ms, "
              f"V={ahp_min_voltage:.2f} mV, depth={res['ahp_amplitude']:.2f} mV")

    # --- STEP 2: return to the reference level DURING RECOVERY ------------
    v_rec = voltage[ahp_idx:search_end]
    t_rec = time[ahp_idx:search_end]

    # next takeoff (start of the next upstroke): a genuine return must
    # happen BEFORE it -- the original searched the whole window, so the
    # next upstroke's baseline crossing was counted as the 'return'.
    cut_idx = None
    if has_next or allow_truncated:
        # WITH a next peak: exact threshold cut (preferred) or slope-estimated
        # takeoff; without one, STILL probe the same window for an UNDETECTED
        # following upstroke, so a truncated AHP (last spike of a train / a
        # rejected neighbour) is measured to its takeoff instead of going NaN.
        if has_next and next_thr_time is not None:
            cut_idx = int(np.argmin(np.abs(t_rec - next_thr_time)))
        else:
            est = _next_takeoff_idx(t_rec, v_rec, dt)
            if est is not None:
                cut_idx = int(est)
            elif has_next:
                cut_idx = len(t_rec) - 1      # old behavior: no takeoff found
        if has_next and cut_idx is not None:
            cut_idx = min(max(cut_idx, 1), len(t_rec) - 1)

    lim = cut_idx + 1 if cut_idx is not None else len(v_rec)
    if lim > 1:
        up = np.flatnonzero((v_rec[:lim - 1] < ref_level)
                            & (v_rec[1:lim] >= ref_level))
    else:
        up = np.array([], dtype=int)
    if up.size:
        return_idx = int(up[0])
        v0, v1 = v_rec[return_idx], v_rec[return_idx + 1]
        frac = (ref_level - v0) / (v1 - v0)         # v1 > v0 guaranteed
        return_time = float(t_rec[return_idx]
                            + frac * (t_rec[return_idx + 1] - t_rec[return_idx]))
        res['ahp_return_time'] = return_time
        res['ahp_end_time'] = return_time
        res['ahp_duration'] = float(return_time - ahp_min_time)
    elif cut_idx is not None and allow_truncated:
        # NEW: the next spike takes off from / below the AHP -- cut there.
        cut_time = float(t_rec[cut_idx])
        res['ahp_truncated'] = True
        res['ahp_end_time'] = cut_time
        res['ahp_duration'] = float(cut_time - ahp_min_time)
        return_idx = cut_idx
        return_time = cut_time
        if DEBUG:
            print("  NOTE: AHP truncated at the next spike takeoff "
                  "(no return to the reference level)")
    else:
        # no next spike and no return (last spike of a ramp/step): the
        # trough is valid and kept; the rest stays NaN (original behaviour).
        if DEBUG:
            print("  NOTE: no return to reference level (ramp/step offset)")
        return res
    if res['ahp_duration'] > 0:
        res['ahp_recovery_speed'] = float(res['ahp_amplitude']
                                          / res['ahp_duration'])

    # --- STEP 3: recovery kinetics (trough -> return / cut) --------------
    if return_idx > 1:
        dt_r = np.diff(t_rec[:return_idx + 1])
        dv_r = np.diff(v_rec[:return_idx + 1])
        ok = dt_r > 0
        if np.any(ok):
            res['ahp_max_recovery_dvdt'] = float(np.max(dv_r[ok] / dt_r[ok]))
    try:
        t_fit = t_rec[:return_idx + 1] - t_rec[0]
        v_fit = v_rec[:return_idx + 1]
        if len(t_fit) > 3:
            p0 = [v_fit[0] - v_fit[-1],
                  max(res['ahp_duration'] / 3.0, 1.0), v_fit[-1]]
            bounds = ([-np.inf, 0.001, -np.inf], [np.inf, 10000.0, np.inf])
            popt, _ = curve_fit(exponential_decay, t_fit, v_fit, p0=p0,
                                bounds=bounds, maxfev=5000)
            res['ahp_recovery_tau'] = float(popt[1])
    except (RuntimeError, ValueError):
        pass                                         # fit failed -> leave NaN

    # --- STEP 4: areas and total duration -------------------------------
    # start of the AP = last upward reference crossing before the peak
    thr_idx_global = int(np.argmin(np.abs(time - threshold_time)))
    lo = max(0, peak_idx - int(round(max_search_ms / dt)))
    pre = voltage[lo:peak_idx]
    up = np.flatnonzero((pre[:-1] < ref_level) & (pre[1:] >= ref_level))
    pre_start = lo + int(up[-1]) + 1 if up.size else thr_idx_global

    end_idx = ahp_idx + return_idx + 1               # sample after return/cut
    seg_v = voltage[pre_start:end_idx] - ref_level
    seg_t = time[pre_start:end_idx]
    if len(seg_v) > 1:
        above = trapezoid(np.maximum(seg_v, 0), seg_t)
        below = abs(trapezoid(np.minimum(seg_v, 0), seg_t))
        res['baseline_to_baseline_area'] = float(above + below)

    seg_v = voltage[peak_idx:end_idx] - ref_level
    seg_t = time[peak_idx:end_idx]
    if len(seg_v) > 1:
        res['ahp_area'] = float(abs(trapezoid(np.minimum(seg_v, 0), seg_t)))

    bl_center = ap_result.get('local_bl_center_time', np.nan)
    if np.isfinite(bl_center):
        res['total_ap_duration'] = float(return_time - bl_center)
    return res

# ============================================================
# SECTION 3: SINGLE-AP REPORT & PLOT
# ============================================================

# ------------------------------------------------------------------
# print_ap_result
# Goal:   console report of one merged AP dict
# Inputs: ap_result (merged)
# Output: None (prints lines to console)
# ------------------------------------------------------------------

def print_ap_result(result: Dict[str, Any]) -> None:
    """Console report of one merged AP + tau + AHP dictionary."""
    print("\n" + "=" * 60)
    print("  ACTION POTENTIAL & AFTERHYPERPOLARIZATION ANALYSIS")
    print("=" * 60)
    if not result.get('found', False):
        print("  >> NO ACTION POTENTIAL DETECTED <<")
        return
    g = result.get
    print("  --- Action Potential ---")
    print(f"  Resting baseline  : {_fmt(g('resting_baseline'))} mV")
    print(f"  Local baseline    : {_fmt(g('local_baseline'))} mV")
    print(f"  Threshold ({DVDT_THRESHOLD} mV/ms): {_fmt(g('threshold_voltage'))} mV"
          f"  @ {_fmt(g('threshold_time'))} ms")
    print(f"  Threshold (20 mV/ms): {_fmt(g('threshold20_voltage'))} mV"
          f"  @ {_fmt(g('threshold20_time'))} ms")
    print(f"  Peak voltage      : {_fmt(g('peak_voltage'))} mV  @ {_fmt(g('peak_time'))} ms")
    print(f"  Peak amplitude    : {_fmt(g('amplitude'))} mV  (from resting baseline)")
    print(f"  Rise time         : {_fmt(g('rise_time'))} ms")
    print(f"  Rise tau (10-90%) : {_fmt(g('rise_tau_10_90'))} ms")
    print(f"  Rise tau (20-80%) : {_fmt(g('rise_tau_20_80'))} ms")
    print(f"  Rise tau (50-90%) : {_fmt(g('rise_tau_50_90'))} ms")
    print(f"  Half-amplitude V  : {_fmt(g('half_amplitude_voltage'))} mV")
    print(f"  Half-width        : {_fmt(g('half_width'))} ms")
    print(f"  Width at 20%      : {_fmt(g('width_20'))} ms")
    print(f"  Fall time (to half): {_fmt(g('fall_time'))} ms")
    print(f"  Decay tau (90-50%): {_fmt(g('decay_tau_90_50'))} ms")
    print(f"  Decay tau (90-10%): {_fmt(g('decay_tau_90_10'))} ms")
    print(f"  Max dV/dt (up)    : {_fmt(g('max_dvdt'))} mV/ms")
    print(f"  Min dV/dt (down)  : {_fmt(g('min_dvdt'))} mV/ms")
    print(f"  Time to half rise : {_fmt(g('time_to_half_rise'))} ms")
    print(f"  Time to max rise  : {_fmt(g('time_to_max_rise_slope'))} ms")
    print(f"  Time to max decay : {_fmt(g('time_to_max_decay_slope'))} ms")
    print(f"  Area under AP     : {_fmt(g('area_under_ap'))} mV*ms (threshold to threshold)")
    print(f"  Baseline-to-baseline area: {_fmt(g('baseline_to_baseline_area'))} mV*ms")

    print("\n  --- Afterhyperpolarization (AHP) ---")
    if not result.get('ahp_found', False):
        print("  >> No significant AHP detected <<")
        print("=" * 60)
        return
    print(f"  AHP area          : {_fmt(g('ahp_area'))} mV*ms")
    print(f"  AHP min voltage   : {_fmt(g('ahp_min_voltage'))} mV  @ {_fmt(g('ahp_min_time'))} ms")
    print(f"  AHP amplitude     : {_fmt(g('ahp_amplitude'))} mV  (below local baseline)")
    print(f"  Peak to AHP amp   : {_fmt(g('peak_to_ahp_amplitude'))} mV")
    print(f"  Repolarization (peak->antipeak): {_fmt(g('ahp_latency'))} ms")
    print(f"  Threshold->antipeak: {_fmt(g('threshold_to_ahp_latency'))} ms")
    print(f"  AHP duration      : {_fmt(g('ahp_duration'))} ms")
    print(f"  APD20/50/90       : {_fmt(g('apd20'))} / {_fmt(g('apd50'))} / "
          f"{_fmt(g('apd90'))} ms (peak -> antipeak)")
    print(f"  Total AP duration : {_fmt(g('total_ap_duration'))} ms (baseline to baseline)")
    ret = g('ahp_return_time')
    if ret is None or not np.isfinite(ret):
        print("  AHP return time   : did not return within search window")
    print(f"  AHP recovery speed: {_fmt(g('ahp_recovery_speed'), '.3f')} mV/ms")
    print(f"  AHP recovery tau  : {_fmt(g('ahp_recovery_tau'))} ms")
    print(f"  Max recovery dV/dt: {_fmt(g('ahp_max_recovery_dvdt'), '.3f')} mV/ms")
    print("=" * 60)



# ------------------------------------------------------------------
# plot_ap_result
# Goal:   single-AP figure: trace, baselines, half-amplitude line, markers
# Inputs: sweep data + ap_result (+ sweep info)
# Output: matplotlib Figure
# ------------------------------------------------------------------

def plot_ap_result(time, voltage, result, t_start=None, t_end=None,
                   ap_number=None, sweep_number=None, filename=None,
                   save=False, path=None) -> None:
    """Single-AP figure: trace, baselines, half-amplitude line, markers,
    shaded rise / repolarization / AHP phases, ID box."""
    time = np.asarray(time, dtype=float)
    voltage = np.asarray(voltage, dtype=float)
    ts = t_start if t_start is not None else time[0]
    te = t_end if t_end is not None else time[-1]
    mask = (time >= ts) & (time <= te)

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(time[mask], voltage[mask], 'k-', lw=1.5, label='Voltage')

    if result.get('found', False):
        resting_bl = result.get('resting_baseline')
        local_bl = result.get('local_baseline')
        thr_t, thr_v = result['threshold_time'], result['threshold_voltage']
        pk_t, pk_v = result['peak_time'], result['peak_voltage']
        if np.isfinite(resting_bl):
            ax.axhline(resting_bl, color='darkgray', ls=':', lw=1.5,
                       label=f"Resting baseline ({resting_bl:.1f} mV)")
        if np.isfinite(local_bl):
            ax.axhline(local_bl, color='cyan', ls='--', lw=1.5,
                       label=f"Local baseline ({local_bl:.1f} mV)")
        ax.plot(thr_t, thr_v, 'go', ms=10, label=f"Threshold ({thr_v:.1f} mV)")
        ax.axvline(thr_t, color='green', ls='--', alpha=0.3)
        ax.plot(pk_t, pk_v, 'r^', ms=10, label=f"Peak ({pk_v:.1f} mV)")
        half_v = thr_v + (pk_v - thr_v) / 2.0
        ax.axhline(half_v, color='orange', ls='--', lw=1.5,
                   label=f"Half-amplitude ({half_v:.1f} mV)")
        ax.axvspan(thr_t, pk_t, color='blue', alpha=0.12,
                   label=f"Rise time ({result['rise_time']:.2f} ms)")
        if result.get('ahp_found', False):
            ahp_t, ahp_v = result['ahp_min_time'], result['ahp_min_voltage']
            ax.axvspan(pk_t, ahp_t, color='red', alpha=0.15,
                       label=f"Repolarization ({ahp_t - pk_t:.2f} ms)")
            ax.plot(ahp_t, ahp_v, 'bv', ms=10, label=f"AHP min ({ahp_v:.1f} mV)")
            ret = result.get('ahp_return_time')
            if ret is not None and np.isfinite(ret) and ret > ahp_t:
                ax.axvline(ret, color='purple', ls='--', alpha=0.5)
                ax.axvspan(ahp_t, ret, color='purple', alpha=0.15,
                           label=f"AHP duration ({result['ahp_duration']:.1f} ms)")
            else:
                ax.axvspan(ahp_t, min(te, ahp_t + 500.0), color='purple', alpha=0.08,
                           label="AHP (no recovery detected)")

    ax.set_xlabel('Time (ms)', fontsize=12)
    ax.set_ylabel('Voltage (mV)', fontsize=12)
    ax.set_title('Action Potential & AHP Analysis', fontsize=14, fontweight='bold')
    ax.legend(loc='upper right', fontsize=8, framealpha=0.9)
    ax.grid(alpha=0.3)
    if ap_number is not None:
        lines = [f"AP #{ap_number} @ {result.get('peak_time', 0):.2f} ms"]
        if sweep_number is not None:
            lines.append(f"Sweep {sweep_number}")
        if filename is not None:
            lines.append(str(filename))
        ax.text(0.98, 0.02, "\n".join(lines), transform=ax.transAxes,
                fontsize=10, fontweight='bold', ha='right', va='bottom',
                bbox=dict(boxstyle='round,pad=0.5', facecolor='wheat', alpha=0.8))
    fig.tight_layout()

    save_base = None
    if save and sweep_number is not None and ap_number is not None:
        stem = os.path.splitext(filename or FILENAME)[0]
        save_base = f"{stem}_sweep{sweep_number}_AP{ap_number}"
    _finalize_figure(fig, save_base, path)






# ============================================================
# SECTION 4: MULTI-AP / MULTI-SWEEP VISUALIZATION
# All functions below reuse the precomputed all_sweeps_results
# (APs are detected ONCE, in process_all_sweeps).
# ============================================================

# ------------------------------------------------------------------
# visualize_all_sweeps_with_peaks
# Goal:   waterfall view: all sweeps offset and stacked, peaks marked
# Inputs: all_sweeps_results
# Output: Figure(s)
# ------------------------------------------------------------------

def visualize_all_sweeps_with_peaks(all_sweeps_results, window_start=None, window_end=None,
                                    filename=None, path=None, save=True) -> None:
    """Stacked ('waterfall') view of all analyzed sweeps offset by 140 mV,
    AP peaks marked with red dots, per-trace sweep labels."""
    filename = filename or FILENAME
    path = path or PATH
    windowed = window_start is not None and window_end is not None

    fig, ax = plt.subplots(figsize=(14, 10))
    offset_step = 140
    total_aps = 0
    sweep_info = []
    for k, sr in enumerate(all_sweeps_results):
        time, voltage = sr['time'], sr['voltage']
        offset = offset_step * k                     # no gaps for excluded sweeps
        if windowed:
            m = (time >= window_start) & (time <= window_end)
            t_plot, v_plot = time[m], voltage[m]
        else:
            t_plot, v_plot = time, voltage
        ax.plot(t_plot, v_plot + offset, color='C0', linewidth=0.8, alpha=0.7)
        ap_count = 0
        for ap in sr['ap_data']:
            pt = ap['peak_time']
            if not windowed or (window_start <= pt <= window_end):
                ax.plot(pt, ap['peak_voltage'] + offset, 'ro', ms=5, zorder=5)
                ap_count += 1
        total_aps += ap_count
        sweep_info.append((sr['sweep_number'], offset,
                           (t_plot[0], t_plot[-1]) if len(t_plot) else (0, 0)))

    for sn, offset, trange in sweep_info:
        ax.text(trange[0], offset + 20, f"Sweep {sn}", fontsize=10,
                color='darkblue', fontweight='bold', va='bottom', ha='left',
                bbox=dict(boxstyle='round,pad=0.25', facecolor='white',
                          alpha=0.85, edgecolor='darkblue', linewidth=0.5))
    ax.get_yaxis().set_visible(False)
    if windowed:
        ax.set_xlim(window_start, window_end)
    ax.set_xlabel('Time (ms)', fontsize=12)
    line1 = f'{filename} — {len(all_sweeps_results)} sweeps — {total_aps} APs detected'
    if windowed:
        line1 += f' — window: {window_start:.0f}–{window_end:.0f} ms'
    parts = []
    if CELL_ID is not None:
        parts.append(f'Cell: {CELL_ID}')
    if CONDITION is not None:
        parts.append(f'Condition: {CONDITION}')
    ax.set_title(line1 + ('\n' + ' — '.join(parts) if parts else ''),
                 fontsize=14, fontweight='bold')
    fig.tight_layout()
    suffix = "_all_sweeps_AP_peaks_windowed" if windowed else "_all_sweeps_AP_peaks"
    _finalize_figure(fig, os.path.splitext(filename)[0] + suffix if save else None, path)









# ------------------------------------------------------------------
# visualize_all_aps_summary
# Goal:   one multi-panel grid summarising every detected AP
# Inputs: all_sweeps_results
# Output: Figure
# ------------------------------------------------------------------

def visualize_all_aps_summary(all_sweeps_results, save_plots=True,
                              filename=None, path=None) -> None:
    """One multi-panel grid figure with every detected AP; grid shape chosen
    closest to 3:2 aspect, empty panels hidden."""
    filename = filename or FILENAME
    path = path or PATH

    all_aps_data = []
    for sr in all_sweeps_results:
        aps = sr['ap_data']
        for i, ap in enumerate(aps):
            all_aps_data.append({
                'sweep': sr['sweep_number'], 'ap_num': ap['ap_number'],
                'time': sr['time'], 'voltage': sr['voltage'],
                'prev_peak': aps[i - 1]['peak_time'] if i > 0 else None,
                'next_peak': aps[i + 1]['peak_time'] if i + 1 < len(aps) else None,
                'res': ap,
            })

    total = len(all_aps_data)
    if total == 0:
        print("No APs found to summarize.")
        return
    print(f"Found {total} APs. Generating summary plot...")

    # Grid layout closest to 3:2 overall aspect
    n_cols = min(range(1, min(total + 1, 20)),
                 key=lambda c: abs(c / int(np.ceil(total / c)) - 1.5))
    n_rows = int(np.ceil(total / n_cols))
    print(f"  Grid layout: {n_rows} rows x {n_cols} columns")

    fig, axes = plt.subplots(n_rows, n_cols, squeeze=False,
                             figsize=(n_cols * 4.0, n_rows * (4.0 / 1.5) + 1.0))
    fig.suptitle(f'All Detected Action Potentials (Total: {total})',
                 fontsize=16, fontweight='bold')

    for idx, data in enumerate(all_aps_data):
        ax = axes[idx // n_cols, idx % n_cols]
        time, voltage, res = data['time'], data['voltage'], data['res']
        ps, pe = _ap_plot_window(time, voltage, res, data['prev_peak'], data['next_peak'])
        m = (time >= ps) & (time <= pe)
        ax.plot(time[m], voltage[m], color='black', linewidth=1.0)
        pk_t, pk_v = res['peak_time'], res['peak_voltage']
        thr_t, thr_v = res['threshold_time'], res['threshold_voltage']
        ax.plot(pk_t, pk_v, 'y^', ms=5, zorder=5, markeredgecolor='black')
        ax.plot(thr_t, thr_v, 'go', ms=5, zorder=5, markeredgecolor='black')
        ahp_t, ahp_v = res.get('ahp_min_time'), res.get('ahp_min_voltage')
        if ahp_t is not None and np.isfinite(ahp_t):
            ax.plot(ahp_t, ahp_v, 'bv', ms=5, zorder=5, markeredgecolor='black')
        if np.isfinite(res.get('local_baseline', np.nan)):
            ax.axhline(res['local_baseline'], color='cyan', ls='--', lw=1, alpha=0.7)
        if np.isfinite(res.get('resting_baseline', np.nan)):
            ax.axhline(res['resting_baseline'], color='darkgray', ls=':', lw=1, alpha=0.7)
        ax.axvspan(thr_t, pk_t, color='blue', alpha=0.15)
        if ahp_t is not None and np.isfinite(ahp_t):
            ax.axvspan(pk_t, ahp_t, color='orange', alpha=0.15)
            if res.get('ahp_found', False):
                ret = res.get('ahp_return_time', np.nan)
                end = ret if np.isfinite(ret) and ret > ahp_t else pe
                ax.axvspan(ahp_t, end, color='purple', alpha=0.12)
        ax.set_title(f"S{int(data['sweep'])} AP{int(data['ap_num'])}",
                     fontsize=9, fontweight='bold')
        ax.set_xlabel('ms', fontsize=7)
        ax.set_ylabel('mV', fontsize=7)
        ax.tick_params(axis='both', labelsize=6)
        ax.grid(True, alpha=0.2, linestyle=':', linewidth=0.5)
        ax.set_xlim(ps, pe)

    for idx in range(total, n_rows * n_cols):
        axes[idx // n_cols, idx % n_cols].axis('off')
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    save_base = os.path.splitext(filename)[0] + "_all_APs_summary" if save_plots else None
    _finalize_figure(fig, save_base, path)



# ------------------------------------------------------------------
# visualize_mean_ap_overlaid
# Goal:   peak-aligned mean +/-1000 ms snippets from all sweeps
# Inputs: all_sweeps_results
# Output: Figure + statistics console output
# ------------------------------------------------------------------





def visualize_mean_ap_overlaid(all_sweeps_results, filename=None, path=None) -> None:
    """Peak-aligned snippets from all sweeps, averaged; mean trace exported to
    CSV and re-analyzed (dvdt_min = DVDT_THRESHOLD) with resting baseline forced
    to the first analyzed sweep; individual traces (grey) + mean (red).

    Edge-robust + plant-aware: APs whose context is cut off by the sweep
    start/end are clipped and included instead of dropped; sweeps with
    another sampling interval are resampled onto the common grid; for
    seconds-long APs the +/-1000 ms analysis context and the display window
    auto-scale to the APs' own measured durations; a failed mean-trace
    re-analysis still yields the figure (annotations omitted); the console
    reports
    used / clipped / skipped APs and states the reason whenever nothing can
    be overlaid."""
    filename = filename or FILENAME
    path = path or PATH
    if not all_sweeps_results:
        print("No sweeps available (all excluded).")
        return

    t_before_avg, t_after_avg = 1000.0, 1000.0   # analysis context (ms)
    t_before_disp, t_after_disp = 100.0, 150.0   # display window (ms)

    # ---- AP duration estimate -> context scaling (slow events) -------------
    # The context must COVER the AP, not the other way round: with a
    # seconds-long AP a fixed +/-1000 ms window cuts the trace
    # mid-repolarisation, the mean-trace re-analysis then finds no
    # repolarisation the function would abort without a figure.  dur_est is the
    # over every detected AP of max(half_width, rise_time + fall_time) -- all
    # default 4.3 keys, no extended output needed.
    dur_est = 0.0
    durs = []
    for sr in all_sweeps_results:
        for ap in (sr.get('ap_data') if isinstance(sr, dict) else None) or []:
            if not isinstance(ap, dict):
                continue
            d = 0.0
            for key in ('half_width',):
                val = ap.get(key)
                if val is not None and np.isfinite(val):
                    d = max(d, float(val))
            rt, ft = ap.get('rise_time'), ap.get('fall_time')
            if rt is not None and ft is not None and np.isfinite(rt) and np.isfinite(ft):
                d = max(d, float(rt) + float(ft))
            if d > 0.0:
                durs.append(d)
    if durs:
        dur_est = float(np.median(durs))
    if dur_est > 0.0:
        # 1.5x before (covers the upstroke + takeoff), 2.5x after (covers the
        # repolarisation tail + AHP); never smaller than that default, so fast
        # sweeps keep exactly this behaviour.
        t_before_avg = max(t_before_avg, 1.5 * dur_est)
        t_after_avg = max(t_after_avg, 2.5 * dur_est)
        if t_before_avg > 1000.0 or t_after_avg > 1000.0:
            print(f"  Slow APs: context auto-scaled to -{t_before_avg:.0f} / "
                  f"+{t_after_avg:.0f} ms around the peak "
                  f"(median AP span {dur_est:.0f} ms)")

    # Resting baseline from first analyzed sweep
    first = all_sweeps_results[0]
    t0 = np.asarray(first['time'], dtype=float)
    v0 = np.asarray(first['voltage'], dtype=float)
    if t0.size != v0.size or t0.size < 3:
        print("WARNING: first sweep has no usable time/voltage; overlay aborted.")
        return
    dt0 = float(np.median(np.diff(t0)))
    if not np.isfinite(dt0) or dt0 <= 0:
        print("WARNING: first sweep has an invalid time base; overlay aborted.")
        return
    if dt0 < 0.005:                              # seconds-based time -> ms
        t0 = t0 * 1000.0
        dt0 = dt0 * 1000.0
    n = min(len(v0), max(100, int(round(1000.0 / dt0))))
    rest_bl_first = float(np.mean(v0[:n]))
    # prefer the detector's own robust baseline of the first detected AP (p10
    # of the sweep / p90 for inverted recordings -- correct where the sweep
    # head overlaps an AP); a plain head average stays as the fallback.
    _aps0 = first.get('ap_data') or [] if isinstance(first, dict) else []
    if _aps0 and isinstance(_aps0[0], dict):
        _rb = _aps0[0].get('resting_baseline')
        if _rb is not None and np.isfinite(_rb):
            rest_bl_first = float(_rb)
    print(f"Using resting baseline from sweep {first['sweep_number']}: "
          f"{rest_bl_first:.2f} mV")

    # ---- gather one clipped, peak-aligned snippet per AP --------------------
    # snips[i] = (dt_ms, t_rel, v_rel): t_rel = time - peak_time, clipped to
    # the sweep bounds; without clipping such an AP would be dropped entirely.
    snips = []
    n_total = n_skip = n_no_key = n_bad_sweeps = 0
    for sr in all_sweeps_results:
        time = np.asarray(sr['time'], dtype=float)
        voltage = np.asarray(sr['voltage'], dtype=float)
        if time.size != voltage.size or time.size < 3:
            n_bad_sweeps += 1
            continue
        ok = np.isfinite(time) & np.isfinite(voltage)
        if not ok.all():                         # drop corrupted samples
            time, voltage = time[ok], voltage[ok]
            if time.size < 3:
                n_bad_sweeps += 1
                continue
        dt = float(np.median(np.diff(time)))
        if not np.isfinite(dt) or dt <= 0:
            n_bad_sweeps += 1
            continue
        if dt < 0.005:                           # seconds-based time -> ms
            time, dt = time * 1000.0, dt * 1000.0
            pt_scale = 1000.0                    # peak_time is in seconds too
        else:
            pt_scale = 1.0
        aps = sr.get('ap_data')
        if aps is None:
            n_no_key += 1
            aps = []
        for ap in aps:
            n_total += 1
            pt = ap.get('peak_time') if isinstance(ap, dict) else None
            if pt is None or not np.isfinite(pt):
                n_skip += 1                      # malformed entry
                continue
            pt = float(pt) * pt_scale
            pk = int(np.argmin(np.abs(time - pt)))
            a = max(pk - int(round(t_before_avg / dt)), 0)     # clip, not skip
            b = min(pk + int(round(t_after_avg / dt)), time.size)
            if b - a < max(6, int(round(2.0 / dt))):
                n_skip += 1                      # peak (almost) at the edge
                continue
            t_rel = time[a:b] - pt
            if np.any(np.diff(t_rel) <= 0.0):    # non-monotonic timestamps
                t_rel = np.maximum.accumulate(t_rel)
            snips.append((dt, t_rel, voltage[a:b]))

    if n_bad_sweeps:
        print(f"  NOTE: {n_bad_sweeps} sweep(s) with unusable time/voltage ignored")
    if n_no_key:
        print(f"  NOTE: {n_no_key} sweep(s) without 'ap_data' ignored")
    if not snips:
        why = ("0 APs in ap_data across "
               f"{len(all_sweeps_results)} sweep(s)") if n_total == 0 else (
                  f"{n_total} AP(s) present, {n_skip} skipped "
                  "(no usable data around the peak)")
        print(f"No APs found to overlay ({why})")
        return

    # ---- common peak-aligned grid (step = first contributing sweep's dt) ----
    dt_grid = snips[0][0]
    grid = np.arange(-int(round(t_before_avg / dt_grid)),
                     int(round(t_after_avg / dt_grid))) * dt_grid
    sums = np.zeros(grid.size)
    counts = np.zeros(grid.size, dtype=int)
    aligned = []                                 # (first grid index, values)
    n_clipped = n_resampled = 0
    half = 0.5 * dt_grid                         # half-sample tolerance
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
        if t_rel[0] > grid[0] + half or t_rel[-1] < grid[-1] - half:
            n_clipped += 1                       # context cut by a sweep edge
        if abs(dt_s - dt_grid) > 0.01 * dt_grid:
            n_resampled += 1                     # other sampling interval

    n_ap = len(aligned)
    if n_ap == 0:
        print("No APs found to overlay (alignment produced no usable samples)")
        return

    # ---- mean over the region the data actually cover -----------------------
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

    msg = f"Averaging {n_ap} of {n_total} APs (+/-{t_before_avg:.0f} ms context"
    if n_clipped:
        msg += f"; {n_clipped} clipped at sweep edges"
    if n_resampled:
        msg += f"; {n_resampled} resampled onto the {dt_grid:g} ms grid"
    if n_skip:
        msg += f"; {n_skip} skipped"
    print(msg + ")")
    print(f"  Mean trace covers {time_axis[0]:.1f} .. {time_axis[-1]:.1f} ms around "
          f"the peak ({int(counts[i_lo:i_hi].min())}..{int(counts[i_lo:i_hi].max())} "
          f"APs per point)")

    # Save mean trace CSV
    os.makedirs(path, exist_ok=True)
    csv_path = os.path.join(path, os.path.splitext(filename)[0] + "_mean_AP.csv")
    np.savetxt(csv_path, np.column_stack((time_axis, mean_trace)),
               delimiter=',', header='time_ms,mean_voltage_mV',
               comments='', fmt='%.6f')
    print(f"  Saved mean AP data: {csv_path} ({len(time_axis)} points, n={n_ap})")

    # Re-analyze the mean trace.  An older version aborted here when the
    # re-analysis found nothing (plant data with a truncated context); now
    # figure is still produced, just without the annotation layer.
    mean_aps = find_all_aps(time_axis, mean_trace, dvdt_min=DVDT_THRESHOLD)
    m = None
    if not mean_aps:
        print("  WARNING: no AP detected on mean trace "
              "(plotting the average without annotations)")
    else:
        m = min(mean_aps, key=lambda a: abs(a['peak_time']))
        m['resting_baseline'] = rest_bl_first
        m['amplitude'] = m['peak_voltage'] - rest_bl_first
        try:
            m = {**m, **calculate_ap_tau(time_axis, mean_trace, m),
                 **calculate_ahp_parameters(time_axis, mean_trace, m)}
        except Exception as exc:                 # noqa: BLE001
            print(f"  NOTE: tau/AHP analysis of the mean trace failed "
                  f"({type(exc).__name__}: {exc}); annotations limited to the "
                  f"AP itself")
        print(f"  Mean curve analysis (dvdt_min={DVDT_THRESHOLD} mV/ms):")
        print(f"    Resting baseline: {_fmt(m['resting_baseline'])} mV")
        print(f"    Local baseline  : {_fmt(m['local_baseline'])} mV")
        print(f"    Threshold @ {_fmt(m['threshold_time'])} ms, {_fmt(m['threshold_voltage'])} mV")
        print(f"    Peak @ {_fmt(m['peak_time'])} ms, {_fmt(m['peak_voltage'])} mV")
        print(f"    Amplitude: {_fmt(m['amplitude'])} mV")
        if m.get('ahp_found', False):
            print(f"    AHP min @ {_fmt(m['ahp_min_time'])} ms, {_fmt(m['ahp_min_voltage'])} mV")
            print(f"    AHP return @ {_fmt(m.get('ahp_return_time'))} ms")
        if m['peak_voltage'] < rest_bl_first - 1.0:
            print("  NOTE: mean AP is INVERTED (peak below the resting "
                  "baseline); all annotated values are in the recorded sign")

    # ---- display window: auto-scale for slow APs, 100/150 ms otherwise ------
    if m is not None and dur_est > 1000.0:
        thr_t = m['threshold_time']
        pk_t = m['peak_time']
        need_before = 100.0
        if np.isfinite(thr_t):
            need_before = max(100.0, 1.3 * abs(min(thr_t, 0.0)))
        need_after = 150.0
        ret = m.get('ahp_return_time')
        hw = m.get('half_width')
        if ret is not None and np.isfinite(ret) and ret > pk_t:
            tail = float(ret)
        elif hw is not None and np.isfinite(hw) and hw > 0:
            tail = pk_t + 2.5 * float(hw)
        else:
            tail = pk_t + 150.0
        need_after = max(150.0, 1.15 * (tail - pk_t))
        t_before_disp = min(t_before_avg, need_before)
        t_after_disp = min(t_after_avg, need_after)
        print(f"  Display window: -{t_before_disp:.0f}..+{t_after_disp:.0f} ms "
              f"(auto-scaled for a ~{dur_est:.0f} ms AP)")

    # ---- Plot ----
    fig, ax = plt.subplots(figsize=(12, 6))
    disp = (time_axis >= -t_before_disp) & (time_axis <= t_after_disp)
    for i0, vals in aligned:                     # grey: per-AP clipped snippets
        off = i0 - i_lo
        seg_t = time_axis[off:off + vals.size]
        dm = (seg_t >= -t_before_disp) & (seg_t <= t_after_disp)
        if dm.any():
            ax.plot(seg_t[dm], vals[dm], color='gray', alpha=0.3, linewidth=1.2)
    ax.plot(time_axis[disp], mean_trace[disp], color='red', linewidth=3,
            label=f'Mean AP (n={n_ap})')
    if m is not None:
        thr_t, thr_v = m['threshold_time'], m['threshold_voltage']
        pk_t, pk_v = m['peak_time'], m['peak_voltage']
        local_bl = m['local_baseline']
        half_v = thr_v + (pk_v - thr_v) / 2.0
        ax.axhline(rest_bl_first, color='darkgray', ls=':', lw=1.5, alpha=0.8,
                   label=f'Resting baseline ({rest_bl_first:.1f} mV, first sweep)')
        ax.axhline(local_bl, color='cyan', ls='--', lw=1.5, alpha=0.8,
                   label=f'Local baseline ({local_bl:.1f} mV)')
        ax.axhline(half_v, color='orange', ls='-.', lw=1.5, alpha=0.8,
                   label=f'Half-amplitude ({half_v:.1f} mV)')
        ax.plot(thr_t, thr_v, 'go', ms=10, label=f'Threshold ({thr_v:.1f} mV @ {thr_t:.1f} ms)')
        ax.axvline(thr_t, color='green', ls='--', alpha=0.3)
        ax.plot(pk_t, pk_v, 'y^', ms=10, label=f'Peak ({pk_v:.1f} mV)')
        ax.axvspan(thr_t, pk_t, color='blue', alpha=0.15, label=f'Rise ({pk_t - thr_t:.2f} ms)')
        if m.get('ahp_found', False):
            ahp_t, ahp_v = m['ahp_min_time'], m['ahp_min_voltage']
            ax.axvspan(pk_t, ahp_t, color='orange', alpha=0.15,
                       label=f'Repolarization ({ahp_t - pk_t:.2f} ms)')
            ax.plot(ahp_t, ahp_v, 'bv', ms=10, label=f'AHP min ({ahp_v:.1f} mV @ {ahp_t:.1f} ms)')
            ret = m.get('ahp_return_time')
            if ret is not None and np.isfinite(ret) and ret > ahp_t:
                if ret <= t_after_disp:
                    ax.axvspan(ahp_t, ret, color='purple', alpha=0.15,
                               label=f'AHP ({ret - ahp_t:.2f} ms)')
                    ax.plot(ret, local_bl, 'x', color='purple', ms=12, mew=2,
                            label=f'Baseline return ({ret:.1f} ms)')
                    ax.axvline(ret, color='purple', ls='--', alpha=0.5)
                else:
                    ax.axvspan(ahp_t, t_after_disp, color='purple', alpha=0.10,
                               label=f'AHP (return @ {ret:.0f} ms, outside window)')
            else:
                ax.axvspan(ahp_t, t_after_disp, color='purple', alpha=0.10,
                           label='AHP (no return detected)')
    ax.axvline(0, color='black', ls='--', lw=1, alpha=0.5, label='Peak (t=0)')
    ax.set_xlabel('Time relative to peak (ms)', fontsize=12)
    ax.set_ylabel('Voltage (mV)', fontsize=12)
    ax.set_title(f'Mean Action Potential (n={n_ap}, dvdt_min={DVDT_THRESHOLD} mV/ms)',
                 fontsize=14, fontweight='bold')
    ax.legend(loc='upper right', fontsize=8, framealpha=0.9)
    ax.set_xlim(-t_before_disp, t_after_disp)
    fig.tight_layout()
    _finalize_figure(fig, os.path.splitext(filename)[0] + "_all_AP_overlaid", path)

# ============================================================
# SECTION 5: DATA PROCESSING
# ============================================================

# ------------------------------------------------------------------
# process_all_sweeps
# Goal:   main loop: detect APs ONCE per sweep, attach tau/AHP/ISI; skips EXCLUDED_SWEEPS
# Inputs: abf
# Output: list of per-sweep result dicts (incl. time/voltage arrays)
# ------------------------------------------------------------------

def process_all_sweeps(abf: pyabf.ABF) -> List[Dict[str, Any]]:
    """Main analysis loop: detect APs ONCE per sweep and attach tau, AHP
    (next-peak-bounded) and per-AP ISI. Everything downstream reuses this."""
    all_sweeps_results = []
    for sn in abf.sweepList:
        if sn in EXCLUDED_SWEEPS:
            print(f"  Skipping excluded sweep {sn}")
            continue
        time, voltage = _read_sweep(abf, sn)
        aps = find_all_aps(time, voltage, dvdt_min=DVDT_THRESHOLD)
        for i, ap in enumerate(aps):
            next_pt = aps[i + 1]['peak_time'] if i + 1 < len(aps) else None
            ap.update(calculate_ap_tau(time, voltage, ap, next_peak_time=next_pt))
            ap.update(calculate_ahp_parameters(time, voltage, ap, next_peak_time=next_pt,
                                   next_ap=aps[i+1] if i+1 < len(aps) else None))
            # per-AP ISI (interval from previous AP in the same sweep)
            ap['isi_ms'] = float(ap['peak_time'] - aps[i - 1]['peak_time']) if i > 0 else np.nan
        all_sweeps_results.append({
            'sweep_number': sn,
            'ap_data': aps,
            'num_aps': len(aps),
            'time': time,
            'voltage': voltage,
        })
    return all_sweeps_results



# ------------------------------------------------------------------
# calculate_accommodation_and_isi
# Goal:   per-sweep ISI mean/CV + accommodation ratios; MODIFIES sweeps in place
# Inputs: all_sweeps_results
# Output: global ISI statistics dict
# ------------------------------------------------------------------

def calculate_accommodation_and_isi(all_sweeps_results: List[Dict[str, Any]]) -> Dict[str, float]:
    """Per-sweep ISI mean/CV, accommodation ratios (AP2/AP1, ISI23/ISI12 from the
    first suitable sweep; last/first from the sweep with the most APs), pooled
    ISI statistics. MODIFIES the sweep dictionaries in place."""
    def _valid(x):
        return x is not None and np.isfinite(x) and float(x) > 0

    print(f"\n  Analyzing {len(all_sweeps_results)} sweeps...")
    sweep_isis, all_isis = {}, []
    for sr in all_sweeps_results:
        sr.update({'amp_ratio_2_1': np.nan, 'amp_ratio_last_first': np.nan,
                   'isi_ratio_23_12': np.nan, 'isi_ratio_last_first': np.nan,
                   'isi_mean': np.nan, 'isi_cv': np.nan, 'accommodation_sweep': False})
        aps = sorted([a for a in sr.get('ap_data', []) if np.isfinite(a.get('peak_time', np.nan))],
                     key=lambda a: a['peak_time'])
        isis = [b['peak_time'] - a['peak_time'] for a, b in zip(aps[:-1], aps[1:])
                if b['peak_time'] > a['peak_time']]
        sweep_isis[sr['sweep_number']] = isis
        all_isis.extend(isis)
        if isis:
            sr['isi_mean'] = float(np.mean(isis))
            print(f"    Sweep {sr['sweep_number']}: {len(aps)} APs, {len(isis)} ISIs,"
                  f" mean ISI = {sr['isi_mean']:.2f} ms")
        if len(isis) > 1 and np.mean(isis) > 0:
            sr['isi_cv'] = float(np.std(isis, ddof=1) / np.mean(isis))

    # AP2/AP1: first sweep with >= 2 APs
    for sr in all_sweeps_results:
        aps = sorted([a for a in sr['ap_data'] if _valid(a.get('amplitude'))],
                     key=lambda a: a['peak_time'])
        if len(aps) >= 2:
            sr['amp_ratio_2_1'] = float(aps[1]['amplitude'] / aps[0]['amplitude'])
            sr['accommodation_sweep'] = True
            print(f"    AP2/AP1 ratio: {sr['amp_ratio_2_1']:.3f} (sweep {sr['sweep_number']})")
            break

    # ISI23/ISI12: first sweep with >= 2 ISIs
    for sr in all_sweeps_results:
        isis = sweep_isis.get(sr['sweep_number'], [])
        if len(isis) >= 2 and isis[0] > 0:
            sr['isi_ratio_23_12'] = float(isis[1] / isis[0])
            sr['accommodation_sweep'] = True
            print(f"    ISI23/ISI12 ratio: {sr['isi_ratio_23_12']:.3f} (sweep {sr['sweep_number']})")
            break

    # Last/first ratios: sweep with the most APs
    max_sr = max(all_sweeps_results, key=lambda s: len(s.get('ap_data', [])), default=None)
    if max_sr is not None and len(max_sr['ap_data']) >= 2:
        aps = sorted([a for a in max_sr['ap_data'] if _valid(a.get('amplitude'))],
                     key=lambda a: a['peak_time'])
        if len(aps) >= 2:
            max_sr['amp_ratio_last_first'] = float(aps[-1]['amplitude'] / aps[0]['amplitude'])
            max_sr['accommodation_sweep'] = True
            print(f"    APlast/AP1 ratio: {max_sr['amp_ratio_last_first']:.3f} "
                  f"(sweep {max_sr['sweep_number']}, {len(max_sr['ap_data'])} APs)")
        isis = sweep_isis.get(max_sr['sweep_number'], [])
        if len(isis) >= 2 and isis[0] > 0:
            max_sr['isi_ratio_last_first'] = float(isis[-1] / isis[0])
            max_sr['accommodation_sweep'] = True
            print(f"    ISIlast/ISI1 ratio: {max_sr['isi_ratio_last_first']:.3f}")

    stats = {
        'mean': float(np.mean(all_isis)) if all_isis else np.nan,
        'sd': float(np.std(all_isis, ddof=1)) if len(all_isis) > 1 else np.nan,
        'cv': np.nan,
        'total': len(all_isis),
    }
    if np.isfinite(stats['mean']) and stats['mean'] > 0 and np.isfinite(stats['sd']):
        stats['cv'] = stats['sd'] / stats['mean']
    print("\n  Global ISI statistics:")
    print(f"    Total ISIs: {stats['total']}")
    print(f"    Mean ISI: {_fmt(stats['mean'])} ms")
    print(f"    SD: {_fmt(stats['sd'])} ms")
    print(f"    CV (SD/mean): {_fmt(stats['cv'], '.3f')}")
    return stats



# ------------------------------------------------------------------
# add_first_ap_steady_state_current
# Goal:   first-AP steady-state current: ONE measurement, file-wide annotation
# Inputs: abf, all_sweeps_results, context_ms=1000.0, filename/path, save_trace=True
# Output: steady-state current in nA (NaN if not measurable)
# ------------------------------------------------------------------

def add_first_ap_steady_state_current(abf: pyabf.ABF,
                                      all_sweeps_results: List[Dict[str, Any]],
                                      context_ms: float = 1000.0,
                                      filename: Optional[str] = None,
                                      path: Optional[str] = None,
                                      save_trace: bool = True) -> float:
    """
    First-AP sweep annotation: ONE measurement, file-wide annotation.
      1. Measure |mean current| (nA) in the steady-state window of ONLY the sweep
         containing the first AP of the file.
      2. Copy that value into EVERY sweep dict, so EVERY AP row of the exported
         CSV carries it (it now behaves like a file-level constant).
      3. Save '<file>_1stAP_mean.csv': that sweep's voltage in a +/-context_ms window around the first AP peak, plus the 
         mean of all peak-aligned snippets of the same sweep.
    Returns the steady-state current in nA (NaN if not measurable).
    """
    filename = filename or FILENAME
    path = path or PATH

    first = next((sr for sr in all_sweeps_results if sr.get('ap_data')), None)
    if first is None:
        print("  No APs in file - steady-state current not measured")
        return float('nan')

    sn = first['sweep_number']
    aps = sorted(first['ap_data'], key=lambda a: a['peak_time'])
    peak_t = float(aps[0]['peak_time'])

    time, voltage = first.get('time'), first.get('voltage')
    if time is None or voltage is None:
        time, voltage = _read_sweep(abf, sn)
    dt = float(np.median(np.diff(time)))

    # --- 1. steady-state current, measured on THIS sweep only --------------
    steady = np.nan
    current = None
    if CURRENT_CHANNEL is None:
        print("  CURRENT_CHANNEL is None - steady-state current not measured")
    else:
        try:
            t_i, current = _read_sweep(abf, sn, CURRENT_CHANNEL)
            s0 = (STEADY_STATE_START_MS if STEADY_STATE_START_MS is not None
                  else t_i[-1] - 0.2 * (t_i[-1] - t_i[0]))
            s1 = STEADY_STATE_END_MS if STEADY_STATE_END_MS is not None else t_i[-1]
            m = (t_i >= s0) & (t_i <= s1)
            if np.any(m):
                steady = abs(float(np.mean(current[m])))
                print(f"  First AP in sweep {sn} @ {_fmt(peak_t)} ms; "
                      f"steady-state current: {_fmt(steady)} nA")
            else:
                print(f"  WARNING: empty steady-state window in sweep {sn}")
        except Exception as e:
            print(f"  Could not calculate steady-state current: {e}")
            current = None

    # --- 2. propagate to every sweep -> every AP row of the CSV ------------
    for sr in all_sweeps_results:
        sr['steady_state_current_nA'] = steady

    # --- 3. +/-context_ms trace around the first AP peak -------------------
    if save_trace:
        pk = int(np.argmin(np.abs(time - peak_t)))
        half = int(round(context_ms / dt))
        a, b = pk - half, pk + half + 1
        a_c, b_c = max(0, a), min(len(time), b)
        n_pts = b_c - a_c
        if n_pts < 2:
            print("  WARNING: trace window too short - 1stAP CSV not saved")
        else:
            t_rel = time[a_c:b_c] - peak_t          # time relative to the peak
            v_seg = voltage[a_c:b_c]
            if a < 0 or b > len(time):
                print(f"  NOTE: +/-{context_ms:.0f} ms window clipped by sweep edges "
                      f"({t_rel[0]:.0f} ... {t_rel[-1]:.0f} ms)")

            # mean of all peak-aligned snippets of THIS sweep (equal length only)
            segs = [v_seg]
            cols = [('time_ms', t_rel), ('mean_voltage_mV', v_seg)]
            os.makedirs(path, exist_ok=True)
            out = os.path.join(path, os.path.splitext(filename)[0] + "_1stAP.csv")
            with open(out, 'w', newline='', encoding='utf-8') as f:
                w = csv.writer(f)
                w.writerow([h for h, _ in cols])
                for row in zip(*(arr for _, arr in cols)):
                    w.writerow([csv_value(x) for x in row])
            print(f"  Saved: {out} ({n_pts} points, {len(segs)} AP, sweep {sn})")

    return float(steady)

# ============================================================
# SECTION 6: REPORTING & CSV EXPORT
# ============================================================

# ------------------------------------------------------------------
# print_summary
# Goal:   file-level console summary: counts, pooled ISI stats, mean +/- SD
# Inputs: all_sweeps_results, abf, global_isi_stats
# Output: None (prints)
# ------------------------------------------------------------------

def print_summary(all_sweeps_results, abf, global_isi_stats) -> None:
    """File-level console summary: counts, pooled ISI stats, mean +/- SD of
    selected AP parameters (with n)."""
    print(f"\n{'=' * 70}\nSUMMARY ACROSS ALL SWEEPS\n{'=' * 70}")
    total_aps = sum(s['num_aps'] for s in all_sweeps_results)
    print(f"Total sweeps in file: {len(abf.sweepList)}")
    print(f"Sweeps successfully analyzed: {len(all_sweeps_results)}")
    print(f"Sweeps with APs: {sum(1 for s in all_sweeps_results if s['num_aps'] > 0)}")
    print(f"Total APs detected: {total_aps}")

    print("\n--- Interspike Interval (ISI) Statistics ---")
    if global_isi_stats['total'] > 0:
        print(f"Total ISIs: {global_isi_stats['total']}")
        print(f"ISI mean: {_fmt(global_isi_stats['mean'])} ms")
        print(f"ISI SD  : {_fmt(global_isi_stats['sd'])} ms")
        print(f"ISI CV  : {_fmt(global_isi_stats['cv'], '.3f')}")
    else:
        print("No valid ISIs available")

    all_aps = [ap for s in all_sweeps_results for ap in s['ap_data']]
    if not all_aps:
        return

    def _collect(key):
        return [ap[key] for ap in all_aps
                if ap.get(key) is not None and np.isfinite(ap[key])]

    print("\n--- AP Parameters (mean +/- std) ---")
    for key, label, unit in [
        ('amplitude', 'AP amplitude', 'mV'),
        ('half_width', 'AP half-width', 'ms'),
        ('ahp_amplitude', 'AHP amplitude', 'mV'),
        ('ahp_latency', 'AHP latency', 'ms'),
        ('ahp_duration', 'AHP duration', 'ms'),
        ('local_baseline', 'Local baseline', 'mV'),
        ('baseline_to_baseline_area', 'Baseline-to-baseline area', 'mV*ms'),
        ('ahp_area', 'AHP area', 'mV*ms'),
    ]:
        vals = _collect(key)
        if vals:
            print(f"{label}: {np.mean(vals):.2f} +/- {np.std(vals):.2f} {unit} (n={len(vals)})")


# ---- CSV layout: SINGLE SOURCE OF TRUTH ----------------------------------
# Each entry = (CSV header, key in the source dict). Header and value are
# paired here, so the column count can never drift apart (this was the cause
# of the unnamed extra "Column1" in Excel). Delete a line to drop a column,
# or list its header in CSV_DROP_COLUMNS below.

PASSIVE_COLUMNS = [
    ('passive_tau_ms', 'tau_ms'), ('passive_rin_MOhm', 'rin_MOhm'),
    ('passive_cm_nF', 'cm_nF'), ('passive_A_mV', 'A_mV'), ('passive_C_mV', 'C_mV'),
    ('passive_dv_mV', 'dv_mV'), ('passive_di_nA', 'di_nA'),
    ('passive_v_baseline_mV', 'v_baseline_mV'), ('passive_v_steady_mV', 'v_steady_mV'),
    ('passive_i_baseline_nA', 'i_baseline_nA'), ('passive_i_steady_nA', 'i_steady_nA'),
]

AP_COLUMNS = [
    ('peak_time_ms', 'peak_time'), ('peak_voltage_mV', 'peak_voltage'),
    ('threshold_time_ms', 'threshold_time'), ('threshold_voltage_mV', 'threshold_voltage'),
    ('threshold20_time_ms', 'threshold20_time'), ('threshold20_voltage_mV', 'threshold20_voltage'),
    ('resting_baseline_mV', 'resting_baseline'), ('local_baseline_mV', 'local_baseline'),
    ('amplitude_mV', 'amplitude'), ('half_width_ms', 'half_width'),
    ('half_amplitude_voltage_mV', 'half_amplitude_voltage'), 
    ('width_20_ms', 'width_20'), ('rise_time_ms', 'rise_time'), ('fall_time_ms', 'fall_time'),
    ('area_under_ap_mV_ms', 'area_under_ap'),
    ('baseline_to_baseline_area_mV_ms', 'baseline_to_baseline_area'),
    ('max_dvdt_mV_per_ms', 'max_dvdt'), ('min_dvdt_mV_per_ms', 'min_dvdt'),
    ('rise_tau_10_90_ms', 'rise_tau_10_90'), ('rise_tau_20_80_ms', 'rise_tau_20_80'),
    ('rise_tau_50_90_ms', 'rise_tau_50_90'),
    ('decay_tau_90_50_ms', 'decay_tau_90_50'), ('decay_tau_90_10_ms', 'decay_tau_90_10'),
    ('time_to_half_rise_ms', 'time_to_half_rise'),
    ('time_to_max_rise_ms', 'time_to_max_rise_slope'),
    ('time_to_max_decay_ms', 'time_to_max_decay_slope'),
    ('ahp_found', 'ahp_found'),
    ('ahp_min_voltage_mV', 'ahp_min_voltage'), ('ahp_min_time_ms', 'ahp_min_time'),
    ('ahp_amplitude_mV', 'ahp_amplitude'),
    ('peak_to_ahp_amplitude_mV', 'peak_to_ahp_amplitude'),
    ('ahp_latency_ms', 'ahp_latency'),
    ('threshold_to_ahp_latency_ms', 'threshold_to_ahp_latency'),
    ('APD20_ms_peak_to_ahp_min', 'apd20'),
    ('APD50_ms_peak_to_ahp_min', 'apd50'),
    ('APD90_ms_peak_to_ahp_min', 'apd90'),
    ('ahp_duration_ms', 'ahp_duration'), ('ahp_return_time_ms', 'ahp_return_time'),
    ('total_ap_duration_ms', 'total_ap_duration'), ('ahp_area_mV_ms', 'ahp_area'),
    ('ahp_recovery_speed_mV_per_ms', 'ahp_recovery_speed'),
    ('ahp_max_recovery_dvdt_mV_per_ms', 'ahp_max_recovery_dvdt'),
    ('ahp_recovery_tau_ms', 'ahp_recovery_tau'),
]

SWEEP_COLUMNS = [
    ('sweep_isi_mean_ms', 'isi_mean'), ('sweep_isi_cv', 'isi_cv'),
    ('amp_ratio_2_1', 'amp_ratio_2_1'), ('amp_ratio_last_first', 'amp_ratio_last_first'),
    ('isi_ratio_23_12', 'isi_ratio_23_12'), ('isi_ratio_last_first', 'isi_ratio_last_first'),
    ('accommodation_sweep', 'accommodation_sweep'),
    # written ONCE; only the first-AP sweep has a value, other rows stay blank
    ('steady_state_current_nA', 'steady_state_current_nA'),
]

CSV_DROP_COLUMNS = set()   # e.g. {'path', 'filename'} to omit columns entirely



# ------------------------------------------------------------------
# save_results_to_csv
# Goal:   master table: one CSV row per AP (NaN/inf -> empty cells)
# Inputs: abf, all_sweeps_results, filename/path
# Output: path of '<file>_results.csv'
# ------------------------------------------------------------------

def save_results_to_csv(all_sweeps_results, filename, path,
                        global_isi_stats, passive_props=None) -> str:
    """Master table: ONE ROW PER AP. NaN/inf -> empty cells; proper quoting."""
    passive_props = passive_props or {}
    total_aps = sum(len(s.get('ap_data', [])) for s in all_sweeps_results)

    def _fields(sr, ap):
        """(header, value) pairs - the ONLY place the CSV layout is defined."""
        return [
            ('filename', filename),
            ('total_aps_in_file', total_aps),
            ('cell_id', CELL_ID or ''),
            ('condition', CONDITION or ''),
            ('dvdt_threshold_mV_per_ms', DVDT_THRESHOLD),
            ('voltage_channel', VOLTAGE_CHANNEL),
            ('current_channel', CURRENT_CHANNEL if CURRENT_CHANNEL is not None else ''),
            ('path', path),
            *[(h, passive_props.get(k)) for h, k in PASSIVE_COLUMNS],
            ('sweep_number', sr.get('sweep_number')),
            ('num_aps_in_sweep', len(sr.get('ap_data', []))),
            ('ap_number', ap.get('ap_number')),
            ('isi_ms', ap.get('isi_ms')),
            *[(h, ap.get(k)) for h, k in AP_COLUMNS],
            *[(h, sr.get(k)) for h, k in SWEEP_COLUMNS],
            ('global_isi_mean_ms', global_isi_stats.get('mean')),
            ('global_isi_sd_ms', global_isi_stats.get('sd')),
            ('global_isi_cv', global_isi_stats.get('cv')),
            ('total_isis', global_isi_stats.get('total')),
        ]

    def _visible(sr, ap):
        return [(h, v) for h, v in _fields(sr, ap) if h not in CSV_DROP_COLUMNS]

    os.makedirs(path, exist_ok=True)
    csv_path = os.path.join(path, os.path.splitext(filename)[0] + "_AP_results.csv")
    headers = [h for h, _ in _visible({}, {})]
    n_rows = 0
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(headers)                     # header, exactly once
        for sr in all_sweeps_results:
            for ap in sr.get('ap_data', []):
                writer.writerow([csv_value(v) for _, v in _visible(sr, ap)])
                n_rows += 1
    print(f"  Saved CSV: {csv_path} ({n_rows} rows, {len(headers)} columns)")
    print(f"    Total APs across all sweeps: {total_aps}")
    return csv_path


# ============================================================
# SECTION 7: PASSIVE MEMBRANE PROPERTIES
# ============================================================

# ------------------------------------------------------------------
# calculate_tau
# Goal:   bounded single-exponential fit of the relaxation phase
# Inputs: time, voltage + fit options (tau bounds 0.001..10000 ms)
# Output: fit result dict incl. tau
# ------------------------------------------------------------------

def calculate_tau(time, voltage, fit_start_idx, fit_end_idx,
                  plot=True, debug=False) -> Dict[str, Any]:
    """Bounded single-exponential fit (tau 0.001...10000 ms), time shifted to
    zero, data-driven initial guesses; flags fit unreliable if tau hits the
    upper bound; optionally plots data + fit."""
    time = np.asarray(time, dtype=float)
    voltage = np.asarray(voltage, dtype=float)
    t_fit = time[fit_start_idx:fit_end_idx]
    v_fit = voltage[fit_start_idx:fit_end_idx]
    fail = {'tau': np.nan, 'A': np.nan, 'C': np.nan, 'tau_err': np.nan,
            't_fit': t_fit, 'v_fit': v_fit, 'fit_reliable': False}
    if len(t_fit) < 3:
        if debug:
            print(f"    [calculate_tau] Too few samples: {len(t_fit)}")
        return fail

    t_shift = t_fit - t_fit[0]
    A0 = v_fit[0] - v_fit[-1]
    tau0 = max((t_shift[-1] - t_shift[0]) / 3.0, 1.0)
    C0 = v_fit[-1]
    bounds = ([-np.inf, 0.001, -np.inf], [np.inf, 10000.0, np.inf])
    try:
        popt, pcov = curve_fit(exponential_decay, t_shift, v_fit,
                               p0=[A0, tau0, C0], bounds=bounds, maxfev=20000)
        A, tau, C = popt
        tau_err = float(np.sqrt(np.diag(pcov))[1])
        reliable = tau < 9999.0
        if debug:
            print(f"    [calculate_tau] A={A:.2f}, tau={tau:.2f}, C={C:.2f}, err={tau_err:.2f}")
            if not reliable:
                print("    [calculate_tau] WARNING: tau hit upper bound")
        if plot:
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.plot(t_fit, v_fit, 'k.-', label='Raw Data')
            ax.plot(t_fit, exponential_decay(t_shift, *popt), 'r--', lw=2,
                    label=f'Fit: tau = {tau:.2f} ms')
            ax.set_xlabel('Time (ms)')
            ax.set_ylabel('Voltage (mV)')
            ax.set_title(f'Exponential Fit (tau = {tau:.2f} ms)')
            ax.legend()
            ax.grid(alpha=0.3)
            fig.tight_layout()
            _finalize_figure(fig)
        return {'tau': float(tau), 'A': float(A), 'C': float(C),
                'tau_err': tau_err, 't_fit': t_fit, 'v_fit': v_fit,
                'fit_reliable': reliable}
    except (RuntimeError, ValueError) as e:
        if debug:
            print(f"    [calculate_tau] Fitting failed: {e}")
        return fail


# ------------------------------------------------------------------
# calculate_passive_membrane_properties
# Goal:   passive membrane properties from a hyperpolarising current step
# Inputs: abf, sweep_number=PASSIVE_SWEEP_NUMBER (+ options)
# Output: dict with Rin, Cm, tau and fit diagnostics
# ------------------------------------------------------------------

def calculate_passive_membrane_properties(
        abf, sweep_number=_UNSET, voltage_channel=_UNSET, current_channel=_UNSET,
        baseline_start_ms=_UNSET, baseline_end_ms=_UNSET,
        steady_state_start_ms=_UNSET, steady_state_end_ms=_UNSET,
        tau_fit_start_ms=_UNSET, tau_fit_end_ms=_UNSET,
        plot=True, debug=False) -> Dict[str, float]:
    """
    From a hyperpolarizing current step: dV and dI between baseline and
    steady-state windows -> Rin = |dV/dI| (MOhm); tau from exp fit (ms);
    Cm = tau/Rin (nF). None windows are auto-derived from sweep duration.
    """

    # resolve user constants at CALL time (None keeps its auto/skip meaning)
    if sweep_number is _UNSET:        sweep_number = PASSIVE_SWEEP_NUMBER
    if voltage_channel is _UNSET:     voltage_channel = VOLTAGE_CHANNEL
    if current_channel is _UNSET:     current_channel = CURRENT_CHANNEL
    if baseline_start_ms is _UNSET:   baseline_start_ms = BASELINE_START_MS
    if baseline_end_ms is _UNSET:     baseline_end_ms = BASELINE_END_MS
    if steady_state_start_ms is _UNSET: steady_state_start_ms = STEADY_STATE_START_MS
    if steady_state_end_ms is _UNSET:   steady_state_end_ms = STEADY_STATE_END_MS
    if tau_fit_start_ms is _UNSET:    tau_fit_start_ms = TAU_FIT_START_MS
    if tau_fit_end_ms is _UNSET:      tau_fit_end_ms = TAU_FIT_END_MS

    keys = ('tau_ms', 'rin_MOhm', 'cm_nF', 'A_mV', 'C_mV', 'dv_mV', 'di_nA',
            'v_baseline_mV', 'v_steady_mV', 'i_baseline_nA', 'i_steady_nA')
    nan_result = {k: np.nan for k in keys}
    if current_channel is None:
        print("  CURRENT_CHANNEL is None - skipping passive property calculation")
        return nan_result

    time, voltage = _read_sweep(abf, sweep_number, voltage_channel)
    _, current = _read_sweep(abf, sweep_number, current_channel)

    # Resolve windows (None -> auto)
    duration = time[-1] - time[0]
    b0 = time[0] if baseline_start_ms is None else baseline_start_ms
    b1 = time[0] + 0.1 * duration if baseline_end_ms is None else baseline_end_ms
    s0 = time[-1] - 0.2 * duration if steady_state_start_ms is None else steady_state_start_ms
    s1 = time[-1] if steady_state_end_ms is None else steady_state_end_ms
    f0 = b1 if tau_fit_start_ms is None else tau_fit_start_ms
    f1 = s0 if tau_fit_end_ms is None else tau_fit_end_ms

    bm = (time >= b0) & (time <= b1)
    sm = (time >= s0) & (time <= s1)
    if not np.any(bm) or not np.any(sm):
        print("  WARNING: empty baseline/steady-state window - check the time constants")
        return nan_result

    v_baseline, i_baseline = float(np.mean(voltage[bm])), float(np.mean(current[bm]))
    v_steady, i_steady = float(np.mean(voltage[sm])), float(np.mean(current[sm]))
    dv, di = v_steady - v_baseline, i_steady - i_baseline
    rin = abs(dv / di) if abs(di) > 0.001 else np.nan   # mV/nA = MOhm

    i0 = int(np.argmin(np.abs(time - f0)))
    i1 = int(np.argmin(np.abs(time - f1)))
    tau_res = calculate_tau(time, voltage, i0, i1, plot=plot, debug=debug)
    tau, A, C = tau_res['tau'], tau_res['A'], tau_res['C']
    cm = tau / rin if np.isfinite(rin) and np.isfinite(tau) and rin > 0 else np.nan  # ms/MOhm = nF

    if debug:
        print(f"\n  Passive sweep {sweep_number}: dV={dv:.2f} mV, dI={di:.3f} nA")
    print("\n" + "=" * 70)
    print("PASSIVE MEMBRANE PROPERTIES SUMMARY")
    print("=" * 70)
    print(f"  Tau (tau):             {_fmt(tau)} ms")
    print(f"  Input Resistance:      {_fmt(rin)} MOhm")
    print(f"  Membrane Capacitance:  {_fmt(cm, '.4f')} nF")
    print(f"  A (amplitude):         {_fmt(A)} mV")
    print(f"  C (offset):            {_fmt(C)} mV")
    print(f"  dV:                    {_fmt(dv)} mV")
    print(f"  dI:                    {_fmt(di)} nA")
    print(f"  Sweep used:            {sweep_number}")
    print(f"  Baseline window:       {b0:.0f} - {b1:.0f} ms")
    print(f"  Steady-state window:   {s0:.0f} - {s1:.0f} ms")
    print(f"  Tau fit window:        {f0:.0f} - {f1:.0f} ms")
    print("=" * 70)
    return {'tau_ms': tau, 'rin_MOhm': rin, 'cm_nF': cm, 'A_mV': A, 'C_mV': C,
            'dv_mV': dv, 'di_nA': di, 'v_baseline_mV': v_baseline,
            'v_steady_mV': v_steady, 'i_baseline_nA': i_baseline,
            'i_steady_nA': i_steady}


# ============================================================
#CSV export
_TIME_NAMES = ("time", "time_s", "time(s)", "time (s)", "t", "x", "sweepx", "sec")
_VALUE_NAMES = ("value", "signal", "y", "current", "voltage")

def _to_float(cell, decimal="."):
    s = cell.strip()
    if not s:
        return np.nan
    if decimal != ".":
        s = s.replace(" ", "").replace("\u00a0", "").replace(decimal, ".")
    try:
        return float(s)
    except ValueError:
        return np.nan


def _detect_sep(sample, decimal="."):
    # with decimal comma the delimiter can only be ';' or tab
    candidates = ",;\t" if decimal == "." else ";\t"
    lines = sample.splitlines()
    first = lines[0] if lines else ""
    counts = {d: first.count(d) for d in candidates}
    best = max(counts, key=counts.get)
    if counts[best] > 0:
        return best
    try:
        return csv.Sniffer().sniff(sample, delimiters=candidates).delimiter
    except csv.Error:
        return ","


def _read_table(path, sep=None, decimal=".", has_header=None, encoding="utf-8-sig"):
    """Return (column_names, 2D float array). Text cells -> NaN, ragged rows padded."""
    with open(path, "r", newline="", encoding=encoding) as fh:
        sample = fh.read(8192)
        fh.seek(0)
        delimiter = sep or _detect_sep(sample, decimal)
        rows = [r for r in csv.reader(fh, delimiter=delimiter)
                if r and any(c.strip() for c in r)
                and not r[0].lstrip().startswith(("#", "%"))]
    if not rows:
        raise ValueError(f"Empty CSV: {path}")

    if has_header is None:                       # header = row with non-numeric cells
        cells = [c for c in rows[0] if c.strip()]
        has_header = bool(cells) and any(np.isnan(_to_float(c, decimal)) for c in cells)

    if has_header:
        names, body = [c.strip() for c in rows[0]], rows[1:]
    else:
        names, body = [f"col{i}" for i in range(len(rows[0]))], rows
    if not body:
        raise ValueError(f"No data rows in {path}")

    width = max([len(r) for r in body] + [len(names)])
    names += [f"col{i}" for i in range(len(names), width)]
    data = np.full((len(body), width), np.nan, dtype=float)
    for i, r in enumerate(body):
        data[i, :len(r)] = [_to_float(c, decimal) for c in r]
    return names, data


class CsvABF:
    """
    Drop-in replacement for pyabf.ABF backed by a CSV table (numpy + stdlib only).

    API: abfID, abfFilePath, sweepCount, sweepList, sweepPointCount, sweepNumber,
         dataRate, dataSecPerPoint, dataPointCount, sweepUnitsX/Y/C,
         adcNames, adcUnits, dacNames, setSweep(n), sweepX, sweepY, sweepC,
         sweepLabelX/Y/C
    """

    def __init__(self, csv_path, sample_rate_hz=None, units_y="mV",
                 sep=None, decimal=".", time_column=None,
                 has_header=None, encoding="utf-8-sig"):
        self.abfFilePath = csv_path
        self.abfID = os.path.splitext(os.path.basename(csv_path))[0]

        names, data = _read_table(csv_path, sep, decimal, has_header, encoding)
        lower = [n.lower() for n in names]

        # keep columns that are mostly numeric (drops text/comment columns)
        numeric = np.flatnonzero(np.isfinite(data).mean(axis=0) > 0.5)
        if numeric.size == 0:
            raise ValueError(f"No numeric columns found in {csv_path}")

        def col_index(spec):
            if isinstance(spec, int):
                return spec
            key = str(spec).strip().lower()
            if key not in lower:
                raise ValueError(f"Column '{spec}' not found; have {names}")
            return lower.index(key)

        # ---------- long / tidy format:  time | sweep | value ----------
        if "sweep" in lower:
            si = lower.index("sweep")
            ti = (col_index(time_column) if time_column is not None
                  else next((lower.index(n) for n in _TIME_NAMES if n in lower), 0))
            vi = next((lower.index(n) for n in _VALUE_NAMES if n in lower),
                      int(numeric[-1]))
            t, s, v = data[:, ti], data[:, si], data[:, vi]
            ok = np.isfinite(t) & np.isfinite(s) & np.isfinite(v)
            ut, t_inv = np.unique(t[ok], return_inverse=True)
            us, s_inv = np.unique(s[ok], return_inverse=True)
            grid = np.full((ut.size, us.size), np.nan)
            grid[t_inv, s_inv] = v[ok]
            time, sweeps = ut, grid.T                     # [sweep, point]
            self._colnames = [f"sweep{int(u)}" for u in us]

        # ---------- wide format:  time | sweep0 | sweep1 | ... ----------
        else:
            ti = (col_index(time_column) if time_column is not None
                  else next((lower.index(n) for n in _TIME_NAMES if n in lower), None))
            sig = [int(i) for i in numeric if i != ti]
            if not sig:
                raise ValueError("No signal columns left besides the time column")
            sweeps = data[:, sig].T
            time = data[:, ti] if ti is not None else None
            self._colnames = [names[i] for i in sig]

        self._sweeps = np.atleast_2d(np.asarray(sweeps, dtype=float))
        self.sweepCount, self.sweepPointCount = self._sweeps.shape
        self.sweepList = list(range(self.sweepCount))
        self.dataPointCount = self._sweeps.size

        if time is None:                                  # no time column -> build it
            if sample_rate_hz is None:
                raise ValueError("CSV has no time column: pass sample_rate_hz=...")
            self.dataRate = int(sample_rate_hz)
            time = np.arange(self.sweepPointCount) / float(self.dataRate)
        else:
            time = np.asarray(time, dtype=float)
            if time.size != self.sweepPointCount:
                raise ValueError("Time column length does not match the data")
            dt = np.median(np.diff(time))
            if not np.isfinite(dt) or dt <= 0:
                raise ValueError("Time column must be strictly increasing")
            self.dataRate = int(round(1.0 / dt))

        self._time = time
        self.dataSecPerPoint = 1.0 / self.dataRate
        self.sweepUnitsX, self.sweepUnitsY, self.sweepUnitsC = "s", units_y, units_y
        self.adcNames = list(self._colnames)
        self.adcUnits = [units_y] * self.sweepCount
        self.dacNames = ["command"]
        self.setSweep(0)

    def setSweep(self, sweepNumber, channel=0, absoluteTime=False):
        self.sweepNumber = int(sweepNumber)
        self.sweepY = self._sweeps[self.sweepNumber]
        self.sweepX = self._time.copy()
        self.sweepC = np.zeros_like(self.sweepY)          # no command waveform in CSV
        self.sweepLabelX = f"time ({self.sweepUnitsX})"
        self.sweepLabelY = f"signal ({self.sweepUnitsY})"
        self.sweepLabelC = "command"

    def __repr__(self):
        return (f"CsvABF('{self.abfID}', sweeps={self.sweepCount}, "
                f"points={self.sweepPointCount}, rate={self.dataRate} Hz)")


def load_recording(path, **csv_kwargs):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".csv":
        return CsvABF(path, **csv_kwargs)
    if ext == ".abf":
        return pyabf.ABF(path)
    raise ValueError(f"Unsupported file type: {ext}")

# ============================================================
# SECTION 8: MAIN PIPELINE
# ============================================================

# ------------------------------------------------------------------
# main
# Goal:   entry point: load recording (ABF or CSV) -> process sweeps -> ISI/accommodation -> figures -> CSV
# Inputs: none (uses module constants)
# Output: None (side effects: console, figures, CSV)
# ------------------------------------------------------------------

def main() -> None:
    """Entry point: load recording (ABF or CSV) -> process sweeps ->
    ISI/accommodation -> figures -> passive properties -> summary -> CSV.
    """
    os.makedirs(PATH, exist_ok=True)
    print(f"Loading CSV recording: {FILENAME}")
    abf = load_recording(os.path.join(PATH, FILENAME))
    
    os.makedirs(PATH, exist_ok=True)
    print(f"Loading ABF file: {FILENAME}")
    abf = pyabf.ABF(os.path.join(PATH, FILENAME))


    print(f"\n{'=' * 70}\nSTEP 1: Processing all sweeps\n{'=' * 70}")
    all_sweeps_results = process_all_sweeps(abf)
    print(f"  Total APs detected: {sum(s['num_aps'] for s in all_sweeps_results)}")

    print(f"\n{'=' * 70}\nSTEP 2: Accommodation & ISI analysis\n{'=' * 70}")
    global_isi_stats = calculate_accommodation_and_isi(all_sweeps_results)
    add_first_ap_steady_state_current(abf, all_sweeps_results)
    print(f"\n{'=' * 70}\nSTEP 3: All sweeps with AP peaks\n{'=' * 70}")
    visualize_all_sweeps_with_peaks(all_sweeps_results)

    print(f"\n{'=' * 70}\nSTEP 4: Summary plot\n{'=' * 70}")
    visualize_all_aps_summary(all_sweeps_results, save_plots=True,
                              filename=FILENAME, path=PATH)

    print(f"\n{'=' * 70}\nSTEP 5: Mean AP overlaid\n{'=' * 70}")
    visualize_mean_ap_overlaid(all_sweeps_results)

    print(f"\n{'=' * 70}\nSTEP 6: Passive membrane properties\n{'=' * 70}")
    passive_props = calculate_passive_membrane_properties(abf, plot=True, debug=DEBUG)

    print(f"\n{'=' * 70}\nSTEP 7: Summary\n{'=' * 70}")
    print_summary(all_sweeps_results, abf, global_isi_stats)

    print(f"\n{'=' * 70}\nSTEP 8: Save results to CSV\n{'=' * 70}")
    save_results_to_csv(all_sweeps_results, FILENAME, PATH,
                        global_isi_stats, passive_props)

    print(f"\n{'=' * 70}\nANALYSIS COMPLETE\n{'=' * 70}")


if __name__ == "__main__":
    main()

####

