"""Numerical kernels of the ExtrasFrame methods, as wandas AudioOperations.

Each operation works on the ``(channels, samples)`` array that wandas passes to ``_process``. It
does not build Frames or touch Frame metadata; that is the job of the ExtrasFrame method.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from wandas.processing.base import AudioOperation, ChannelIndependentAudioOperation, precision_real_dtype
from wandas.utils.types import NDArrayReal


def validate_rpm_params(pulses_per_rev: Any, threshold: Any) -> None:
    """Reject arguments that the tachometer kernel cannot use."""
    if isinstance(pulses_per_rev, bool) or not isinstance(pulses_per_rev, (int, np.integer)) or pulses_per_rev < 1:
        raise ValueError(f"pulses_per_rev must be a positive integer, got {pulses_per_rev!r}")
    if threshold is not None and (isinstance(threshold, bool) or not isinstance(threshold, (int, float))):
        raise ValueError(f"threshold must be a number or None, got {threshold!r}")


HYSTERESIS = 0.1
"""Half width of the band around the threshold that a pulse must cross, as a share of the peak-to-peak value."""


def rising_edge_times(x: np.ndarray, fs: float, threshold: float | None = None) -> np.ndarray:
    """Times [s] of the rising edges of a pulse train, refined by linear interpolation.

    An edge counts once the signal has gone from below to above a band around the threshold, so
    noise on a slow edge does not add pulses. Its time is the last crossing of the threshold
    itself on the way up. The band is never wider than halfway to the smallest and largest value,
    so a threshold close to either still finds the pulses.
    """
    low, high = float(np.min(x)), float(np.max(x))
    thr = 0.5 * (high + low) if threshold is None else threshold
    band = HYSTERESIS * (high - low)
    # 1 above the band, -1 below it, 0 inside. The start counts as below, so that its first pulse is kept.
    side = np.where(
        x > thr + min(band, 0.5 * (high - thr)), 1, np.where(x <= thr - min(band, 0.5 * (thr - low)), -1, 0)
    )
    if x[0] <= thr:
        side[0] = -1
    outside = np.flatnonzero(side)
    risen = outside[1:][np.diff(side[outside]) == 2]
    crossings = np.flatnonzero((x[1:] > thr) & (x[:-1] <= thr)) + 1
    edges = crossings[np.searchsorted(crossings, risen, side="right") - 1]
    if len(edges) < 3:
        raise ValueError("fewer than 3 rising edges in the tachometer signal; check threshold")
    frac = (thr - x[edges - 1]) / (x[edges] - x[edges - 1])
    return (edges - 1 + frac) / fs


MISSING_PULSE_RATIO = 1.5
"""An interval this many times longer than both of its neighbours is taken for a missing pulse."""


def warn_if_pulses_are_missing(edge_times: np.ndarray, longest: float = np.inf) -> None:
    """Warn about gaps in a pulse train; intervals above ``longest`` [s] are not used and not reported."""
    intervals = np.diff(edge_times)
    middle = intervals[1:-1]
    neighbours = np.maximum(intervals[:-2], intervals[2:])
    gaps = np.flatnonzero((middle > MISSING_PULSE_RATIO * neighbours) & (middle <= longest)) + 1
    if len(gaps):
        warnings.warn(
            f"the tachometer seems to miss pulses in {len(gaps)} place(s), the first at {edge_times[gaps[0]]:.4g} s: "
            "the speed reads too low there and the order amplitudes are wrong; set threshold if the pulses differ in "
            "height, or trim the recording to a part without gaps",
            UserWarning,
            stacklevel=2,
        )


MAX_INTERVAL_CHANGE = 0.2
"""Typical relative change between neighbouring pulse intervals above which rpm() warns.

A shaft cannot change its speed this much from pulse to pulse; a vibration, or edges found in noise, does.
The median is compared, so a few missing or extra pulses do not count.
"""


def warn_if_not_pulses(edge_times: np.ndarray) -> None:
    """Warn when the intervals between rising edges are too irregular for a tachometer, or when pulses are missing."""
    intervals = np.diff(edge_times)
    change = float(np.median(np.abs(np.diff(intervals)) / intervals[:-1]))
    if change > MAX_INTERVAL_CHANGE:
        warnings.warn(
            f"the time between rising edges typically changes by {change:.0%} from one pulse to the next, so this "
            "channel does not look like a tachometer and its rpm is probably meaningless; pick the tachometer "
            "channel first, for example frame['tacho'].rpm(), or set threshold if the pulses are noisy",
            UserWarning,
            stacklevel=2,
        )
    else:
        warn_if_pulses_are_missing(edge_times)


class TachoRpm(ChannelIndependentAudioOperation[NDArrayReal, NDArrayReal]):
    """Rotational speed [rpm] from tachometer pulses, interpolated onto the sample times."""

    name = "wandas_extras_tacho_rpm"
    _display = "rpm"
    _keeps_input_precision = True

    def __init__(self, sampling_rate: float, pulses_per_rev: int = 1, threshold: float | None = None) -> None:
        super().__init__(sampling_rate, pulses_per_rev=pulses_per_rev, threshold=threshold)

    def validate_params(self) -> None:
        validate_rpm_params(self._config_value("pulses_per_rev"), self._config_value("threshold"))

    def calculate_output_dtype(self, input_dtype: np.dtype[Any], *input_dtypes: np.dtype[Any]) -> np.dtype[Any]:
        return precision_real_dtype(input_dtype)

    def _process(self, data: NDArrayReal) -> NDArrayReal:
        fs = float(self.sampling_rate)
        ppr = int(self._config_value("pulses_per_rev"))
        threshold = self._config_value("threshold")
        rows = np.atleast_2d(np.asarray(data, dtype=float))
        t_samples = np.arange(rows.shape[-1]) / fs
        out = np.empty_like(rows)
        for i, x in enumerate(rows):
            t = rising_edge_times(x, fs, threshold)
            warn_if_not_pulses(t)
            rpm = 60.0 / (ppr * np.diff(t))
            out[i] = np.interp(t_samples, 0.5 * (t[1:] + t[:-1]), rpm)
        return out.reshape(np.shape(data))


def angle_sample_times(
    tacho: NDArrayReal,
    fs: float,
    pulses_per_rev: int,
    samples_per_rev: int,
    threshold: float | None = None,
    rpm_range: tuple[float, float] | None = None,
) -> NDArrayReal:
    """Times [s] of equally spaced shaft angles, from the rising edges of a tachometer signal.

    The revolution count is ``k / pulses_per_rev`` at the k-th edge and linear between edges. The
    angles run from the first to the last edge in steps of ``1 / samples_per_rev`` revolution. With
    ``rpm_range``, only the angles where the speed is within ``(rpm_lo, rpm_hi)`` are kept.
    """
    t = rising_edge_times(np.asarray(tacho, dtype=float), fs, threshold)
    rev = np.arange(len(t)) / pulses_per_rev
    theta = np.arange(rev[0], rev[-1], 1 / samples_per_rev)
    times = np.interp(theta, rev, t)
    if rpm_range is not None:
        rpm = 60 / np.gradient(times, theta)
        keep = (rpm >= rpm_range[0]) & (rpm <= rpm_range[1])
        if keep.sum() < 2:
            raise ValueError(
                f"rpm_range={tuple(rpm_range)} keeps no angles: the speed runs from {rpm.min():.0f} to "
                f"{rpm.max():.0f} rpm; give (rpm_lo, rpm_hi) inside that span"
            )
        times = times[keep]
    return times


MAX_OVERSAMPLED_LENGTH = 16
"""Largest length of the oversampled angle signal, as a multiple of the time signal's length."""


def angle_oversampling(
    tacho: NDArrayReal,
    fs: float,
    pulses_per_rev: int,
    samples_per_rev: int,
    threshold: float | None = None,
    rpm_range: tuple[float, float] | None = None,
) -> int:
    """Factor that makes ``samples_per_rev * factor`` angle samples at least as dense as the time samples.

    At that density no content of the time signal folds over, so a low-pass in the angle domain can
    remove the orders above ``samples_per_rev / 2`` before keeping every ``factor``-th sample. The
    density is checked at the slowest revolution between two pulses (no slower than ``rpm_lo`` with
    ``rpm_range``). Raises ValueError when the oversampled signal would be more than
    ``MAX_OVERSAMPLED_LENGTH`` times the length of the time signal (a stop or a missing pulse).
    """
    t = rising_edge_times(np.asarray(tacho, dtype=float), fs, threshold)
    seconds_per_rev = float(np.max(np.diff(t))) * pulses_per_rev
    if rpm_range is not None and rpm_range[0] > 0:
        seconds_per_rev = min(seconds_per_rev, 60 / rpm_range[0])
    factor = max(1, int(np.ceil(fs * seconds_per_rev / samples_per_rev)))
    n_fine = (len(t) - 1) / pulses_per_rev * samples_per_rev * factor
    if n_fine > MAX_OVERSAMPLED_LENGTH * len(tacho):
        raise ValueError(
            f"the slowest revolution ({60 / seconds_per_rev:.0f} rpm) would make the anti-alias step "
            f"{n_fine / len(tacho):.0f} times longer than the signal; give rpm_range=(rpm_lo, rpm_hi) "
            "to leave out the slow part, or check the tachometer for missing pulses"
        )
    return factor


class AngleResample(AudioOperation[NDArrayReal, NDArrayReal]):
    """Linear interpolation of each channel at given sample times (angle-domain resampling).

    Drops the tachometer channel, so the channel count changes: a cross-channel AudioOperation.
    """

    name = "wandas_extras_angle_resample"
    _display = "angle"
    _keeps_input_precision = True

    def __init__(self, sampling_rate: float, sample_times: NDArrayReal, drop_channel: int) -> None:
        super().__init__(sampling_rate, sample_times=np.asarray(sample_times, dtype=float), drop_channel=drop_channel)

    def calculate_output_shape(self, input_shape: tuple[int, ...]) -> tuple[int, ...]:
        return (input_shape[0] - 1, len(self._config_value("sample_times")))

    def calculate_output_dtype(self, input_dtype: np.dtype[Any], *input_dtypes: np.dtype[Any]) -> np.dtype[Any]:
        return precision_real_dtype(input_dtype)

    def _process(self, data: NDArrayReal) -> NDArrayReal:
        times = self._config_value("sample_times")
        rows = np.delete(np.atleast_2d(np.asarray(data, dtype=float)), int(self._config_value("drop_channel")), axis=0)
        t_samples = np.arange(rows.shape[-1]) / float(self.sampling_rate)
        return np.vstack([np.interp(times, t_samples, x) for x in rows]).reshape(len(rows), len(times))
