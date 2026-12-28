"""ExtrasFrame: a ChannelFrame with the provisional analyses as methods.

The methods follow the wandas extension guide: the numerical kernel is an ``AudioOperation`` in
``wandas_extras.operations``, the method builds the result Frame lazily with lineage, and
``@recipe_operation`` makes the step replayable from a Recipe built with :func:`recipe_registry`.
When a method moves into wandas, it keeps its name and arguments.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import dask.array as da
import numpy as np
import pandas as pd
from wandas.core.base_frame import BaseFrame
from wandas.core.metadata import ChannelCalibration
from wandas.frames.channel import ChannelFrame
from wandas.frames.spectral import SpectralFrame
from wandas.pipeline import (
    RecipeOperation,
    RecipeRegistry,
    default_recipe_registry,
    recipe_definition,
    recipe_operation,
)
from wandas.processing import ReSampling, Welch

from wandas_extras.operations import (
    AngleResample,
    TachoRpm,
    angle_oversampling,
    angle_sample_times,
    rising_edge_times,
    validate_rpm_params,
    warn_if_pulses_are_missing,
)

if TYPE_CHECKING:
    from typing_extensions import Self

ORDER_PASSBAND = 0.4
"""order_tracks takes orders up to this times samples_per_rev (about 2 % low there, by flattop)."""


def _validate_rpm(params: Mapping[str, Any]) -> None:
    validate_rpm_params(params.get("pulses_per_rev", 1), params.get("threshold"))


def _validate_angle_resample(params: Mapping[str, Any]) -> None:
    validate_rpm_params(params.get("pulses_per_rev", 1), params.get("threshold"))
    spr = params.get("samples_per_rev", 64)
    if isinstance(spr, bool) or not isinstance(spr, int) or spr < 2:
        raise ValueError(f"samples_per_rev must be an integer of at least 2, got {spr!r}")


class ExtrasFrame(ChannelFrame):
    """ChannelFrame with the analyses of wandas-extras.

    Create it like a ChannelFrame (``ExtrasFrame.read_wav(path)``, ``ExtrasFrame.from_numpy(...)``),
    or from a ChannelFrame you already have with :meth:`from_frame`.
    Processing methods return ExtrasFrame again, so the methods stay available along a chain.
    """

    @classmethod
    def from_frame(cls, frame: BaseFrame[Any]) -> Self:
        """Wrap a ChannelFrame, such as the result of ``wandas.load("x.wdf")``, to add these methods.

        Nothing is computed or copied: the samples stay lazy, and the labels, units, calibration,
        metadata, source times and history are those of ``frame``, which is left unchanged.

        A Recipe extracted from the result starts at the source of ``frame``. If it uses methods of
        this package, give it an ExtrasFrame when you apply it.
        """
        if not isinstance(frame, ChannelFrame):
            raise TypeError(f"from_frame needs a wandas ChannelFrame, got {type(frame).__name__}")
        return cls(
            data=frame._data,
            sampling_rate=frame.sampling_rate,
            label=frame.label,
            metadata=frame.metadata,
            channel_metadata=frame.channels.to_list(),
            channel_ids=frame._channel_ids,
            previous=frame.previous,
            source_time_offset=frame.source_time_offset,
            lineage=frame.lineage,
        )

    @recipe_operation("wandas_extras.channel.rpm", validate_params=_validate_rpm)
    def rpm(self, pulses_per_rev: int = 1, threshold: float | None = None) -> ExtrasFrame:
        """Rotational speed from tachometer pulses, as a waveform in rpm.

        The speed between two rising edges is ``60 / (pulses_per_rev * interval)``. It is placed at
        the middle of the interval and linearly interpolated onto the sample times (held constant
        before the first and after the last interval). Edge times are refined by linear
        interpolation between samples. A pulse counts once it has crossed a band of 10 % of the
        peak-to-peak value on both sides of ``threshold``, so noise on a slow edge adds no pulses.

        Every channel is treated as a tachometer, so pick that channel first (``frame["tacho"].rpm()``).
        Computing the result warns when the pulses of a channel are too irregular for a shaft, or
        when single pulses seem to be missing. A
        steady vibration is as regular as a tachometer and gives no warning.

        Args:
            pulses_per_rev: Pulses per revolution.
            threshold: Level of a rising edge in the channel unit. Defaults to the midpoint of each
                channel's minimum and maximum.

        Returns:
            An ExtrasFrame with one rpm channel per tachometer channel, at the same sampling rate.
            ``frame.rpm().data.min()`` and ``.max()`` give the speed range.
        """
        operation = TachoRpm(self.sampling_rate, pulses_per_rev=pulses_per_rev, threshold=threshold)
        channel_metadata = self._metadata_after_analysis()
        for descriptor, channel in zip(channel_metadata, self.channels, strict=True):
            descriptor["label"] = f"rpm({channel.label})"
            descriptor["calibration"] = ChannelCalibration(factor=1.0, unit="rpm")
        return self._apply_operation_instance(
            operation,
            frame_metadata_updates={"channel_metadata": channel_metadata},
        )

    def full_scale_fraction(self, full_scale: float, level: float = 0.999) -> np.ndarray:
        """Share of samples at or above ``level * full_scale`` in magnitude, for each channel.

        A scalar reduction like ``rms``: it computes now, returns a NumPy array of shape
        ``(n_channels,)`` and adds no lineage. Use it with ``peak / full_scale`` to judge clipping.

        Args:
            full_scale: Full-scale value of the recording in the channel unit (for example the
                calibrated value of digital full scale).
            level: Fraction of full scale that counts as "at full scale".
        """
        if full_scale <= 0:
            raise ValueError(f"full_scale must be positive, got {full_scale!r}")
        near = da.absolute(self._float_data) >= level * full_scale
        return np.asarray(near.mean(axis=-1).compute(), dtype=float)

    def amplitude_histogram(self, full_scale: float, bins: int = 50) -> tuple[np.ndarray, np.ndarray]:
        """Histogram of the sample values over ``[-full_scale, full_scale]``, for each channel.

        A scalar reduction like ``rms``: it computes now and adds no lineage. Samples outside the
        range are not counted.

        Returns:
            ``(counts, edges)``: counts of shape ``(n_channels, bins)`` and the ``bins + 1`` edges.
        """
        if full_scale <= 0:
            raise ValueError(f"full_scale must be positive, got {full_scale!r}")
        rows = self._float_data
        counts = [da.histogram(rows[i], bins=bins, range=(-full_scale, full_scale))[0] for i in range(self.n_channels)]
        edges = np.linspace(-full_scale, full_scale, bins + 1)
        return np.asarray(da.stack(counts).compute()), edges

    @recipe_operation("wandas_extras.channel.angle_resample", validate_params=_validate_angle_resample)
    def angle_resample(
        self,
        tacho: int | str = -1,
        pulses_per_rev: int = 1,
        samples_per_rev: int = 64,
        threshold: float | None = None,
        rpm_range: tuple[float, float] | None = None,
    ) -> AngleFrame:
        """Resample the channels at equal shaft angles, using a tachometer channel of this frame.

        Like ``trigger()``, only the tachometer channel is computed to find the pulses; the other
        channels stay lazy. The angles run from the first to the last rising edge in steps of
        ``1 / samples_per_rev`` revolution, and each channel is linearly interpolated at the times
        of those angles. A Recipe records these arguments, so replaying it finds the pulses of its
        own input again. A missing pulse shifts the angles after it and gives a warning.

        Orders above ``samples_per_rev / 2`` are removed, not folded into lower orders: the
        channels are first interpolated at ``samples_per_rev * factor`` angles per revolution, with
        ``factor`` large enough that the angle samples are at least as dense as the time samples
        at the slowest speed, then brought to ``samples_per_rev`` by the wandas ``resampling``
        (a polyphase low-pass). The cut-off is an order, so it follows the speed. Orders just below
        ``samples_per_rev / 2`` are weakened by the transition band of that filter (about 0.95 at
        ``0.44 * samples_per_rev`` and 0.8 at ``0.47 * samples_per_rev``), so give
        ``samples_per_rev`` room above the highest order of interest. The intermediate signal is
        ``factor`` times longer while it is computed.

        Args:
            tacho: Index or label of the tachometer channel. It is left out of the result.
            pulses_per_rev: Pulses per revolution.
            samples_per_rev: Samples per revolution; the highest order is ``samples_per_rev / 2``.
            threshold: Level of a rising edge (see :meth:`rpm`).
            rpm_range: Keep only the angles where the speed is within ``(rpm_lo, rpm_hi)``. The kept
                parts are joined end to end.

        Returns:
            An AngleFrame whose sample axis is revolutions (``sampling_rate`` is samples per
            revolution) with the other channels.
        """
        index, times, factor = self._angle_sample_times(
            tacho, pulses_per_rev, samples_per_rev, threshold, rpm_range, warn_about_gaps=True
        )
        return self._angle_frame(index, times, samples_per_rev, factor)

    def order_tracks(
        self,
        orders: list[float],
        tacho: int | str = -1,
        pulses_per_rev: int = 1,
        samples_per_rev: int = 64,
        revs_per_block: int = 8,
        window: str = "hann",
        threshold: float | None = None,
    ) -> pd.DataFrame:
        """Peak amplitude of the given orders against rotational speed (order tracking).

        The channels are resampled as in :meth:`angle_resample`, then transformed by the wandas
        STFT in blocks of ``revs_per_block`` revolutions with half overlap. Only blocks that lie
        wholly inside the resampled signal are used. For each order the largest bin among the
        nearest bin and its neighbours is taken, so an order between bins is not under-read. Like
        ``find_peaks()``, this computes the data and returns a table, not a Frame. Orders go up to
        ``0.4 * samples_per_rev``; above that the anti-alias filter of :meth:`angle_resample`
        weakens them.

        Returns:
            A long table with columns ``channel`` (label), ``rpm`` (mean speed of the block),
            ``order`` and ``amplitude`` (peak, in the channel unit), one row per channel, block and
            order.
        """
        if len(orders) == 0:
            raise ValueError("orders is empty; give the orders to track, for example [1, 2, 3]")
        top = ORDER_PASSBAND * samples_per_rev
        too_high = [o for o in orders if not 0 <= o <= top]
        if too_high:
            raise ValueError(
                f"orders {too_high} are outside 0 to {ORDER_PASSBAND:g} * samples_per_rev = {top:g}, where the "
                "anti-alias filter of angle_resample keeps the amplitude; raise samples_per_rev to track higher orders"
            )
        angle = self.angle_resample(tacho, pulses_per_rev, samples_per_rev, threshold)
        _, fine_times, factor = self._angle_sample_times(tacho, pulses_per_rev, samples_per_rev, threshold, None)
        times = fine_times[::factor]  # the times of the angles kept in the result
        n_fft = samples_per_rev * revs_per_block
        if n_fft > angle.n_samples:
            raise ValueError(
                f"a block of revs_per_block={revs_per_block} revolutions is longer than the signal, which has "
                f"{angle.n_samples / samples_per_rev:.1f} revolutions between its first and last pulse; "
                "give a smaller revs_per_block or a longer recording"
            )
        spec = angle.stft(n_fft=n_fft, hop_length=n_fft // 2, window=window)
        starts = np.rint(np.asarray(spec.times) * samples_per_rev).astype(int) - n_fft // 2
        full = (starts >= 0) & (starts + n_fft <= angle.n_samples)
        starts = starts[full]
        # The first and last sample of a block are n_fft - 1 steps, (n_fft - 1) / samples_per_rev revolutions, apart.
        rpm = 60 * (n_fft - 1) / samples_per_rev / (times[starts + n_fft - 1] - times[starts])
        amp = np.abs(np.asarray(spec.data)).reshape(angle.n_channels, len(spec.freqs), -1)[..., full]
        bins = [int(np.argmin(np.abs(np.asarray(spec.freqs) - o))) for o in orders]
        rows = []
        for channel, a in zip(angle.channels, amp, strict=True):
            for order, k in zip(orders, bins, strict=True):
                track = np.max(a[max(k - 1, 0) : k + 2], axis=0)
                rows.append(
                    pd.DataFrame({"channel": channel.label, "rpm": rpm, "order": float(order), "amplitude": track})
                )
        return pd.concat(rows, ignore_index=True)

    def _angle_sample_times(
        self,
        tacho: int | str,
        pulses_per_rev: int,
        samples_per_rev: int,
        threshold: float | None,
        rpm_range: tuple[float, float] | None,
        warn_about_gaps: bool = False,
    ) -> tuple[int, np.ndarray, int]:
        """Index of the tachometer channel, the times of the oversampled angles and the oversampling factor.

        Computes the tachometer channel only. The angles are ``1 / (samples_per_rev * factor)``
        revolution apart; every ``factor``-th one is an angle of the result.
        """
        _validate_angle_resample(
            {"pulses_per_rev": pulses_per_rev, "samples_per_rev": samples_per_rev, "threshold": threshold}
        )
        (index,) = self._channel_indices(tacho)
        index %= self.n_channels
        if self.n_channels < 2:
            raise ValueError("angle_resample needs a tachometer channel and at least one other channel")
        tacho_data = np.asarray(self._float_data[index].compute())
        fs = float(self.sampling_rate)
        factor = angle_oversampling(tacho_data, fs, pulses_per_rev, samples_per_rev, threshold, rpm_range)
        if warn_about_gaps:
            slowest = rpm_range[0] if rpm_range is not None else 0
            longest = 60 / (pulses_per_rev * slowest) if slowest > 0 else np.inf
            warn_if_pulses_are_missing(rising_edge_times(tacho_data, fs, threshold), longest)
        times = angle_sample_times(tacho_data, fs, pulses_per_rev, samples_per_rev * factor, threshold, rpm_range)
        return index, times, factor

    def _angle_frame(self, index: int, times: np.ndarray, samples_per_rev: int, factor: int) -> AngleFrame:
        keep = [i for i in range(self.n_channels) if i != index]
        channel_metadata = self._metadata_after_analysis()
        operation = AngleResample(self.sampling_rate, sample_times=times, drop_channel=index)
        fine = self._apply_operation_instance(
            operation,
            output_frame_class=AngleFrame,
            frame_metadata_updates={
                "sampling_rate": float(samples_per_rev * factor),
                "channel_metadata": [channel_metadata[i] for i in keep],
                "channel_ids": [self._channel_ids[i] for i in keep],
                "source_time_offset": 0.0,
            },
        )
        if factor == 1:
            return fine
        # The wandas polyphase resampling low-passes at samples_per_rev / 2 orders and keeps every factor-th angle.
        return fine._apply_operation_instance(
            ReSampling(fine.sampling_rate, target_sr=float(samples_per_rev)),
            output_frame_class=AngleFrame,
            frame_metadata_updates={
                "sampling_rate": float(samples_per_rev),
                "channel_metadata": fine._metadata_after_analysis(),
            },
        )


class AngleFrame(ExtrasFrame):
    """Channels sampled at equal shaft angles, from :meth:`ExtrasFrame.angle_resample`.

    ``sampling_rate`` is samples per revolution, so ``time`` counts revolutions from the start of
    the resampled signal, and every ChannelFrame method works per revolution instead of per
    second. A spectrum of this frame is over orders: ``fft()`` and ``welch()`` return an
    OrderSpectralFrame.
    """

    @property
    def revolutions(self) -> np.ndarray:
        """Revolutions of each sample from the start of the resampled signal (same as ``time``)."""
        return self.time

    def plot(self, *args: Any, xlabel: str | None = None, **kwargs: Any) -> Any:
        """Plot like ChannelFrame, with revolutions on the x-axis."""
        return super().plot(*args, xlabel=xlabel or "Revolutions [rev]", **kwargs)

    # fft() and welch() build their Frame in these two methods, also when a Recipe replays them.
    def _fft_with_operation(self, operation: Any, *, n_fft: int, win_length: int) -> OrderSpectralFrame:
        return OrderSpectralFrame._from_spectrum(
            super()._fft_with_operation(operation, n_fft=n_fft, win_length=win_length)
        )

    def _welch_with_operation(self, operation: Any) -> OrderSpectralFrame:
        return OrderSpectralFrame._from_spectrum(super()._welch_with_operation(operation))

    @recipe_operation("wandas_extras.angle.order_spectrum")
    def order_spectrum(self, revs_per_block: int = 16, window: str = "hann") -> OrderSpectralFrame:
        """Welch-averaged order spectrum (peak amplitude, like ``welch()``).

        Blocks of ``revs_per_block`` revolutions overlap by half. The order resolution is
        ``1 / revs_per_block``.
        """
        n_fft = int(self.sampling_rate) * revs_per_block
        operation = Welch(self.sampling_rate, n_fft=n_fft, hop_length=n_fft // 2, window=window)
        channel_metadata = self._metadata_after_analysis()
        return self._apply_operation_instance(
            operation,
            output_frame_class=OrderSpectralFrame,
            output_frame_kwargs={"n_fft": n_fft, "window": window, "win_length": n_fft},
            frame_metadata_updates={"channel_metadata": channel_metadata},
        )


class OrderSpectralFrame(SpectralFrame):
    """A spectrum over orders (cycles per revolution), from ``order_spectrum``, ``fft`` or ``welch`` of an AngleFrame.

    ``freqs`` holds the orders; ``orders`` is the same array under its proper name.
    """

    @classmethod
    def _from_spectrum(cls, spectrum: SpectralFrame) -> Self:
        """The same lazy spectrum with its lineage, as this class."""
        return cls(
            data=spectrum._data,
            sampling_rate=spectrum.sampling_rate,
            n_fft=spectrum.n_fft,
            window=spectrum.window,
            win_length=spectrum.win_length,
            label=spectrum.label,
            metadata=spectrum.metadata,
            channel_metadata=spectrum.channels.to_list(),
            channel_ids=spectrum._channel_ids,
            previous=spectrum.previous,
            source_time_offset=spectrum.source_time_offset,
            lineage=spectrum.lineage,
        )

    @property
    def orders(self) -> np.ndarray:
        """Orders of the bins [cycles per revolution]."""
        return np.asarray(self.freqs)

    def plot(self, *args: Any, xlabel: str | None = None, **kwargs: Any) -> Any:
        """Plot like SpectralFrame, with orders on the x-axis."""
        return super().plot(*args, xlabel=xlabel or "Order", **kwargs)


def recipe_registry() -> RecipeRegistry:
    """The default wandas Recipe registry plus the ExtrasFrame methods.

    Pass it to ``RecipePlan.from_frame``, ``RecipePlan.load`` and ``RecipePlan.apply``.
    """
    registry = default_recipe_registry()
    for operation in recipe_operations():
        registry = registry.with_operation(operation)
    return registry


def recipe_operations() -> list[RecipeOperation]:
    """The Recipe declarations of every ``@recipe_operation`` method of the wandas-extras Frames.

    Collected from the classes, so a new decorated method is registered without editing a list.
    A new Frame class goes into the tuple below.
    """
    operations = []
    for cls in (ExtrasFrame, AngleFrame, OrderSpectralFrame):
        for value in vars(cls).values():
            try:
                operations.append(recipe_definition(value))
            except TypeError:  # not decorated with @recipe_operation
                continue
    return operations
