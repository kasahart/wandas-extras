import matplotlib.pyplot as plt
import numpy as np
import pytest
import wandas as wd
from wandas.core.metadata import ChannelCalibration
from wandas.frames.channel import ChannelFrame
from wandas.pipeline import RecipePlan, recipe_definition

import wandas_extras.frame as extras_frame
from wandas_extras import AngleFrame, ExtrasFrame, OrderSpectralFrame, recipe_registry

FS = 8192


def _run_up_tacho(rpm0=600.0, rpm1=1800.0, seconds=8.0, pulses_per_rev=1):
    """Square tachometer pulses for a linear run-up, and the true speed at each sample."""
    t = np.arange(int(FS * seconds)) / FS
    rev = (rpm0 * t + 0.5 * (rpm1 - rpm0) / seconds * t**2) / 60
    tacho = (np.mod(rev * pulses_per_rev, 1.0) < 0.1).astype(float) * 5.0
    return tacho, rpm0 + (rpm1 - rpm0) / seconds * t


def _frame(data, **kwargs) -> ExtrasFrame:
    return ExtrasFrame.from_numpy(data, FS, **kwargs)


def test_rpm_follows_the_run_up_as_a_lazy_frame():
    tacho, true_rpm = _run_up_tacho()
    frame = _frame(tacho, ch_labels=["tacho"], ch_units="V")

    rpm = frame.rpm()

    assert type(rpm) is ExtrasFrame
    assert rpm.sampling_rate == FS
    assert rpm.channels[0].unit == "rpm"
    assert rpm.channels[0].label == "rpm(tacho)"
    inner = slice(FS, -FS)  # held constant outside the first and last pulse intervals
    np.testing.assert_allclose(rpm.data[inner], true_rpm[inner], rtol=5e-3)  # edges quantised to 1 sample
    np.testing.assert_allclose(frame.data, tacho)  # input unchanged


def test_rpm_counts_pulses_per_revolution_and_threshold():
    tacho, true_rpm = _run_up_tacho(pulses_per_rev=4)
    frame = _frame(tacho, ch_units="V")

    rpm = frame.rpm(pulses_per_rev=4, threshold=2.0)

    np.testing.assert_allclose(rpm.data[FS:-FS], true_rpm[FS:-FS], rtol=2e-2)


def test_rpm_channels_are_independent():
    tacho, _ = _run_up_tacho()
    slow, _ = _run_up_tacho(rpm0=300.0, rpm1=300.0)
    frame = _frame(np.vstack([tacho, slow]))

    rpm = frame.rpm().data

    np.testing.assert_allclose(rpm[0], _frame(tacho).rpm().data)
    np.testing.assert_allclose(rpm[1, FS:-FS], 300.0, rtol=5e-3)


def test_rpm_rejects_bad_arguments_and_signals_without_pulses():
    frame = _frame(np.zeros(FS))

    with pytest.raises(ValueError, match="pulses_per_rev"):
        frame.rpm(pulses_per_rev=0)
    with pytest.raises(ValueError, match="rising edges"):
        frame.rpm().data


def test_rpm_warns_for_a_channel_without_tachometer_pulses(recwarn):
    tacho, _ = _run_up_tacho()
    noise = np.random.default_rng(0).normal(size=len(tacho))
    frame = _frame(np.vstack([noise, tacho]), ch_labels=["vib", "tacho"])

    _ = frame["tacho"].rpm().data
    assert not recwarn.list
    with pytest.warns(UserWarning, match="does not look like a tachometer"):
        _ = frame.rpm().data


def test_missing_pulses_warn_with_their_number_and_place():
    frame = _run_up_frame()
    data = np.array(frame.data)
    for start in (FS * 2, FS * 5):
        data[1, start : start + FS // 20] = 0.0
    gaps = _frame(data, ch_labels=["vib", "tacho"])

    with pytest.warns(UserWarning, match=r"miss pulses in 2 place\(s\), the first at 1\.9"):
        _ = gaps["tacho"].rpm().data
    with pytest.warns(UserWarning, match=r"miss pulses in 2 place\(s\)") as caught:
        gaps.order_tracks([1.0], tacho="tacho")
    assert len(caught) == 1


def test_a_gap_outside_the_rpm_range_does_not_warn(recwarn):
    data = np.array(_run_up_frame().data)
    data[1, FS * 2 : FS * 2 + FS // 20] = 0.0

    _ = _frame(data).angle_resample(1, rpm_range=(1200.0, 1700.0)).data

    assert not recwarn.list


@pytest.mark.parametrize("noise_rms", [0.0, 0.10, 0.15, 0.30])
def test_noise_on_slow_edges_adds_no_pulses(noise_rms, recwarn):
    """Pulses of 5 V through a 300 Hz low-pass, 600 to 3,000 rpm: noise crosses the threshold more than once."""
    pulses, true_rpm = _run_up_tacho(rpm1=3000.0)
    t = np.arange(len(pulses)) / FS
    rev = 600 / 60 * t + 0.5 * (3000 - 600) / 60 / 8.0 * t**2
    smooth = np.asarray(_frame(pulses).low_pass_filter(300.0).data)
    tacho = smooth + noise_rms * np.random.default_rng(0).normal(size=len(smooth))
    frame = _frame(np.vstack([np.sin(2 * np.pi * rev), tacho]), ch_labels=["vib", "tacho"])

    rpm = np.asarray(frame["tacho"].rpm().data)
    tracks = frame.order_tracks([1.0], tacho="tacho", window="flattop")

    np.testing.assert_allclose(rpm[FS:-FS], true_rpm[FS:-FS], rtol=0.03)
    np.testing.assert_allclose(tracks["amplitude"], 1.0, rtol=0.02)
    assert not recwarn.list


@pytest.mark.parametrize("threshold", [0.0, 0.1, 2.5, 4.9])
def test_a_threshold_near_the_ends_of_the_pulses_finds_them_all(threshold):
    tacho, _ = _run_up_tacho()

    rpm = _frame(tacho).rpm(threshold=threshold).data

    np.testing.assert_allclose(rpm, _frame(tacho).rpm().data, rtol=0.01)


def test_rpm_replays_from_a_recipe():
    tacho, _ = _run_up_tacho()
    other, _ = _run_up_tacho(rpm0=900.0, rpm1=1200.0)
    registry = recipe_registry()
    processed = _frame(tacho).low_pass_filter(cutoff=2000.0).rpm(threshold=2.5)

    plan = RecipePlan.from_dict(
        RecipePlan.from_frame(processed, input_names=("tacho",), registry=registry).to_dict(), registry=registry
    )
    replayed = plan.apply({"tacho": _frame(other)}, registry=registry)

    expected = _frame(other).low_pass_filter(cutoff=2000.0).rpm(threshold=2.5)
    np.testing.assert_allclose(replayed.data, expected.data)


def test_read_wav_returns_extras_frame(tmp_path):
    """The README starts from ExtrasFrame.read_wav(); that needs wandas>=0.13.1 (kasahart/wandas#644)."""
    path = tmp_path / "tacho.wav"
    _frame(_run_up_tacho()[0] / 5.0).to_wav(path)

    frame = ExtrasFrame.read_wav(path)

    assert type(frame) is ExtrasFrame, "raise the wandas floor in pyproject.toml to a version with #644"
    assert frame.rpm().channels[0].unit == "rpm"


def test_a_loaded_wdf_becomes_an_extras_frame(tmp_path):
    source = wd.from_numpy(np.asarray(_run_up_frame().data), FS, ch_labels=["vib", "tacho"], ch_units=["m/s^2", "V"])
    source = source.with_metadata({"site": "A"}).with_source_time_offset(1.5)
    source.high_pass_filter(1.0).save(tmp_path / "run.wdf")
    loaded = wd.load(tmp_path / "run.wdf")
    assert type(loaded) is ChannelFrame

    frame = ExtrasFrame.from_frame(loaded)

    assert type(frame) is ExtrasFrame
    np.testing.assert_array_equal(frame.data, loaded.data)
    assert frame.channels.to_list() == loaded.channels.to_list()
    assert frame.metadata == loaded.metadata and frame.label == loaded.label
    assert frame.operation_history == loaded.operation_history != []
    np.testing.assert_array_equal(frame.source_time, loaded.source_time)
    tracks = frame.order_tracks([3.0], tacho=-1, window="flattop")
    np.testing.assert_allclose(tracks["amplitude"], 0.5, rtol=0.01)


def test_from_frame_keeps_calibration_and_replays_from_a_recipe():
    tacho, _ = _run_up_tacho()
    calibrated = wd.from_numpy(tacho, FS, ch_labels=["tacho"]).with_calibration([ChannelCalibration(2.0, "V")])

    frame = ExtrasFrame.from_frame(calibrated)

    assert frame.channels[0].calibration == calibrated.channels[0].calibration
    np.testing.assert_allclose(frame.data, 2.0 * tacho)

    registry = recipe_registry()
    rpm = ExtrasFrame.from_frame(wd.from_numpy(tacho, FS).low_pass_filter(2000.0)).rpm()
    plan = RecipePlan.from_frame(rpm, input_names=("tacho",), registry=registry)
    replayed = plan.apply({"tacho": ExtrasFrame.from_frame(wd.from_numpy(tacho, FS))}, registry=registry)
    np.testing.assert_allclose(replayed.data, rpm.data)


def test_from_frame_refuses_other_frames():
    with pytest.raises(TypeError, match="got SpectralFrame"):
        ExtrasFrame.from_frame(wd.from_numpy(np.zeros(8), FS).fft())


def test_plain_channel_frame_does_not_change():
    assert not hasattr(wd.from_numpy(np.zeros(8), FS), "rpm")


def test_full_scale_fraction_and_histogram_per_channel():
    x = np.array([[0.0, 0.5, -1.0, 1.0, 0.2], [0.1, 0.1, 0.1, 0.1, 0.1]])
    frame = _frame(x)

    np.testing.assert_allclose(frame.full_scale_fraction(1.0), [0.4, 0.0])
    counts, edges = frame.amplitude_histogram(1.0, bins=4)

    np.testing.assert_array_equal(counts, [np.histogram(row, bins=4, range=(-1.0, 1.0))[0] for row in x])
    np.testing.assert_allclose(edges, [-1.0, -0.5, 0.0, 0.5, 1.0])
    with pytest.raises(ValueError, match="full_scale"):
        frame.full_scale_fraction(0.0)


def test_envelope_spectrum_is_a_wandas_chain():
    """The README recipe for the envelope spectrum: band-pass, envelope, remove DC, FFT."""
    t = np.arange(FS * 2) / FS
    carrier = np.sin(2 * np.pi * 3000 * t)
    x = (1 + 0.5 * np.sin(2 * np.pi * 100 * t)) * carrier
    frame = _frame(x)

    spec = frame.band_pass_filter(2000.0, 4000.0, order=6).envelope().remove_dc().fft(window="hann")

    amp = np.abs(np.asarray(spec.data))
    i = int(np.argmin(np.abs(spec.freqs - 100.0)))
    assert spec.freqs[np.argmax(amp[1:]) + 1] == pytest.approx(100.0)
    assert amp[i] == pytest.approx(0.5, rel=0.02)  # peak amplitude of the modulation


def _run_up_frame(seconds=8.0, orders=((1.0, 1.0), (3.0, 0.5))):
    """Vibration made of fixed orders (peak amplitudes) during a run-up, with the tacho as channel 'tacho'."""
    tacho, _ = _run_up_tacho(seconds=seconds)
    t = np.arange(len(tacho)) / FS
    rev = (600.0 * t + 0.5 * 1200.0 / seconds * t**2) / 60
    vib = sum(a * np.sin(2 * np.pi * o * rev) for o, a in orders)
    return _frame(np.vstack([vib, tacho]), ch_labels=["vib", "tacho"], ch_units=["m/s^2", "V"])


def test_angle_resample_drops_the_tacho_and_counts_revolutions():
    frame = _run_up_frame()

    angle = frame.angle_resample("tacho", samples_per_rev=64)

    assert type(angle) is AngleFrame
    assert angle.sampling_rate == 64
    assert [ch.label for ch in angle.channels] == ["vib"]
    assert angle.channels[0].unit == "m/s^2"
    assert angle.revolutions[1] == pytest.approx(1 / 64)
    # 600 -> 1800 rpm in 8 s is 160 revolutions; the angles span first to last pulse
    assert angle.n_samples / 64 == pytest.approx(159, abs=1)


def test_order_spectrum_peaks_at_the_orders_with_peak_amplitude():
    angle = _run_up_frame().angle_resample("tacho")

    spec = angle.order_spectrum(revs_per_block=16, window="flattop")

    assert type(spec) is OrderSpectralFrame
    amp = np.abs(np.asarray(spec.data))
    for order, a in ((1.0, 1.0), (3.0, 0.5)):
        assert amp[int(np.argmin(np.abs(spec.orders - order)))] == pytest.approx(a, rel=0.01)
    assert spec.orders[1] == pytest.approx(1 / 16)


@pytest.mark.parametrize("method", ["fft", "welch"])
def test_spectra_of_an_angle_frame_are_over_orders(method):
    angle = _run_up_frame().angle_resample("tacho")

    spec = getattr(angle, method)()

    assert type(spec) is OrderSpectralFrame
    plain = getattr(ExtrasFrame.from_frame(angle), method)()
    np.testing.assert_array_equal(np.asarray(spec.data), np.asarray(plain.data))
    assert spec.operation_history == plain.operation_history
    fig, ax = plt.subplots()
    spec.plot(ax=ax)
    assert ax.get_xlabel() == "Order"
    plt.close(fig)

    registry = recipe_registry()
    plan = RecipePlan.from_frame(spec, input_names=("signal",), registry=registry)
    replayed = plan.apply({"signal": _run_up_frame()}, registry=registry)
    assert type(replayed) is OrderSpectralFrame
    np.testing.assert_allclose(np.asarray(replayed.data), np.asarray(spec.data))


def test_rpm_range_keeps_only_that_speed():
    frame = _run_up_frame()

    full = frame.angle_resample("tacho")
    part = frame.angle_resample("tacho", rpm_range=(1000.0, 1400.0))

    # revolutions between 1000 and 1400 rpm in a linear run-up: (1400^2 - 1000^2) / (2 * 150 * 60)
    assert part.n_samples / 64 == pytest.approx((1400**2 - 1000**2) / (2 * 150 * 60), rel=0.02)
    assert part.n_samples < full.n_samples


def test_orders_above_half_the_samples_per_rev_are_removed_not_folded():
    # 64 samples per revolution show orders up to 32. Order 45 would fold onto 64 - 45 = 19.
    frame = _run_up_frame(orders=((12.0, 0.5), (45.0, 0.5)))

    spec = frame.angle_resample("tacho", samples_per_rev=64).order_spectrum(revs_per_block=16, window="flattop")

    amp = np.abs(np.asarray(spec.data))
    assert amp[int(np.argmin(np.abs(spec.orders - 12.0)))] == pytest.approx(0.5, rel=0.01)
    assert amp[int(np.argmin(np.abs(spec.orders - 19.0)))] < 0.005


def test_angle_resample_keeps_the_input_frame_and_the_kept_angles():
    frame = _run_up_frame()
    before = np.asarray(frame.data).copy()

    angle = frame.angle_resample("tacho", samples_per_rev=64)

    np.testing.assert_array_equal(np.asarray(frame.data), before)
    assert angle.sampling_rate == 64
    assert [ch.label for ch in angle.channels] == ["vib"]
    # every factor-th oversampled angle is an angle of the result, so the count matches 1 / 64 rev steps
    _, fine, factor = frame._angle_sample_times("tacho", 1, 64, None, None)
    assert factor > 1
    assert angle.n_samples == len(fine[::factor])


def test_angle_resample_refuses_a_stop_that_would_need_a_huge_oversampled_signal():
    # 3000 rpm with one 4 s revolution in the middle: oversampling for it would be far longer than the signal
    t = np.arange(int(FS * 7.0)) / FS
    rev = np.select([t < 1.0, t < 5.0], [50.0 * t, 50.0 + (t - 1.0) / 4.0], 51.0 + (t - 5.0) * 50.0)
    tacho = (np.mod(rev, 1.0) < 0.1).astype(float) * 5.0
    frame = _frame(np.vstack([np.sin(2 * np.pi * 3 * rev), tacho]), ch_labels=["vib", "tacho"])

    with pytest.raises(ValueError, match=r"the slowest revolution \(15 rpm\) .* give rpm_range"):
        frame.angle_resample("tacho")
    assert frame.angle_resample("tacho", rpm_range=(1000.0, 4000.0)).n_samples > 0


def test_angle_resample_needs_another_channel():
    tacho, _ = _run_up_tacho()
    with pytest.raises(ValueError, match="at least one other channel"):
        _frame(tacho).angle_resample(0)


def test_order_spectrum_replays_from_a_recipe():
    registry = recipe_registry()
    frame = _run_up_frame()
    processed = frame.angle_resample("tacho", samples_per_rev=32).order_spectrum(revs_per_block=8)
    plan = RecipePlan.from_dict(
        RecipePlan.from_frame(processed, input_names=("signal",), registry=registry).to_dict(), registry=registry
    )

    other = _run_up_frame(seconds=6.0, orders=((2.0, 1.0),))
    replayed = plan.apply({"signal": other}, registry=registry)

    expected = other.angle_resample("tacho", samples_per_rev=32).order_spectrum(revs_per_block=8)
    assert type(replayed) is OrderSpectralFrame
    np.testing.assert_allclose(np.asarray(replayed.data), np.asarray(expected.data))


def test_order_tracks_are_flat_for_constant_order_amplitudes():
    frame = _run_up_frame()

    tracks = frame.order_tracks([1.0, 3.0], tacho="tacho", window="flattop")

    assert list(tracks.columns) == ["channel", "rpm", "order", "amplitude"]
    assert set(tracks["channel"]) == {"vib"}
    first = tracks[tracks["order"] == 1.0]
    assert np.all(np.diff(first["rpm"]) > 0)
    assert 600.0 < first["rpm"].min() < first["rpm"].max() < 1800.0
    np.testing.assert_allclose(first["amplitude"], 1.0, rtol=0.01)
    np.testing.assert_allclose(tracks[tracks["order"] == 3.0]["amplitude"], 0.5, rtol=0.01)


def test_order_tracks_read_an_order_between_bins():
    frame = _run_up_frame(orders=((3.03, 0.5),))

    tracks = frame.order_tracks([3.03], tacho="tacho", revs_per_block=8, window="flattop")

    np.testing.assert_allclose(tracks["amplitude"], 0.5, rtol=0.01)


def test_order_tracks_says_what_is_wrong_with_its_arguments():
    frame = _run_up_frame()

    with pytest.raises(ValueError, match="orders is empty"):
        frame.order_tracks([], tacho="tacho")
    with pytest.raises(ValueError, match=r"revs_per_block=500 revolutions is longer than the signal, which has 15\d"):
        frame.order_tracks([1.0], tacho="tacho", revs_per_block=500)


def test_recipe_registry_has_every_decorated_method():
    """Rule: every @recipe_operation method of a wandas-extras Frame is replayable with recipe_registry()."""
    registered = {op.operation_id for op in recipe_registry().operations}
    frames = [c for c in vars(extras_frame).values() if isinstance(c, type) and c.__module__ == extras_frame.__name__]
    missing = []
    for cls in frames:
        for name, value in vars(cls).items():
            try:
                operation_id = recipe_definition(value).operation_id
            except TypeError:
                continue
            if operation_id not in registered:
                missing.append(f"{cls.__name__}.{name}")
    assert not missing, (
        f"{missing} carry @recipe_operation but recipe_registry() does not register them; "
        "add their class to the tuple in recipe_operations() (src/wandas_extras/frame.py)"
    )


def test_angle_arguments_are_checked_where_they_are_given():
    frame = _run_up_frame()

    with pytest.raises(ValueError, match="samples_per_rev"):
        frame.angle_resample("tacho", samples_per_rev=2.5)
    with pytest.raises(ValueError, match="pulses_per_rev"):
        frame.order_tracks([1.0], tacho="tacho", pulses_per_rev=0)
    with pytest.raises(
        ValueError, match=r"rpm_range=\(5000.0, 6000.0\) keeps no angles: the speed runs from 6\d\d to 1\d{3}"
    ):
        frame.angle_resample("tacho", rpm_range=(5000.0, 6000.0))
    with pytest.raises(ValueError, match="keeps no angles"):
        frame.angle_resample("tacho", rpm_range=(1400.0, 1000.0))
    with pytest.raises(ValueError, match=r"orders \[30.0\] are outside 0 to 0.4 \* samples_per_rev = 25.6"):
        frame.order_tracks([1.0, 30.0], tacho="tacho")


@pytest.mark.parametrize(("samples_per_rev", "revs_per_block"), [(64, 8), (16, 1)])
def test_order_tracks_rpm_is_the_shaft_speed(samples_per_rev, revs_per_block):
    t = np.arange(FS * 4) / FS
    rev = 20.0 * t  # 1200 rpm
    tacho = (np.mod(rev, 1.0) < 0.1).astype(float) * 5.0
    frame = _frame(np.vstack([np.sin(2 * np.pi * 3 * rev), tacho]), ch_labels=["vib", "tacho"])

    tracks = frame.order_tracks([3.0], tacho="tacho", samples_per_rev=samples_per_rev, revs_per_block=revs_per_block)

    np.testing.assert_allclose(tracks["rpm"], 1200.0, rtol=2e-3)  # edges quantised to 1 sample
