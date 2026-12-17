"""Build the demo replay asset from the local tilt CSVs and WildPPG MAT files."""

from dataclasses import dataclass
from importlib import import_module
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ROOT.parent
ANALYSIS_ROOT = PROJECT_ROOT.parent / "faint_alert"
sys.path.insert(0, str(ANALYSIS_ROOT))

from experiment.data.ecg.ecg_heart_peak import TILT_SAMPLE_RATE_HZ, choose_ecg_lead, detect_heartbeats
from experiment.data.ecg.heartpeak_to_heartrate import HeartRateSeries, heart_rate_from_peaks

flagger = import_module("experiment.data.ecg.faint-flag")
SETTINGS = flagger.FlagSettings()
CONTEXT_SECONDS = 15
BRIDGE_SECONDS = 4
WILD_CLIP_SECONDS = 60
FILTER_PADDING_SECONDS = 5
TILT_EVENTS = (("031-1953", 0), ("034-1991", 0))
# Motion levels for the animation, selected using chest accelerometer intensity and cadence.
WILD_CLIPS = {"stand": ("an0", 840), "walk": ("an0", 16590), "run": ("n31", 3660)}


@dataclass(frozen=True)
class Clip:
    source: str
    start: float
    duration: float
    beats: np.ndarray
    event_duration: float | None = None


def clipped_beats(times, start, duration):
    inside = (times >= start) & (times < start + duration)
    if inside.sum() < 3:
        raise ValueError("The replay clip needs at least three usable beats.")
    return times[inside] - start


def tilt_clip(record, event_index):
    csv_path = ANALYSIS_ROOT / "data" / "tilt-data" / f"{record}.csv"
    signals = np.loadtxt(csv_path, delimiter=",", usecols=(1, 2, 3))
    lead, leads = choose_ecg_lead(signals[:, 1:])
    if lead is None:
        raise ValueError(f"{record}: no usable ECG lead.")
    peaks = leads[lead].peak_samples
    rate = heart_rate_from_peaks(peaks, TILT_SAMPLE_RATE_HZ)
    pressure = flagger.systolic_pressure_from_peaks(signals[:, 0], peaks, TILT_SAMPLE_RATE_HZ)
    events = flagger.flag_candidate_events(pressure, rate, SETTINGS).events
    event = events[event_index]
    start = event.start_seconds - CONTEXT_SECONDS
    stop = event.end_seconds + CONTEXT_SECONDS
    if start < rate.time_seconds[0] or stop > rate.time_seconds[-1] or any(
        other != event and other.start_seconds < stop and other.end_seconds > start for other in events
    ):
        raise ValueError(f"{record}: the event needs its own full context on both sides.")

    beats = clipped_beats(rate.time_seconds, start, stop - start)
    return Clip(record, start, stop - start, beats, event.end_seconds - event.start_seconds)


def screen_wild_ecg(ecg, sample_rate, start, csv_path):
    baseline_end = round(SETTINGS.baseline_seconds * sample_rate)
    first = round((start - FILTER_PADDING_SECONDS) * sample_rate)
    last = round((start + WILD_CLIP_SECONDS + FILTER_PADDING_SECONDS) * sample_rate)
    samples = np.r_[0:baseline_end, first:last]
    np.savetxt(csv_path, np.column_stack((samples / sample_rate, ecg[samples])),
               delimiter=",", header="elapsed_seconds,ecg", comments="", fmt=("%.9f", "%d"))
    rows = np.loadtxt(csv_path, delimiter=",", skiprows=1)
    # Detect the baseline and replay excerpts separately so the time gap is never an RR interval.
    baseline, excerpt = rows[:baseline_end], rows[baseline_end:]
    baseline_peaks = detect_heartbeats(baseline[:, 1], sample_rate).peak_samples
    excerpt_beats = detect_heartbeats(excerpt[:, 1], sample_rate)
    baseline_rate = heart_rate_from_peaks(baseline_peaks, sample_rate)
    absolute_peaks = first + excerpt_beats.peak_samples
    excerpt_rate = heart_rate_from_peaks(absolute_peaks, sample_rate)
    review_rate = HeartRateSeries(
        np.r_[baseline_rate.time_seconds, excerpt_rate.time_seconds],
        np.r_[baseline_rate.interval_ms, excerpt_rate.interval_ms],
        np.r_[baseline_rate.bpm, excerpt_rate.bpm],
    )
    events = flagger.flag_candidate_events(None, review_rate, SETTINGS).events
    stop = start + WILD_CLIP_SECONDS
    if excerpt_beats.quality < 0.9 or any(event.start_seconds < stop and event.end_seconds > start for event in events):
        raise ValueError(f"{csv_path.stem} at {start}s failed ECG screening.")
    return excerpt_rate


def wild_clip(participant, start, csv_path):
    file = PROJECT_ROOT / "data" / "WildPPG" / "data" / f"WildPPG_Part_{participant}.mat"
    data = loadmat(file, simplify_cells=True, variable_names=["sternum"])
    ecg = data["sternum"]["ecg"]
    rate = screen_wild_ecg(ecg["v"], ecg["fs"], start, csv_path)
    beats = clipped_beats(rate.time_seconds, start, WILD_CLIP_SECONDS)
    return Clip(f"WildPPG {participant}", start, WILD_CLIP_SECONDS, beats)


def bridge_beats(clip, following):
    """Fill the gap between recorded beats while easing their cadence."""
    end_time = clip.beats[-1]
    next_time = following.beats[0]
    gap = clip.duration + BRIDGE_SECONDS + next_time - end_time
    before_rate = 1 / (end_time - clip.beats[-2])
    after_rate = 1 / (following.beats[1] - next_time)
    expected = gap * (before_rate + after_rate) / 2
    intervals = max(2, round(expected))
    x = np.linspace(0, 1, 513)
    smooth = x * x * (3 - 2 * x)
    phase = gap * (before_rate * x + (after_rate - before_rate) * x * x / 2)
    phase += (intervals - expected) * smooth
    times = np.interp(np.arange(1, intervals), phase, x)
    return end_time + gap * times


def build_track(clips):
    duration = 0.0
    beats = []
    events = []
    sources = []
    for index, clip in enumerate(clips):
        sources.append({"record": clip.source, "start": round(clip.start, 4), "duration": round(clip.duration, 4)})
        if clip.event_duration is not None:
            onset = duration + CONTEXT_SECONDS
            events.append({"start": round(onset, 4), "end": round(onset + clip.event_duration, 4)})
        following = clips[(index + 1) % len(clips)]
        for time in np.r_[clip.beats, bridge_beats(clip, following)]:
            beats.append(round(float(time + duration), 4))
        duration += clip.duration + BRIDGE_SECONDS

    duration = round(duration, 4)
    # Bridge beats falling after the loop boundary precede the first recorded beat.
    beats = sorted(round(beat % duration, 4) for beat in beats)
    return {"duration": duration, "events": events, "beats": beats, "sources": sources}


def main():
    tracks = {"faint": build_track([tilt_clip(*selection) for selection in TILT_EVENTS])}
    with TemporaryDirectory() as directory:
        for activity, (participant, start) in WILD_CLIPS.items():
            csv_path = Path(directory) / f"{participant}-{activity}.csv"
            tracks[activity] = build_track([wild_clip(participant, start, csv_path)])
    output = ROOT / "src" / "sim" / "recordings.json"
    output.write_text(json.dumps(tracks, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"Wrote {len(tracks)} replay tracks to {output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
