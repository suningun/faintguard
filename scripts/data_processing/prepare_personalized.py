"""Build aligned motion, chronological personal references and 17-feature splits."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
import shutil

import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, sosfilt, sosfilt_zi

from create_ppg_samples import ROOT, source_path, write_csv
from extract_features_and_split import FEATURE_NAMES as PPG_NAMES, main as extract_ppg


NAMES = tuple(PPG_NAMES) + tuple(f"personal_deviation_{i}_{i+5}s" for i in range(0, 30, 5))
CONTEXTS = ("low", "moderate", "high", "recovery_early", "recovery_mid", "recovery_late")
CONFIG = dict(bin_seconds=5, recovery_seconds=120, recovery_phase_seconds=[30, 60],
              minimum_motion_coverage=0.9, motion_quantiles=[0.4, 0.8],
              prior_seconds=900, mature_seconds=300, adaptation_tau_seconds=3600,
              scale_floor_bpm=5, initial_scale_floor_bpm=10,
              update_deviation_limit=2.5, freeze_deviation_limit=3,
              update_delta_limit_bpm=10, baseline_bound_prior_scales=2,
              note="Experimental engineering defaults; not clinical thresholds")


def read_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2), encoding="utf-8")


def hash_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def motion_source(record, original, ppg_time, ppg_valid):
    """Return native timestamps, calibrated acceleration in g, availability and rate."""
    source = original / record["source"]
    if record["dataset"] == "galaxyppg":
        values = np.loadtxt(source.with_name("ACC.csv"), delimiter=",", skiprows=1, usecols=(1, 2, 3, 4), ndmin=2)
        time = values[:, 0] / 1000 - record["metadata"]["time_origin_unix_seconds"]
        acceleration, rate = values[:, 1:] / 9.80665, 25.0
        valid = np.isfinite(acceleration).all(axis=1)
        units = "Galaxy m/s^2 divided by 9.80665"
    elif record["dataset"] == "wildppg":
        wrist = loadmat(source, simplify_cells=True, variable_names=["wrist"])["wrist"]
        rates = [float(wrist[k]["fs"]) for k in ["acc_x", "acc_y", "acc_z"]]
        if len(set(rates)) != 1 or rates[0] != record["sample_rate_hz"]:
            raise ValueError(f"Unexpected WildPPG synchronization: {source}")
        acceleration = np.column_stack([np.asarray(wrist[k]["v"]).reshape(-1) for k in ["acc_x", "acc_y", "acc_z"]])
        if len(acceleration) != len(ppg_time):
            raise ValueError(f"WildPPG length mismatch: {source}")
        time, rate = ppg_time.copy(), rates[0]
        valid = np.isfinite(acceleration).all(axis=1)
        for exclusion in record["metadata"].get("author_exclusions", []):
            valid[exclusion["start_sample"]:exclusion["stop_sample"]] = False
        units = "WildPPG calibrated acceleration values in g; native range approximately +/-4.08 g"
    elif record["dataset"] == "wrist":
        lines = source.read_text().splitlines()
        _, channel_count, fs, samples = lines[0].split()[:4]
        channel_count, samples, rate = int(channel_count), int(samples), float(fs)
        raw = np.memmap(source.with_suffix(".dat"), mode="r", dtype="<i2", shape=(samples, channel_count))
        axes, masks = [], []
        for axis in "xyz":
            channel = next(i for i, line in enumerate(lines[1:channel_count + 1])
                           if line.split()[-1] == f"wrist_low_noise_accelerometer_{axis}")
            spec = lines[channel + 1].split()
            gain_text, unit = spec[2].split("/")
            gain = float(gain_text.split("(")[0])
            baseline = float(gain_text.split("(")[1].rstrip(")")) if "(" in gain_text else float(spec[4])
            if spec[1] != "16" or unit != "ms^-2" or gain <= 0:
                raise ValueError(f"Unexpected acceleration calibration: {source}")
            adc = np.asarray(raw[:, channel], dtype=float)
            axes.append((adc - baseline) / gain / 9.80665)
            masks.append(adc != -32768)
        acceleration = np.column_stack(axes)
        valid = np.logical_and.reduce(masks) & np.isfinite(acceleration).all(axis=1)
        time = np.arange(samples) / rate
        units = "WFDB low-noise acceleration gain/baseline calibrated m/s^2 divided by 9.80665"
        del raw
    else:
        raise ValueError(record["dataset"])
    if not np.isfinite(time).all() or (np.diff(time) <= 0).any():
        raise ValueError(f"Motion timestamps must increase: {source}")
    return time, acceleration, valid, rate, units


def dynamic_motion(time, acceleration, valid, rate):
    result = np.full(len(time), np.nan)
    new = np.r_[True, (~valid[:-1]) | (~valid[1:]) | (np.diff(time) > 2.5 / rate)]
    edges = np.r_[np.flatnonzero(new), len(time)]
    sos = butter(1, 0.25, fs=rate, btype="lowpass", output="sos")
    for a, b in zip(edges[:-1], edges[1:]):
        if not valid[a]:
            continue
        gravity = np.column_stack([sosfilt(sos, acceleration[a:b, axis],
                                  zi=sosfilt_zi(sos)*acceleration[a, axis])[0] for axis in range(3)])
        result[a:b] = np.linalg.norm(acceleration[a:b] - gravity, axis=1)
    return result


def bin_motion(time, intensity, rate, start):
    values = []
    for i in range(6):
        lo, hi = start + 5*i, start + 5*(i+1)
        a, b = np.searchsorted(time, [lo, hi])
        if (b-a < CONFIG["minimum_motion_coverage"]*rate*5 or b <= a
                or not np.isfinite(intensity[a:b]).all()
                or time[a] - lo > 2.5/rate or hi-time[b-1] > 2.5/rate
                or (np.diff(time[a:b]) > 2.5/rate).any()):
            return None
        values.append(float(np.sqrt(np.mean(intensity[a:b]**2))))
    return values


class MotionContext:
    def __init__(self):
        self.last_active = -np.inf
        self.previous_end = None

    def select(self, time, intensity, rules):
        if self.previous_end is not None and time-self.previous_end > 5:
            self.last_active = -np.inf
        self.previous_end = time+5
        if intensity > rules["high_threshold_g"]:
            self.last_active = time+5
            return "high"
        if intensity > rules["low_threshold_g"]:
            self.last_active = time+5
            return "moderate"
        elapsed = time-self.last_active
        if 0 <= elapsed < CONFIG["recovery_seconds"]:
            return "recovery_early" if elapsed < 30 else "recovery_mid" if elapsed < 60 else "recovery_late"
        return "low"


def robust_reference(values):
    values = np.asarray(values, dtype=float)
    center = float(np.median(values))
    spread = max(CONFIG["initial_scale_floor_bpm"], float((np.quantile(values, .75)-np.quantile(values, .25))/1.349))
    return center, spread


class PersonalProfile:
    """Profiles are updated after the window is emitted, never using future bins."""
    def __init__(self, priors):
        self.priors = priors
        self.state = {c: dict(mean=p["mean_bpm"], variance=p["scale_bpm"]**2, seconds=0.0)
                      for c, p in priors.items()}

    def reference(self, context):
        prior, state = self.priors[context], self.state[context]
        confidence = min(.95, state["seconds"]/(state["seconds"]+CONFIG["prior_seconds"]))
        center = (1-confidence)*prior["mean_bpm"] + confidence*state["mean"]
        variance = ((1-confidence)*prior["scale_bpm"]**2 + confidence*state["variance"]
                    + (1-confidence)*prior["scale_bpm"]**2)
        scale = max(CONFIG["scale_floor_bpm"], float(np.sqrt(variance)))
        phase = "population" if state["seconds"] == 0 else "personalizing" if state["seconds"] < CONFIG["mature_seconds"] else "established"
        return center, scale, state["seconds"], confidence, phase

    def update(self, contexts, rates, deviations, deltas):
        if np.max(np.abs(deviations)) > CONFIG["freeze_deviation_limit"]:
            return [False]*6
        if np.max(np.abs(deltas)) > CONFIG["update_delta_limit_bpm"] or len(set(contexts)) != 1:
            return [False]*6
        updated = []
        alpha = 1-np.exp(-5/CONFIG["adaptation_tau_seconds"])
        for context, rate, deviation in zip(contexts, rates, deviations):
            allow = abs(deviation) <= CONFIG["update_deviation_limit"]
            updated.append(bool(allow))
            if not allow:
                continue
            state, prior = self.state[context], self.priors[context]
            error = float(np.clip(rate-state["mean"], -2*prior["scale_bpm"], 2*prior["scale_bpm"]))
            state["mean"] += alpha*error
            bound = CONFIG["baseline_bound_prior_scales"]*prior["scale_bpm"]
            state["mean"] = float(np.clip(state["mean"], prior["mean_bpm"]-bound, prior["mean_bpm"]+bound))
            state["variance"] = (1-alpha)*state["variance"] + alpha*error**2
            state["seconds"] += 5
        return updated


def learn_priors(rows):
    """Each participant contributes one center/spread per context, not millions of points."""
    grouped = defaultdict(list)
    for row in rows:
        if row["split"] == "train":
            for context, rate in zip(row["contexts"], row["ppg_features"][:6]):
                grouped[context, row["participant_key"]].append(float(rate))
    all_values = [value for values in grouped.values() for value in values]
    fallback = robust_reference(all_values)
    priors = {}
    for context in CONTEXTS:
        people = [robust_reference(v) for (c, _), v in grouped.items() if c == context]
        if people:
            center, scale = robust_reference([p[0] for p in people])
            scale = max(scale, float(np.median([p[1] for p in people])))
        else:
            center, scale = fallback
        priors[context] = dict(mean_bpm=center, scale_bpm=scale, participants=len(people),
                               source="training_participants" if people else "pooled_training_fallback")
    return priors


def replay(rows, priors):
    profile = None
    current = None
    for row in rows:
        if row["source_file"] != current:
            profile, current = PersonalProfile(priors), row["source_file"]
        references = [profile.reference(c) for c in row["contexts"]]
        baseline = np.array([r[0] for r in references])
        scale = np.array([r[1] for r in references])
        deviations = (row["ppg_features"][:6]-baseline)/scale
        vector = np.r_[row["ppg_features"], deviations]
        updated = profile.update(row["contexts"], row["ppg_features"][:6], deviations, row["ppg_features"][6:])
        history = dict(sample_id=row["sample_id"], participant_key=row["participant_key"], split=row["split"],
                       profile_session=row["source_file"], start_seconds=row["start_seconds"],
                       contexts=json.dumps(row["contexts"]), baseline_bpm=json.dumps(baseline.tolist()),
                       scale_bpm=json.dumps(scale.tolist()), eligible_history_seconds=json.dumps([r[2] for r in references]),
                       confidence=json.dumps([r[3] for r in references]), baseline_source=json.dumps([r[4] for r in references]),
                       baseline_updated=json.dumps(updated), recovery_rule="elapsed time since prior active bin")
        yield row, vector, history


def publish(work, data):
    """Archive the previous generated split and roll back renames on publication failure."""
    data, work = data.resolve(), work.resolve()
    if not work.is_relative_to(data) or data != (ROOT/"data").resolve():
        raise ValueError("Publication is restricted to this project's data directory")
    old = ["train", "val", "test", "feature_split_report.json", "feature_rejections.csv", "feature_activity_counts.csv"]
    archive = data/"feature_runs"/"before_personalized_17"
    if archive.exists():
        raise FileExistsError(archive)
    moves = []
    archive.mkdir(parents=True)
    try:
        for name in old:
            source, target = data/name, archive/name
            if not source.resolve().is_relative_to(data) or not target.resolve().is_relative_to(data):
                raise ValueError("Invalid archive path")
            if source.exists():
                source.rename(target)
                moves.append((source, target))
        for split in ["train", "val", "test"]:
            source, target = work/"splits"/split, data/split
            source.rename(target)
            moves.append((source, target))
        shutil.copyfile(work/"report.json", data/"feature_split_report.json")
        shutil.copyfile(work/"rejections.csv", data/"feature_rejections.csv")
        shutil.copyfile(work/"activity_counts.csv", data/"feature_activity_counts.csv")
    except BaseException:
        for source, target in reversed(moves):
            if target.exists() and not source.exists():
                target.rename(source)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT/"data/processed/personalized")
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args(argv)
    work, data = args.output_dir.resolve(), ROOT/"data"
    work.mkdir(parents=True, exist_ok=False)
    report = dict(schema_version=2, complete=False, features_per_window=17, feature_names=NAMES,
                  window_seconds=30, subwindow_seconds=5, replay_step_seconds=30,
                  deployment_5s_stride_validated=False, normal_activity_only=True,
                  experimental_defaults=CONFIG, splits={}, published=False,
                  limitations=["No unusual-event sensitivity or clinical validation", "Healthy population age coverage is limited",
                               "Profile resets at every recording because cross-session chronology is unknown",
                               "Update eligibility uses fixed quality/stability/deviation rules, not an untrained forest's score"])
    try:
        base = work/"base_ppg_features"
        extract_ppg(["--output-root", str(base)])
        assignments = {r["participant_key"]: r["split"] for r in read_csv(data/"participant_splits.csv")}
        rebuilt = {r["participant_key"]: r["split"] for r in read_csv(base/"participant_splits.csv")}
        if assignments != rebuilt:
            raise ValueError("Existing participant split differs from seed-42 rebuild")
        manifest = [json.loads(line) for line in (data/"processed/activity_ppg/manifest.jsonl").read_text().splitlines()]
        records = {r["file"]: r for r in manifest}
        ppg_rows = []
        for split in ["train", "val", "test"]:
            with np.load(base/split/"features.npz", allow_pickle=False) as arrays:
                features = arrays["X"]
            for row, vector in zip(read_csv(base/split/"metadata.csv"), features):
                ppg_rows.append(dict(**row, split=split, ppg_features=vector))
        groups = defaultdict(list)
        for row in ppg_rows:
            groups[row["source_file"]].append(row)
        eligible, rejected = [], []
        motion_manifest = []
        for number, (filename, group) in enumerate(sorted(groups.items()), 1):
            record = records[filename]
            with np.load(source_path(data/"processed/activity_ppg", filename), allow_pickle=False) as arrays:
                ppg_time, ppg_valid = arrays["time_seconds"], arrays["valid"]
            t, acceleration, valid, fs, units = motion_source(record, data/"original_data", ppg_time, ppg_valid)
            intensity = dynamic_motion(t, acceleration, valid, fs)
            dest = work/"recordings"/record["dataset"]/f"{record['recording']}_motion.npz"
            dest.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(dest, time_seconds=t, acceleration_g=acceleration, valid=valid, dynamic_acceleration_g=intensity)
            motion_manifest.append(dict(dataset=record["dataset"], participant_key=record["participant_key"],
                                        recording=record["recording"], motion_file=dest.relative_to(work).as_posix(),
                                        ppg_file=filename, ppg_root=str(data/"processed/activity_ppg"),
                                        sample_rate_hz=fs, samples=len(t), units=units))
            for row in sorted(group, key=lambda r: float(r["start_seconds"])):
                motion = bin_motion(t, intensity, fs, float(row["start_seconds"]))
                if motion is None:
                    rejected.append({k: v for k,v in row.items() if k != "ppg_features"} | {"reason": "insufficient_motion_coverage"})
                else:
                    eligible.append(dict(**row, motion_rms=motion))
            print(f"Motion [{number}/{len(groups)}] {filename}", flush=True)
        with (work/"recordings.jsonl").open("w") as handle:
            handle.writelines(json.dumps(r)+"\n" for r in motion_manifest)
        if not eligible:
            raise ValueError("No aligned windows")
        by_person = defaultdict(list)
        for row in eligible:
            if row["split"] == "train":
                by_person[row["participant_key"]].extend(row["motion_rms"])
        balanced = np.concatenate([np.asarray(v)[np.linspace(0,len(v)-1,min(2000,len(v)),dtype=int)] for v in by_person.values()])
        low, high = np.quantile(balanced, CONFIG["motion_quantiles"])
        rules = dict(low_threshold_g=float(low), high_threshold_g=float(high), units="g",
                     input="5-second RMS gravity-removed acceleration", source="training_participants_only",
                     thresholds_are_activity_intensity_not_medical_limits=True, config=CONFIG)
        dump(work/"motion_rules.json", rules)
        current, context = None, None
        for row in eligible:
            if current != row["source_file"]:
                current, context = row["source_file"], MotionContext()
            row["contexts"] = [context.select(float(row["start_seconds"])+5*i, value, rules)
                               for i, value in enumerate(row["motion_rms"])]
        priors = learn_priors(eligible)
        dump(work/"population_priors.json", dict(contexts=priors, source="training_participants_only",
                                               training_participants=sorted(by_person), config=CONFIG))
        matrices, metadata = defaultdict(list), defaultdict(list)
        histories = []
        for row, vector, history in replay(eligible, priors):
            split = row["split"]
            matrices[split].append(vector)
            meta = {k:v for k,v in row.items() if k not in ["ppg_features", "motion_rms", "contexts"]}
            meta.update(motion_rms_g=json.dumps(row["motion_rms"]), contexts=json.dumps(row["contexts"]),
                        calibration_state="cold_start" if all(v=="population" for v in json.loads(history["baseline_source"])) else "personalizing")
            metadata[split].append(meta)
            histories.append(history)
        write_csv(work/"baseline_history.csv", list(histories[0]), histories)
        write_csv(work/"windows.csv", list(metadata["train"][0]), [r for split in ["train","val","test"] for r in metadata[split]])
        activity_counts = Counter()
        for split in ["train", "val", "test"]:
            folder = work/"splits"/split
            folder.mkdir(parents=True)
            X = np.array(matrices[split], dtype=float).reshape(-1,17)
            meta = metadata[split]
            if not len(X) or not np.isfinite(X).all():
                raise ValueError(f"No valid finite features in {split}")
            people = Counter(r["participant_key"] for r in meta)
            dataset_people = defaultdict(set)
            for r in meta:
                dataset_people[r["dataset"]].add(r["participant_key"])
            weights = np.array([1/(len(dataset_people[r["dataset"]])*people[r["participant_key"]]) for r in meta])
            weights /= weights.mean()
            np.savez_compressed(folder/"features.npz", X=X, feature_names=np.array(NAMES),
                                sample_ids=np.array([r["sample_id"] for r in meta]), sample_weights=weights)
            write_csv(folder/"features.csv", NAMES, [dict(zip(NAMES,v)) for v in X])
            write_csv(folder/"metadata.csv", list(meta[0]), meta)
            dump(folder/"schema.json", dict(schema_version=2, feature_names=NAMES, features_per_sample=17,
                                            dtype="float64", profile_config=CONFIG))
            report["splits"][split] = dict(windows=len(X), shape=list(X.shape), accepted_participants=len(people),
                                           by_dataset=dict(Counter(r["dataset"] for r in meta)))
            for r in meta:
                activity_counts[split,r["dataset"],r["activity"],"accepted"] += 1
        rejected += read_csv(base/"feature_rejections.csv")
        for r in rejected:
            activity_counts[r["split"],r["dataset"],r["activity"],"rejected"] += 1
        fields = list(rejected[0]) if rejected else ["sample_id","split","reason"]
        fields = list(dict.fromkeys(fields+[k for r in rejected for k in r]))
        write_csv(work/"rejections.csv", fields, rejected)
        write_csv(work/"activity_counts.csv", ["split","dataset","activity","status","windows"],
                  [dict(split=s,dataset=d,activity=a,status=status,windows=n) for (s,d,a,status),n in sorted(activity_counts.items())])
        report.update(accepted_windows=len(eligible), rejected_windows=len(rejected),
                      rejection_reasons=dict(Counter(r["reason"] for r in rejected)),
                      source_manifest_sha256=hash_file(data/"processed/activity_ppg/manifest.jsonl"),
                      source_samples_sha256=hash_file(data/"processed/activity_ppg_samples/samples.csv"),
                      population_priors_sha256=hash_file(work/"population_priors.json"))
        # Candidate count is read from the source report rather than assumed by downstream code.
        report["candidate_windows"] = json.loads((data/"processed/activity_ppg_samples/report.json").read_text())["windows"]
        if report["accepted_windows"]+report["rejected_windows"] != report["candidate_windows"]:
            raise ValueError("Window accounting mismatch")
        report["complete"] = True
        dump(work/"report.json", report)
        if args.publish:
            publish(work, data)
            report["published"] = True
            dump(data/"feature_split_report.json", report)
    finally:
        dump(work/"report.json", report)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
