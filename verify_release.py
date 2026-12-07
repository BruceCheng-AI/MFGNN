"""Check the archived StreetSZ inputs and reported evaluation subsets without training."""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent

def check(condition, message):
    if not condition:
        raise ValueError(message)

def main():
    data = ROOT / "StreetSZ"
    traffic = pd.read_csv(data / "StreetSZ.dyna").sort_values(["time", "entity_id"])
    future = pd.read_csv(data / "StreetSZ.fut").sort_values(["time", "geo_id"])
    times = pd.DatetimeIndex(pd.to_datetime(traffic.time.unique(), utc=True))
    check(len(times) == 2153 and times[0] == pd.Timestamp("2018-03-01", tz="UTC") and times[-1] == pd.Timestamp("2018-11-25", tz="UTC"), "Observation period")
    check((times[1:] - times[:-1] == pd.Timedelta(hours=3)).all(), "Timestamp gaps")
    check(not traffic.duplicated(["time", "entity_id"]).any() and traffic.entity_id.nunique() == 74 and traffic.groupby("time").size().eq(74).all(), "Incomplete panel")
    check(np.array_equal(traffic.time.values, future.time.values) and np.array_equal(traffic.entity_id.values, future.geo_id.values), "Event alignment")
    fields = ["weather_forecast", "holiday_status", "event_rating"]
    check(future[fields].notna().all().all(), "Missing indicators")
    flags = future[fields].ne(0).groupby(pd.to_datetime(future.time, utc=True)).any()
    by_day = flags.groupby(flags.index.normalize())
    daily = by_day.any().loc[by_day.size() == 8]
    check(len(daily) == 269 and daily.sum().tolist() == [108, 19, 66] and daily.any(axis=1).sum() == 166, "Daily event counts")
    traffic_values = traffic[["traffic_speed", "TPI"]].to_numpy().reshape(len(times), 74, 2)
    for horizon in (4, 8):
        total = len(times) - 8 - horizon + 1
        start = int(total * 0.6) + int(total * 0.1)
        target_indices = np.arange(start + 8, total + 8)[:, None] + np.arange(horizon)
        events = flags.to_numpy()[target_indices].any(axis=1)
        counts = dict(zip(["abnormal_weather", "public_holiday", "major_event"], events.sum(axis=0)))
        counts.update(full_test=len(events), all_anomalous=events.any(axis=1).sum())
        reference = ROOT / "reference" / f"h{horizon}"
        with np.load(reference / "targets.npz") as archived:
            truth = archived["full_test"].astype(np.float64)
            anomalous_index = archived["anomalous_index"]
        np.testing.assert_allclose(truth, traffic_values[target_indices], rtol=0, atol=6e-6)
        np.testing.assert_array_equal(anomalous_index, np.flatnonzero(events.any(axis=1)))
        for seed in (0, 1, 2):
            record = json.loads((ROOT / "reference" / f"h{horizon}" / f"seed{seed}" / "run.json").read_text())
            for name, digest in record["data_hashes"].items():
                check(hashlib.sha256((data / name).read_bytes()).hexdigest() == digest, f"Input digest: {name}")
            for key, count in counts.items():
                check(count == record["scenario_counts"][key]["sample_count"], f"Subset: {horizon}/{seed}/{key}")
            params = record["parameters"]
            check([params[k] for k in ("meta_epochs", "fine_tune_epochs", "threshold", "scaling_factor")] == [400, 3, 0.2, 0.6], "Archived configuration")
            seed_dir = reference / f"seed{seed}"
            metrics = pd.read_csv(seed_dir / "scenario_metrics.csv").set_index("scenario")
            with np.load(seed_dir / "predictions.npz") as predictions:
                full = predictions["full_test"].astype(np.float64)
                mixed = predictions["all_anomalous"].astype(np.float64)
            actual = truth[anomalous_index]
            subsets = {"full_test": (full, truth), "all_anomalous": (mixed, actual)}
            for channel, name in enumerate(("abnormal_weather", "public_holiday", "major_event")):
                selected = events[anomalous_index, channel]
                subsets[name] = (mixed[selected], actual[selected])
            for name, (estimated, observed) in subsets.items():
                diff = estimated - observed
                mse = np.mean(diff ** 2)
                swape = [200 * np.abs(diff[..., i]).sum() /
                         (np.abs(estimated[..., i]).sum() + np.abs(observed[..., i]).sum() + 1e-8)
                         for i in range(2)]
                expected = metrics.loc[name, ["MAE", "RMSE", "MSE", "Macro_sWAPE"]].to_numpy(dtype=float)
                np.testing.assert_allclose([np.abs(diff).mean(), np.sqrt(mse), mse, np.mean(swape)], expected, rtol=1e-9)
        print(f"{horizon * 3} h: {len(events)} test windows, {counts['all_anomalous']} anomalous")
    print("Verified input hashes, event counts, test targets, and per-seed metrics from archived predictions.")

if __name__ == "__main__":
    main()

