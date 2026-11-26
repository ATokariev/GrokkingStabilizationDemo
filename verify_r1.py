"""R1: recompute the five-run result using archived class maps only."""
import csv
import hashlib
import itertools
import sys
from collections import defaultdict

sys.dont_write_bytecode = True
from evidence import (DOSES, ROOT, RUNS, STEPS, TEST_MIN, TRAIN_MIN, command, counts,
                      domain, load_run, np, partition_hamming, require, sha, witness_summary)


def equal_pairs(steps, baseline):
    groups = defaultdict(list)
    for step, row in zip(steps, baseline, strict=True):
        groups[row.tobytes()].append(step)
    return sorted(pair for group in groups.values() for pair in itertools.combinations(group, 2))


def add_threshold_grid(grid, left, right):
    # Axes: unordered pair, nonzero dose, and [train, test, J].
    primary = right[:, :, 2] - left[:, :, 2]
    for (train_offset, test_offset), totals in grid.items():
        a = (left[:, :, 0] >= TRAIN_MIN + train_offset) & (left[:, :, 1] >= TEST_MIN + test_offset)
        b = (right[:, :, 0] >= TRAIN_MIN + train_offset) & (right[:, :, 1] >= TEST_MIN + test_offset)
        changed = a != b
        retained = (primary != 0) & (b.astype(int) - a.astype(int) == primary)
        totals += [changed.any(axis=1).sum(), changed.sum(), retained.any(axis=1).sum(),
                   retained.sum(), int(changed.any())]


def verify_grid(grid):
    fields = ("pairs_with_bit_disagreement", "pair_dose_disagreements", "canonical_witness_pairs_retained",
              "canonical_witness_coordinates_same_direction", "runs_with_bit_disagreement")
    with (ROOT / "reference/threshold-grid.csv").open(encoding="ascii", newline="") as f:
        rows = list(csv.DictReader(f))
    seen = set()
    for row in rows:
        key = (int(row["delta_train_threshold"]), int(row["delta_test_threshold"]))
        require(key in grid and key not in seen, f"Unexpected threshold coordinate {key}")
        require(grid[key].tolist() == [int(row[c]) for c in fields], f"Threshold discrepancy at {key}")
        seen.add(key)
    require(seen == set(grid), "Incomplete threshold reference")
    return len(seen)


def pair_digest(run, pairs, slot, maps, measurements, masks, train, test):
    # This is the historical numeric-column projection specified in provenance.json.
    result = hashlib.sha256()
    mask_hash = [sha(mask.tobytes()) for mask in masks]
    witness_doses = []
    flips = 0
    for left, right in pairs:
        a, b = slot[left], slot[right]
        distance = partition_hamming(maps[a], maps[b], train, test)
        num_flips = 0
        for k in range(1, DOSES):
            al, bl, jl = map(int, measurements[a, k])
            ar, br, jr = map(int, measurements[b, k])
            ht, he = map(int, distance[k])
            values = (run, left, right, k, mask_hash[k], al, bl, jl, ar, br, jr,
                      ar - al, br - bl, ht + he, ht, he, al - TRAIN_MIN, bl - TEST_MIN,
                      ar - TRAIN_MIN, br - TEST_MIN, jr - jl)
            result.update((",".join(map(str, values)) + "\n").encode("ascii"))
            num_flips += jl != jr
        flips += num_flips
        if num_flips:
            witness_doses.append(int(np.count_nonzero(distance[1:].sum(axis=1))))
    return result.hexdigest(), flips, witness_doses


def verify(manifest):
    contract = manifest["contract"]
    labels, train, test = domain(contract)
    offsets = contract["diagnostic_threshold_offsets"]
    require(offsets == [-5, -2, -1, 0, 1, 2, 5], "Threshold diagnostic contract mismatch")
    grid = {coord: np.zeros(5, dtype=np.int64) for coord in itertools.product(offsets, repeat=2)}
    results, changing_doses = [], []
    witness = None
    for run in RUNS:
        steps, baseline, ends, maps, masks, saved_counts = load_run(contract, run)
        pairs = equal_pairs(steps, baseline)
        require(sorted({u for pair in pairs for u in pair}) == ends, f"Endpoint coverage mismatch: {run}")
        slot = {step: idx for idx, step in enumerate(ends)}
        base_rows = {step: idx for idx, step in enumerate(steps)}
        require(np.array_equal(maps[:, 0], baseline[[base_rows[e] for e in ends]]),
                f"Identity dose differs from baseline: {run}")
        measured = counts(maps, labels, train, test)
        require(np.array_equal(measured, saved_counts), f"Archived endpoint counts/J mismatch: {run}")
        a = measured[[slot[left] for left, _ in pairs], 1:]
        b = measured[[slot[right] for _, right in pairs], 1:]
        add_threshold_grid(grid, a, b)
        digest, flips, doses = pair_digest(run, pairs, slot, maps, measured, masks, train, test)
        source = manifest["pair_table_reference"]["runs"][str(run)]
        require(len(pairs) * 32 == source["rows"] and digest == source["projected_sha256"],
                f"Historical numeric pair/dose rows differ: {run}")
        results.append(dict(run=run, points=len(steps), endpoints=len(ends), equal_pairs=len(pairs),
                            witness_pairs=len(doses), flip_coordinates=flips))
        changing_doses.extend(doses)
        if run == 1008:
            require(STEPS in pairs, "Cited steps do not form an equal-baseline pair")
            witness = witness_summary(maps[[slot[u] for u in STEPS]], labels, train, test)
    require(changing_doses and witness is not None, "No cited witness")
    totals = {key: sum(row[key] for row in results) for key in
              ("points", "endpoints", "equal_pairs", "witness_pairs", "flip_coordinates")}
    return dict(status="PASS", level="R1", by_run=results, totals=totals,
                endpoint_dose_maps=totals["endpoints"] * DOSES, pair_dose_rows=totals["equal_pairs"] * 32,
                threshold_grid_rows=verify_grid(grid),
                witness_pair_map_difference_doses_min_max=[min(changing_doses), max(changing_doses)],
                witness_pairs_in_runs_1008_and_1010=sum(r["witness_pairs"] for r in results
                                                        if r["run"] in (1008, 1010)),
                witness=witness)


if __name__ == "__main__":
    raise SystemExit(command("R1", verify))
