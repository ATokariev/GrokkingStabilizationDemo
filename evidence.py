"""Shared input contract and comparisons for modular-addition evidence v1."""
import hashlib
import json
import re
import sys
from zipfile import BadZipFile
from pathlib import Path

try:
    import numpy as np
except ImportError:
    print(json.dumps({"status": "FAIL", "error": "NumPy is required; see README.md."}))
    raise SystemExit(1)

ROOT = Path(__file__).resolve().parent
RUNS = (1006, 1007, 1008, 1009, 1010)
P, HIDDEN = 97, 128
N, TRAIN_N = P * P, 4704
DOSES = 33
STEPS = (26000, 28500)
TRAIN_MIN, TEST_MIN = 4657, 4470


class VerificationError(Exception):
    def __init__(self, message, details=None):
        super().__init__(message)
        self.details = details


def require(test, message):
    if not test:
        raise VerificationError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load_json(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def integrity():
    required = {
        "README.md", "CITATION.cff", "requirements.txt", "provenance.json",
        "verify_r1.py", "verify_r2.py", "evidence.py", "expected/r1.json",
        "expected/r2.json", "reference/threshold-grid.csv",
        ".gitattributes", "LICENSES/MIT.txt", "LICENSES/CC-BY-4.0.txt",
    }
    for run in RUNS:
        required.update(f"data/{run}/{name}.npz" for name in ("baseline", "interventions", "masks"))
    required.update(f"data/1008/weights-{step}.npz" for step in STEPS)
    index = ROOT / "SHA256SUMS.txt"
    require(index.is_file(), "Missing SHA256SUMS.txt")
    entries = {}
    for line in index.read_text(encoding="ascii").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  (.+)", line)
        require(match is not None, "Malformed checksum entry")
        digest, name = match.groups()
        require(name in required and name not in entries, f"Unknown/duplicate checksum entry: {name}")
        entries[name] = digest
    require(set(entries) == required, "Incomplete checksum index")
    for name, digest in entries.items():
        path = ROOT / name
        require(path.is_file() and path.resolve().is_relative_to(ROOT), f"Missing or external file: {name}")
        require(sha(path.read_bytes()) == digest, f"SHA-256 mismatch: {name}")
    manifest = load_json("provenance.json")
    require(manifest["format"] == "dev-exp7-evidence/1", "Unknown evidence format")
    originals = manifest["unmodified_assets"]
    require(set(originals) == {n for n in required if n.startswith(("data/", "reference/"))},
            "Incomplete source mapping")
    for name, anchor in originals.items():
        require(entries[name] == anchor["sha256"] and (ROOT / name).stat().st_size == anchor["bytes"],
                f"Source identity mismatch: {name}")
    return manifest


def derived_seed(master, *fields):
    payload = "|".join(map(str, ("SCGA-SEED-V1", master, *fields))).encode("ascii")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % (1 << 63)


def ranked(prefix, seed, length):
    def key(i):
        raw = f"{prefix}|{seed}|{i}".encode("ascii")
        return hashlib.sha256(raw).digest(), i
    return sorted(range(length), key=key)


def domain(contract):
    require((contract["prime"], contract["train_size"], contract["test_size"]) == (P, TRAIN_N, N - TRAIN_N),
            "Domain or split size mismatch")
    require(contract["thresholds"] == {"train": TRAIN_MIN, "test": TEST_MIN}, "Verdict contract mismatch")
    require(contract["architecture"] == [2 * P, HIDDEN, P] and contract["nonzero_doses"] == [1, 32],
            "Architecture or dose contract mismatch")
    require([r["run"] for r in contract["runs"]] == list(RUNS), "Run set mismatch")
    master = int(contract["master_seed"])
    split_seed = derived_seed(master, "split")
    order = ranked("SCGA-SPLIT-V1", split_seed, N)
    train = np.array(sorted(order[:TRAIN_N]), dtype="<i8")
    test = np.array(sorted(order[TRAIN_N:]), dtype="<i8")
    require(sha(train.tobytes() + test.tobytes()) == contract["split_sha256"], "Split mismatch")
    indices = np.arange(N, dtype=np.int64)
    labels = ((indices // P + indices % P) % P).astype(np.uint8)
    return labels, train, test


def arrays(name, keys):
    with np.load(ROOT / name, allow_pickle=False) as z:
        require(len(z.files) == len(keys) and set(z.files) == set(keys), f"Unexpected arrays in {name}")
        return {k: z[k] for k in keys}


def array_contract(a, dtype, shape, name):
    require(a.dtype.str == dtype and a.shape == tuple(shape), f"Wrong dtype or shape: {name}")


def load_run(contract, run):
    root = f"data/{run}"
    baseline = arrays(root + "/baseline.npz", ("updates", "predictions"))
    stored = arrays(root + "/interventions.npz", ("updates", "doses", "predictions", "counts", "realized_masks"))
    mask_file = arrays(root + "/masks.npz", ("permutation", "masks"))
    row = next(r for r in contract["runs"] if r["run"] == run)
    master = int(contract["master_seed"])
    require(derived_seed(master, "calib-train", run) == int(row["training_seed"]), "Training seed mismatch")
    mask_seed = derived_seed(master, "calib-mask", run, 0)
    require(mask_seed == int(row["mask_seed"]), "Mask seed mismatch")
    perm = ranked("SCGA-MASK-PERM-V1", mask_seed, HIDDEN)
    masks = np.ones((DOSES, HIDDEN), dtype="<f4")
    for k in range(1, DOSES):
        masks[k, perm[:k]] = 0
    array_contract(mask_file["permutation"], "<i8", (HIDDEN,), "unit order")
    array_contract(mask_file["masks"], "<f4", masks.shape, "masks")
    array_contract(stored["realized_masks"], "<f4", masks.shape, "evaluation masks")
    require(mask_file["permutation"].tolist() == perm and masks.tobytes() == mask_file["masks"].tobytes()
            and masks.tobytes() == stored["realized_masks"].tobytes(), f"Mask mismatch: {run}")
    steps = baseline["updates"].tolist()
    ends = stored["updates"].tolist()
    array_contract(baseline["updates"], "<i8", (163,), "baseline step indices")
    array_contract(stored["updates"], "<i8", (len(ends),), "endpoint indices")
    array_contract(stored["doses"], "<i8", (DOSES,), "dose indices")
    require(steps == contract["steps"] == sorted(set(steps)), f"Baseline grid mismatch: {run}")
    require(ends == sorted(set(ends)) and set(ends).issubset(steps), f"Invalid endpoint grid: {run}")
    require(stored["doses"].tolist() == list(range(DOSES)), f"Doses mismatch: {run}")
    base = baseline["predictions"]
    maps = stored["predictions"]
    array_contract(base, "|u1", (len(steps), N), "baseline predictions")
    array_contract(maps, "|u1", (len(ends), DOSES, N), "intervention predictions")
    array_contract(stored["counts"], "<i8", (len(ends), DOSES, 3), "archived counts")
    require(len(ends) > 0 and base.max() < P and maps.max() < P, f"Invalid class/endpoint: {run}")
    return steps, base, ends, maps, masks, stored["counts"]


def counts(maps, labels, train, test):
    a = np.count_nonzero(maps[..., train] == labels[train], axis=-1)
    b = np.count_nonzero(maps[..., test] == labels[test], axis=-1)
    return np.stack((a, b, (a >= TRAIN_MIN) & (b >= TEST_MIN)), axis=-1)


def partition_hamming(left, right, train, test):
    diff = left != right
    return np.stack([np.count_nonzero(diff[..., part], axis=-1) for part in (train, test)], axis=-1)


def witness_summary(pair_maps, labels, train, test):
    left, right = pair_maps
    all_counts = counts(pair_maps, labels, train, test)
    dist = partition_hamming(left, right, train, test)
    selected = all_counts[:, 23, :]
    thresholds = np.arange(test.size + 1)
    decisions = (selected[:, 0, None] >= TRAIN_MIN) & (selected[:, 1, None] >= thresholds)
    interval = thresholds[decisions[0] != decisions[1]].tolist()
    return {
        "run": 1008, "steps": list(STEPS), "dose": 23,
        "baseline_errors": [int(np.count_nonzero(m[0] != labels)) for m in pair_maps],
        "baseline_hamming": int(dist[0].sum()),
        "counts": [dict(zip(("train", "test", "J"), map(int, row))) for row in selected],
        "hamming_train": int(dist[23, 0]), "hamming_test": int(dist[23, 1]),
        "hamming_total": int(dist[23].sum()),
        "test_threshold_interval_inclusive": [interval[0], interval[-1]] if interval else [],
        "hamming_by_dose": dist.sum(axis=-1).tolist(),
        "J_by_dose": all_counts[:, :, 2].T.tolist(),
    }


def command(level, verify):
    try:
        result = verify(integrity())
        expected = load_json(f"expected/{level.lower()}.json")
        if result != expected:
            raise VerificationError("Computed result differs from the published reference",
                                    {"computed": result, "expected": expected})
    except (VerificationError, BadZipFile, EOFError, OSError, ValueError, KeyError, IndexError, TypeError, StopIteration) as exc:
        result = {"status": "FAIL", "level": level, "error": str(exc)}
        if isinstance(exc, VerificationError) and exc.details is not None:
            result["details"] = exc.details
    sys.stdout.buffer.write((json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8"))
    return 0 if result["status"] == "PASS" else 1
