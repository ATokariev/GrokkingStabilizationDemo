"""R2: recompute both published checkpoints on CPU, using two split batches."""
import os
import sys

# Set the thread policy before NumPy initializes its BLAS library.
for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "4"
sys.dont_write_bytecode = True
from evidence import (DOSES, HIDDEN, N, P, STEPS, VerificationError, array_contract, arrays, command,
                      counts, domain, load_run, np, partition_hamming, require, witness_summary)


def forward(step, masks, train, test):
    names = ("hidden_linear.weight", "hidden_linear.bias", "output_linear.weight", "output_linear.bias")
    weights = arrays(f"data/1008/weights-{step}.npz", names)
    shapes = ((HIDDEN, 2 * P), (HIDDEN,), (P, HIDDEN), (P,))
    for name, shape in zip(names, shapes, strict=True):
        array_contract(weights[name], "<f4", shape, name)
        require(np.isfinite(weights[name]).all(), f"Nonfinite weights: {step}/{name}")
    w1, b1, w2, b2 = (weights[name] for name in names)
    output = np.empty((DOSES, N), dtype=np.uint8)
    for part in (train, test):
        x = np.zeros((len(part), 2 * P), dtype=np.float32)
        row = np.arange(len(part))
        x[row, part // P] = 1
        x[row, P + part % P] = 1
        hidden = np.maximum(x @ w1.T + b1, np.float32(0))
        for k, mask in enumerate(masks):
            activations = hidden if k == 0 else hidden * mask
            logits = activations @ w2.T + b2
            require(hidden.dtype == np.float32 and logits.dtype == np.float32 and np.isfinite(logits).all(),
                    f"Invalid float32 result: {step}, dose {k}")
            output[k, part] = np.argmax(logits, axis=1)
    return output


def verify(manifest):
    contract = manifest["contract"]
    labels, train, test = domain(contract)
    steps, base, ends, maps, masks, recorded = load_run(contract, 1008)
    ix = [ends.index(u) for u in STEPS]
    archived = maps[ix]
    generated = np.stack([forward(u, masks, train, test) for u in STEPS])
    historical_counts = recorded[ix]
    require(np.array_equal(counts(archived, labels, train, test), historical_counts),
            "Historical counts disagree with archived maps")
    new_counts = counts(generated, labels, train, test)
    new_h = partition_hamming(*generated, train, test)
    archived_h = partition_hamming(*archived, train, test)
    base_reference = base[[steps.index(u) for u in STEPS]]
    diff = generated != archived
    measures = dict(map_class_differences=int(diff.sum()),
                    count_or_J_mismatches=int(np.count_nonzero((new_counts != historical_counts).any(axis=-1))),
                    hamming_mismatches=int(np.count_nonzero((new_h != archived_h).any(axis=-1))),
                    baseline_reference_mismatches=int(np.count_nonzero(generated[:, 0] != base_reference)))
    if any(measures.values()):
        changes = []
        for j, step in enumerate(STEPS):
            for k in range(DOSES):
                ids = np.flatnonzero(diff[j, k])
                if len(ids) or np.any(new_counts[j, k] != historical_counts[j, k]):
                    changes.append({"step": step, "dose": k, "index_archived_computed":
                                    [[int(i), int(archived[j, k, i]), int(generated[j, k, i])] for i in ids],
                                    "counts_archived": historical_counts[j, k].tolist(),
                                    "counts_computed": new_counts[j, k].tolist()})
        raise VerificationError("Numerical discrepancy", dict(**measures, maps=changes,
                                hamming_archived=archived_h.tolist(), hamming_computed=new_h.tolist(),
                                baseline_diff_indices=[np.flatnonzero(generated[j, 0] != base_reference[j]).tolist()
                                                       for j in range(len(STEPS))]))
    return dict(status="PASS", level="R2", run=1008, steps=list(STEPS), doses=list(range(DOSES)),
                maps_compared=len(STEPS) * DOSES, class_predictions_compared=int(generated.size),
                **measures, witness=witness_summary(generated, labels, train, test))


if __name__ == "__main__":
    raise SystemExit(command("R2", verify))
