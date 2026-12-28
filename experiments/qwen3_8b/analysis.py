"""Supplementary, prompt-paired estimates for the recorded Qwen3-8B panel."""

from collections import Counter

from kvretrace import recorded_panel


def estimate(deltas):
    """Resample one complete prompt at a time via its observed contrast."""
    import numpy as np

    values, counts = np.unique(deltas, return_counts=True)
    draws = np.random.default_rng(20261229).multinomial(
        len(deltas), counts / len(deltas), size=100_000
    )
    lo, hi = np.quantile((draws * values).sum(axis=1) / len(deltas), [0.025, 0.975])
    return f"{100 * np.mean(deltas):+.2f} pp (95% percentile interval {100 * lo:+.2f}, {100 * hi:+.2f})"


def main():
    pairs = recorded_panel()["cases"]
    groups = list(zip(pairs[::2], pairs[1::2], strict=True))
    assert all(a["id"] == b["id"] and (a["bits"], b["bits"]) == (4, 8) for a, b in groups)
    for other in ("FF", "BF"):
        deltas = [
            sum(
                int(c["first"][other] is not None) - int(c["first"]["BB"] is not None)
                for c in group
            )
            / 2
            for group in groups
        ]
        print(
            other,
            "minus BB",
            estimate(deltas),
            "prompt deltas",
            dict(sorted(Counter(deltas).items())),
        )
    print(
        "Larger INT4 new-write error", sum(a["new_kv_linf"] > b["new_kv_linf"] for a, b in groups)
    )
    print(
        "Only INT8 split under BB",
        sum(a["first"]["BB"] is None and b["first"]["BB"] is not None for a, b in groups),
    )

    timing = Counter()
    for c in pairs:
        bb, ff = c["first"]["BB"], c["first"]["FF"]
        if bb is None:
            continue
        tied = 0 in c["BB_gaps"][-1][:2]
        if ff is None:
            # When FF stays together, check if it had already left the BB history.
            earlier = any(
                step is not None and step < bb for step in (c["clean_change"], c["pulse_change"])
            )
            outcome = "no FF split, changed prefix" if earlier else "no FF split, same prefix"
        else:
            outcome = "earlier" if ff < bb else "later" if ff > bb else "same step"
        timing[("tie" if tied else "unique", outcome)] += 1
    for key, count in sorted(timing.items()):
        print(*key, count)


if __name__ == "__main__":
    main()
