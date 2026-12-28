# Bring a paired trace

Use JSON Lines, one pair per line. See [three synthetic pairs](../examples/traces.ndjson). Token arrays must contain only generated IDs, with identical tokenizer, decoding settings, prompt, stopping policy and cap. Include EOS consistently. A difference in length counts at the first unmatched position. Keep unobserved truncation out of these comparisons.

```json
{"model":"toy","id":"A","restore_after":2,"base":[1,2,3,4,5],"copy":[1,2,3,4,5],"pulse":[1,2,3,4,6],"back":[1,2,3,4,5],"base_ok":true,"pulse_ok":false}
```

| Field | Meaning |
| --- | --- |
| model, id | Printable strings up to 160 characters. Each pair of labels must be unique. |
| restore_after | Positive count of tokens selected before the first restored read. |
| base, copy | Reference and a repeat control. Supply an actual repeat to detect instability. |
| pulse | Output after a temporary intervention followed by restoration of old slots. |
| full | Optional sustained perturbed prefix. Must agree with pulse through restoration. |
| back | Optional trace after also replacing intervening writes with clean ones. |
| base_ok, pulse_ok | Optional pair of boolean scores from the same external grading rule. |
| tied | Optional boolean for a top-score tie in either arm at divergence. With no flag, a zero clean margin at the first changed token establishes a tie. A positive clean margin alone leaves the other arm unknown. |
| signal | Optional consecutive measurements with step, linf, margin and flip as in [the protocol](method.md). Stop at the first unequal token. |
| old_kv_linf, new_kv_linf | Optional nonnegative maxima of absolute KV differences at restoration. |

A case is eligible when its control matches, both paths continue beyond restoration, and their generated IDs match up to and including the boundary. A difference immediately after the boundary has delay +1. A window of length *w* misses exactly those observed divergences with delay greater than *w*. Scores count only eligible pairs. The clean replacement fraction includes only eligible divergent pairs with a replacement trace.

Supply unrounded margins. If a recorded zero margin at an eligible first divergence contradicts an explicit `"tied": false`, the reader rejects the record.

```sh
kvretrace audit examples/traces.ndjson --window 2 --fail-on missed
kvretrace audit examples/traces.ndjson --window 3 --fail-on missed
```

The first command exits 1 and the second exits 0. Use `-` to read stdin. Use fresh filenames for `--json` and `--html`. Files will not be overwritten.

| Exit | Meaning |
| --- | --- |
| 0 | Report written or displayed. If a gate was requested, none of its monitored events were observed. |
| 1 | `--fail-on divergence`, `missed` or `loss` observed at least one selected event. |
| 2 | Invalid input, environment or command. |
| 3 | Inconclusive gate. At least one model has unstable controls or no eligible pairs, or a loss gate lacks some eligible scores. |

A gate covers the eligible subset only. Review ended and already-diverged counts, especially if you change the generation cap. A clean window does not guarantee future agreement.

```python
from pathlib import Path
from kvretrace import audit, render_html
import json

rows = [json.loads(line) for line in Path("examples/traces.ndjson").read_text().splitlines()]
result = audit(rows, window=2)
print(result["total"])
Path("report.html").write_text(render_html(result), encoding="utf-8")
```

The live probe does not grade answers. Keep `--save-trace` output private. Token IDs can reveal text. Reports omit token arrays but retain user-provided labels and numerical measurements. Do not put private information in labels. No reports or traces are uploaded by KV Retrace.
