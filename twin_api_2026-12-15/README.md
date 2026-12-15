# Twin API layer (15 Dec 2026, update 3)

**Update 3 (after reading the real twin):** the organisers' own client is in `official/afm_client.py`
(copied from https://smartafm.com/static/afm_client.py, unchanged except a header line), and the fake
was rewritten (v2) to mirror it: the twin's real setting names and ranges (`scan`, `params`, `force`,
`tune` groups; `drive_amp`, `setpoint_ac` in V, `gain` 0-100, `profile`, `probe`), Amplitude data in
metres, `force_curve()` returning a run whose `force_curve()` has the real column names. v1 is in `old/`.

| File | What it is |
|---|---|
| `official/afm_client.py` | The organisers' client (requests + numpy). Scored scripts use this: `Twin(url, key=os.environ["AFM_TWIN_KEY"])` |
| `fake_afm_client.py` | **Offline fake** of `afm_client.Twin` on our simulator v4 (same calls: `tune`, `image(hold=True)`, `run.lines`, `run.next`, `run.wait`, `run.stop`, `settings`, `set`, `schema`, `force_curve`). Fake-only: `Twin(seed=, hidden_gain_scale=, randomize=)` and `twin.truth()`. Hidden values: our Ki per twin gain unit (`hidden_gain_scale`, a GUESS of 40), drive per volt of free amplitude (AC240 0.1053 measured on the twin; AC160/AC55 GUESSED the same) |
| `../twin_probe_2026-12-15/backends.py` → `TwinBackend` | Our probe/fit/gate code on the twin through `afm_client.Twin`. The same class runs on the fake |
| `../problems_2026-12-15/twin_common.py` | Shared steps for the problem scripts: connect (real or fake), tune, amplitude sensitivity from a force curve, set the free amplitude, keep or choose the sample |

**Facts read on the real twin (15 Dec):** setpoint, gain, scan rate and drive all change between
held lines (`run.next(scan={...})`); there is no re-scan of one line. When the setpoint changes within one
image, the per-line feedback error is still computed against the image's first setpoint (a twin quirk
to report), so our scripts compute their own error from the Amplitude channel.

## Tested on the fake v1 (15 Dec, morning)

| Check | Result |
|---|---|
| The statement's own example (back off above 10 nN, `hold=True`) | runs line by line; TipCheck with AC240 at 54.5 nm free amplitude gives MaxForce 70–210 nN, similar to the ~100 nN in the statement's screenshot |
| `TwinBackend.calibrate_invols()` from an AC force curve | 54.6 nm/V vs hidden 54.5 nm/V |
| Day-1 gain-unit probe through the API, flat sample | our Ki per twin unit **40.9 vs hidden 40** (after a fix: the probe now lowers the gain when the step is already over at the first pixel) |
| Critical gain through the API vs `SimBackend` (same hidden instrument) | identical (304,437 and 32,000 on two instruments) |

## What we learned for the real twin

1. **No re-scan of one line in the API.** Our day-1 probes were built to re-scan one row. Through the API, every line moves to the next row. So run the **gain-unit probe on the twin's flat sample** (topography then cancels), and run the **critical-gain probe on a grating** (it needs steps to excite ringing; on the flat sample it can read far too high).
2. **Amplitude sensitivity:** `calibrate_invols()` reads it from the slope of an AC force curve. If `twin.settings()` reports it directly (the web page shows "Free amplitude 1 V = 54.5 nm"), compare the two.
3. **Names:** checked on the real twin on 15 Dec and used everywhere now (the drive is `drive_amp`, not `drive_amplitude`; a held run stops with `run.stop()`).
4. **Scan rate does change between lines** on the real twin (checked 15 Dec).

## Use

```python
import os, sys
sys.path.insert(0, "official"); from afm_client import Twin              # the real twin
twin = Twin(os.environ.get("AFM_TWIN_URL", "https://smartafm.com"), key=os.environ["AFM_TWIN_KEY"])
from fake_afm_client import Twin as FakeTwin                             # offline rehearsal
fake = FakeTwin(seed=0); fake.set(params={"probe": "AC240", "profile": "TipCheck"})
```
The API key goes in the environment variable `AFM_TWIN_KEY`, never in code.
