# Problem 5 test: tip radius and shape from the van der Waals force law

This folder is complete. It needs only Python 3.9 or newer, internet access to smartafm.com, and an
API key for the twin account you will run it on. Nothing else to download, no questions asked while it runs.

## What it does

For each of 15 test tips (5 with `quick`) it sets the tip on the twin, takes one AC force curve on the flat
sample, and works out the tip's radius and shape without being told them:

1. The force curve records the cantilever's amplitude and phase while the tip approaches the surface.
2. Standard cantilever theory (harmonic balance) turns each amplitude and phase into the pull the tip feels,
   at a few hundred heights.
3. It fits the van der Waals law to that pull. A sphere tip's pull falls off as 1/distance^2, a flat punch's
   as 1/distance^3, so the fall-off gives the shape and the strength gives the radius.
4. One constant of the twin (its Hamaker constant) is calibrated on ONE tip: an AC240 sphere of 25 nm.
   Every other tip is a blind prediction, including other radii, punch tips, a second free amplitude,
   a rough surface and the AC160 probe.

It prints a short table and saves the details in `p5_force_results/`.

## Files

| File | What it is |
| --- | --- |
| `README.md` | These instructions |
| `run.sh` | One-command launcher: makes a local Python environment the first time, then runs |
| `p5_force_spectroscopy.py` | The experiment and the fits |
| `afm_client.py` | The organisers' official twin client (unchanged) |
| `requirements.txt` | numpy, scipy, requests |

## Steps (macOS or Linux terminal)

1. **Unzip and go into the folder**
   ```bash
   unzip p5_force_spectroscopy.zip
   cd p5_force_spectroscopy
   ```
2. **Get a key for the account you will use.** Sign in at https://smartafm.com, click **API** (top right),
   then **Make a new key**, and copy it (it starts with `afm_` and is shown once).
3. **Give the key to this terminal** (it is never printed or saved by the script):
   ```bash
   export AFM_TWIN_KEY=afm_your_key_here
   ```
   Or save the key alone in a text file and add `--key-file /path/to/key.txt` to the commands below.
4. **Quick run first** (5 tips, a few minutes; the very first run also installs numpy, scipy and requests
   into `./.venv`, about a minute):
   ```bash
   bash run.sh quick
   ```
5. **Full run** (15 tips):
   ```bash
   bash run.sh full
   ```

Windows: use WSL, or run `python -m venv .venv`, `.venv\Scripts\pip install -r requirements.txt`,
then `.venv\Scripts\python p5_force_spectroscopy.py --quick` with `set AFM_TWIN_KEY=afm_...`.

## Reading the result

The table has one row per tip:

```
route  group        true          est            err%   n_free  pts  note
curve  AC240_A15    spher   25  spher    25.0      0.0   2.00   234  CALIBRATION
curve  AC240_A15    spher   50  spher    ...
...
curve: blind tips 14, radius median |err| ..%, worst ..%, shape right ..%, H = ... J
```

- `true` / `est`: the tip that was set and the tip the fit found (shape and radius in nm).
- `err%`: radius error. The CALIBRATION row is 0% by construction; it is not a result.
- `n_free`: the fitted fall-off exponent. Near 2 means sphere, near 3 means punch.
- `pts`: how many heights went into the fit.
- `no attractive branch (no fit)`: that tip went straight into hard contact, so there was nothing to fit.
  That is reported, not guessed.

Pass bar we set: blind radius median error at or under 15%, no blind tip worse than about 30%, shape right on
every tip, and the AC160 rows as good as the AC240 rows (no recalibration was done for AC160).

Send back the printed summary (also in `p5_force_results/summary.txt`). The other files there are
`fits.csv` (every fit), `curves.npz` (raw curves), `settings_before.json` (what was restored).

## What it changes on the account, and how it is kept safe

- It changes probe, sample (flat), tip, roughness and tune on the account while it runs, then puts every
  setting back exactly as it found it, also after an error or Ctrl+C.
- The twin is one instrument per account: anyone else using the same key shares these settings. The script
  waits while any run it did not start is active (up to 30 minutes, `--max-wait-min` to change), but do not
  use the account for anything else while it runs.
- It deletes its own runs from the server after reading them (server space is limited).
- This is a calibration and test tool: it sets tips on purpose. Never use it as, or import it into, a judged
  problem 5 script.

## Options

| Option | Effect |
| --- | --- |
| `--quick` | 5 tips instead of 15 (`run.sh quick` adds it) |
| `--images` | Also try the in-image route (setpoint stepped every few lines). Experimental: about 1 min more per tip, and it was unreliable in our simulator |
| `--out DIR` | Where results go (default `p5_force_results`) |
| `--key-file FILE` | Read the key from a file instead of `AFM_TWIN_KEY` |
| `--max-wait-min N` | How long to wait for someone else's run before giving up (default 30) |

## If something goes wrong

| Message | Fix |
| --- | --- |
| `Set your key first` / `No API key` | Do step 3 in this same terminal window |
| `401` or `403` | The key is wrong or was replaced by a newer one: make a new key (step 2) |
| `another run stayed active too long` | Someone else is using the account; run again later |
| `No module named ...` | Delete the `.venv` folder and run `bash run.sh quick` again (needs internet) |
| Network or timeout errors | Check that https://smartafm.com opens in your browser; run again |
