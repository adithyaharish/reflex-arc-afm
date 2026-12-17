# Problem 5 on the real twin: "fold and fit" tip estimation on lamellar gratings

Self-contained. Needs Python 3.9+, internet access to https://smartafm.com, and an API key for the
account you run it on. Everything runs against the real twin; nothing is simulated.

## What it tests

Each test image: the script sets a known tip (random radius 3-80 nm, half-angle 8-40 deg, sphere or punch)
and a random lamellar grating (pitch, depth, duty, sidewall, and for half the images a groove slant of
1-6 deg), scans one 256 x 32 image at a random size (0.5, 1 or 2 um, so pixels of 2 to 7.8 nm), and reads
Height (trace and retrace) and Truth. It then estimates the tip three ways and scores each against the
tip it set:

| Estimate | What it uses | Purpose |
| --- | --- | --- |
| baseline | lines averaged, fit at the native pixels | today's usual approach |
| fold | every pixel placed at its own position along the grating (sub-pixel), exact tip-dilation fit | the new method, blind (Height only) |
| semi-oracle | grating shape from Truth, only the tip fitted | shows whether the twin images exactly as tip dilation; its bias is the correction to apply |

A punch's radius cannot be seen on a lamellar grating (its flat end shifts every wall exactly like a
different duty cycle), so punch radius is not scored; punch images still test the shape call.
Half-angle is scored only where the grating wall is steeper than the tip flank.

## Steps

```bash
unzip p5_fold_test.zip
cd p5_fold_test
export AFM_TWIN_KEY=afm_your_key_here     # never printed or saved
bash run.sh quick                         # 6 images, about 10 minutes (first run also installs numpy, scipy, requests)
bash run.sh full                          # 15 images, about 25 minutes
```
Each image takes about 1-2 minutes on the twin. Progress prints one line per image.

## Reading the result

The last lines are the summary, for example:
```
   base: sphere R median |err| ..% (bias ..%, worst ..%), shape right ..%, half-angle median |err| .. deg
   fold: ...
 oracle: ...
```
- fold better than baseline: the sub-pixel folding helps on the real twin.
- oracle close to the true tip: the twin images exactly like tip dilation, so the fold method's model is right.
- oracle with a steady bias (for example +20%): the twin adds an offset; that number is the correction.
Our bar: fold sphere-radius median error at or under 15%, shape right on spheres, half-angle within 5 deg
where observable.

Send back the summary (also in `p5_fold_results/summary.txt`). `results.csv` has every case;
`caseNN.npz` keeps each image (Height trace and retrace, Truth) on your disk for re-analysis without the twin.

## Safety on the account

It changes probe (AC240), sample (lamellar), tip and tune while it runs, then restores every setting,
also after an error or Ctrl+C. It waits while any run it did not start is active, deletes its own runs,
and is a practice tool: it sets tips and reads Truth, so never use it as a judged script.

## If something goes wrong

| Message | Fix |
| --- | --- |
| `Set your key first` / `No API key` | export AFM_TWIN_KEY in this terminal |
| `401` / `403` | key wrong or replaced: make a new key on the API page |
| `case N: failed (...)` | that image is skipped; the rest go on. Send the message back |
| `another run stayed active too long` | someone else is using the account; try later |
