# Problem 4: self-tuning feedback (15 Dec 2026)

**Task (rubric):** choose the integral gain line by line so that the loop tracks steps without ringing, on an unseen sample. **Scored on** feedback error and trace–retrace over the image, and the number of lines needed to settle.

## Files

| File | What it does |
|---|---|
| `gain_tuner.py` | The rule (`GainTuner`), numpy only |
| `run_p4.py` | The entry script on the twin API (`--fake` runs it on our offline fake twin) |
| `gain_study.py` | How error and trace–retrace change with the gain as a fraction of the critical (ringing) gain |
| `eval_p4.py` | Evaluation in simulator v4: 32 random instruments and samples (all three probes, all sample types, 200 nm–2 µm), 32-line images |

## The rule

A line search on log(gain), stopped **before** the loop rings:
1. Line 0 at the start gain, line 1 one step higher.
2. Keep raising the gain while the line's score (feedback error + trace–retrace, each scaled by its line-0 value) improves: ×2.5 when it improved a lot, else ×1.6.
3. If the first step up made things worse, the start gain was already too high: search downward instead.
4. Stop at the first sign of the top (score improves by less than 10 %, trace–retrace grows by 20 %, or ringing doubles). Every line is a new row of the sample, so one more line at the same gain confirms the sign. Then hold at the gain with the best mean score.
5. While holding, cut the gain by ×0.7 if ringing comes back (at most 3 times).

**Why it stops before ringing:** a first version found the limit by letting the loop ring once. That single line cost 100–300× in trace–retrace and dominated the image mean.

## Results in the simulator (32 worlds)

The benchmark is a **hand-tuned fixed gain** at 0.3 × the critical gain, which needs the critical gain to be known in advance. Values are ratios to it (1.00 = as good; lower is better), median [worst].

| Start gain | Staying at the start gain | Our tuner | Lines to settle |
|---|---|---|---|
| 0.2 × critical (sensible default) | 1.45 [1.8] | **1.02 [2.2]** | **4** [5] |
| 0.02 × critical (far too low) | 12.6 [16.0] | **1.89 [9.9]** | 8 [10] |
| 1.0 × critical (rings from the start) | 12.3 [639] | **7.3 [246]** | 5.5 [19] |

*Score = feedback error + trace–retrace, mean over all 32 lines, settling included.*

**Weak spots:** a start gain that already rings costs a lot in the first lines. Samples whose rows differ strongly (TipCheck) can stop the climb early. Dividing by each line's slope did not help, because ringing inflates the slope.

## On the fake twin (run_p4.py --fake, 32 lines, start gain 20)

It settled in 4–7 lines on AC240, AC160 and AC55, each with a grating and with TipCheck.

## Open questions for the organisers

- How are "lines to settle" counted?
- What start gain does the judging use?
