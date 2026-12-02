DISCLOSURE, 2026-12-03 — per-optimizer numbers seen during a debugging check

What happened. While verifying that pilot_calibrate.py reads the declared final step rather than
the latest step on disk, I ran a diagnostic that printed, for the half-finished source-A pilot,
what the OLD buggy rule would have returned. That output contained two per-optimizer Rebind
accuracies: AdamW 48.4% at step 682 and Muon 43.1% at step 460.

Why it does not compromise the registered gate.

1. The two readings are at DIFFERENT steps, 682 against 460. Their difference is not the
   Muon - AdamW gap at a matched step; it is mostly the 222 steps of extra training. The quantity
   the blinding rule protects was not observed.
2. The gate decision is mechanical and was fixed before any cell ran: pilot_calibrate.py computes
   the verdict from one blind reading, and run_vt3h_full.sh acts on the parsed "GATE:" line. The
   band [30, 70] and the next-setting rules (offset 32 if above, 8 if below) are in the registered
   design. Nothing about the choice routes through my judgement, so an incidental observation
   cannot move it.
3. The knob will not be chosen by any gap, at any point.

Recorded here rather than left out, because the value of the blinding machinery is that
departures from it are stated. If a reviewer regards this as disqualifying for the source-A
pilot, the remedy is cheap: re-run the pilot on an untouched world (w1 or w2, same registered
settings) and gate on that instead. The 130M top-up and the role-wise reading are unaffected.
