# ARC3 Evidence Recovery

Current execution: `bingdongni/arc3-evidence-recovery`, version 2.

The complete submission notebook is in `notebook/arc3-evidence-recovery.ipynb`.
Version 1 was terminated by the platform as `CANCEL_ACKNOWLEDGED` without an
output file or diagnostic log. Version 2 was pushed from the same verified
notebook, with no algorithm or configuration change, and was also terminated
without output. The account quota endpoint reports GPU `timeUsed` above the
`21600s` allowance, `timeReserved=0s`, and refresh at
`2026-10-10T00:00:00Z`; this is the observed reason for the cancellations.
The v2 source and `NvidiaRtxPro6000`/offline metadata remain verified. Keep v2
pending and do not upload another version until the quota refreshes.

Local verification completed:

- Eight evidence-memory boundary tests passed.
- The complete schedule/evidence patch combination applied to the real source.
- The real Agent imported and rendered the evidence prompt.
- The real subprocess Python tool queried prior evidence and refreshed after an action.
- The real Agent-to-tool dispatch completed successfully.
- Notebook schema and all transformed executable cells compiled.
- A dense 1000-transition CPU stress check took 11.48 seconds to index,
  0.0048 seconds for a regional query, and 0.0034 seconds for an unchanged refresh.

The preview uses two demo environments (`ft09`, `ls20`) to verify integration.
Competition mode uses every gateway environment, a single pass, level-only
reset semantics and a notebook-start-based soft deadline at 31800 seconds.
Mounted model assets and serving configuration remain those of the validated
Flash-Next deployment. No large competition data or model was downloaded locally.

A direct queued-version submission attempt returned HTTP 400:
`Did not find provided Notebook Output File`.
The platform still reported one available daily submission afterward.
This was a rejected precondition check, not an accepted competition submission.

The active thread heartbeat `arc3` continues this execution every 15 minutes.
It should remain quiet while the queue is unchanged, validate actual execution
artifacts on completion, submit version 2, and follow scoring.

Commands, executed in this directory:

```powershell
python -B operations.py status
python -B operations.py fetch
python -B check_output.py
python -B operations.py submit --version 2
python -B operations.py submissions
```

`submitted.json` is written only after an accepted submission or confirmation of
an existing submission. Submission calls include duplicate protection.
`output_check.json` records actual hardware, code hashes, actions and format checks.
Previous research gates are historical records, not a ban on the user's newly
authorized execution and submission.
