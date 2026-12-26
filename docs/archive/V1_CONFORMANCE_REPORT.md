# Historical local conformance evidence

> This report belongs to the historical Phase 25 snapshot named below. It is not the current candidate result. Use [`CURRENT_STATUS.md`](CURRENT_STATUS.md) and [`RELEASE_QUALIFICATION.md`](RELEASE_QUALIFICATION.md) for current evidence.

Subject source c002a11fc8fad4e5154248ac5d5fe055db25fb04. The Phase 25 runner records the executable digest, command, exit status and output in verification/phase25/linux.json. Its overall exit was 1. Linux Python 3.12.14 ran the probes. The available Phase 17 mn reported 0.4.0-dev.2. A successful process exit on --version failed the identity gate.

| Probe | Result |
|---|---|
| Inline documentation | Four complete programs passed check and run |
| Execution and bytecode | 29 inputs, 116 interpreter/VM comparisons, 96 compiled images |
| Projects and AD | Five bilingual project fixtures; 24 scalar and six tensor coordinates |
| Checkpoint replay | Three optimizers, two backends, full and resumed checkpoints matched. See verification/phase25/training.txt. |
| Experimental Python tools | Seven package and seven inference tests passed |
| Candidate Cargo checks | NOT EXECUTED for this historical Phase 25 snapshot | Current `0.4.0-dev.3` local checks are recorded in `CURRENT_STATUS.md` and `RELEASE_QUALIFICATION.md`. |
| Platform qualification | Current-source binary, fuzzing, sanitizers and independent builds outstanding |

To replay, supply the executable explicitly to scripts/release/phase25_probe.py along with the output JSON path. For training run python3 scripts/phase15_training.py /path/to/mn-train. Passing local probes is one input to the decision in V1_RELEASE_READINESS.md.
