# ADEPT Agent Guide

See [CLAUDE.md](CLAUDE.md) for solver architecture, `ergoExo` / `adept.core` boundaries, Pint units, branch naming, and documentation conventions.

## Review guidelines

Prioritize concrete bugs, regressions, physics or unit-handling errors, violations of existing `ergoExo` / `adept.core` contracts and invariants, and unnecessary duplication where an existing helper or pattern fits.

### Postprocessing and diagnostics

Assess postprocessing whenever a PR adds or changes a solver, simulation workflow, training/optimization loop, diagnostics, output data, or result persistence. Unrelated documentation, tooling, or CI changes do not require new postprocessing.

- **Scientifically useful outputs:** When extending a solver to a new class of physical problems, verify users can obtain scientifically useful results for that problem—not merely run the solver or observe completion. Check that existing diagnostics actually cover the new capability.
- **Reachable postprocessing path:** Trace the affected simulation outputs to the appropriate plots, derived metrics, and saved artifacts. Require an implemented, reachable postprocessing path (either added in the PR or already compatible with the changed workflow). Do not demand duplicate code or output types that have no scientific purpose for the change.
- **Justified omissions:** If applicable postprocessing is omitted, require a concrete, technically reasonable explanation of why it is unnecessary or deferred, the resulting limitation, and how users can inspect the affected results. A bare assertion, TODO, or "training loop" label is not sufficient justification, and development speed alone does not justify a new simulation capability with no usable outputs. Deferring expensive plots can be reasonable when meaningful results are still returned or saved and a usable analysis path exists.
- **Training/optimization opt-out:** Training and optimization workloads may opt out of expensive plotting, metrics, or artifact writing in the hot loop, but postprocessing must remain accessible through an explicit option or callable path. Verify that opting out avoids those costs and that opting in consumes the relevant outputs using existing repository patterns.
- **Blocking criteria:** Treat a missing required postprocessing capability without a reasonable justification, a broken postprocessing path, or a missing opt-in path for training as a blocking finding when supported by the code. Missing test evidence alone is a validation gap, not proof that postprocessing is absent or broken.
