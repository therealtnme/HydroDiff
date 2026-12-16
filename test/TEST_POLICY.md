# Test integrity policy

Tests are evidence, not a green-check target. A small AST guard in `test/test_integrity.py` rejects empty test bodies and constant assertions (including `assert 1 == 1`); it is only a basic tripwire. Use this checklist for every new or changed test:

1. Name the behavior or defect it covers. Assert an observable contract that matters to users or training/inference correctness.
2. Show the test is sensitive: inject a plausible regression and confirm this exact test fails, or compare against an independent oracle or explicit negative control. Record the mutation/control and failing test in the change notes.
3. Keep the real code path under test. Mocks are for external boundaries and orchestration; never mock away the behavior being claimed. Add a real integration check for critical paths.
4. Do not treat import success, object existence, shape, finite loss, or code execution as proof of quality or capability. Those checks are useful only for the narrow contract they establish.
5. Fix seeds and hold relevant inputs/budgets constant. Test failure cases as well as successful cases. Avoid assertions that merely restate setup or are true by construction.
6. Do not add empty tests, unconditional assertions, swallowed exceptions, or unexplained skips/xfails. Do not weaken an assertion to make a regression pass.
7. Separate correctness tests from effectiveness experiments. Quality, realism, prompt adherence, speed, memory, and convergence need appropriate measurements; unit tests alone cannot validate them.

Before commit, run the targeted tests and the relevant full suite. Report exactly what each establishes and what remains unmeasured. See [`RESEARCH.md`](RESEARCH.md) for experimental evidence and limitations.
