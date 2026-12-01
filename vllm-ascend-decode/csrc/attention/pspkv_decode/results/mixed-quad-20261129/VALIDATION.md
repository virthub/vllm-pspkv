# Validation receipt

CPU protocol and Graph tests were executed with `.venv/bin/python` against:

- tests/ut/ops/test_pspkv_mixed.py: 18 passed
- tests/ut/ops/test_pspkv_mixed_cube_graph.py: 7 passed
- tests/ut/ops/test_pspkv_decode_graph.py: 4 passed
- tests/ut/_tools/test_pspkv_mixed_opt_summary.py: 8 passed
- tests/ut/_tools/test_pspkv_benchmark_validity.py: 7 passed
- tests/ut/_tools/test_pspkv_model_summary.py: 8 passed
- tests/ut/_tools/test_pspkv_prefill_candidate.py: 4 passed

The pytest repository conftest could not collect because uvloop was unavailable;
these unittest entry points were run directly. Raw CPU receipts are in cpu/.
Ruff check and format checks passed for changed runtime/benchmark Python files;
bash syntax checks passed for the benchmark launcher and task controllers.

NPU checks, exact comparisons, replay mutations, model validity, quality token/NLL
checks, source hashes and independent library hashes are recorded in verification.json,
diagnostics/, main/, quality/ and scripts/. Failed attempts are preserved separately.

From this result directory, run `sha256sum -c --quiet SHA256SUMS`.
From the plugin root, run `sha256sum -c --quiet csrc/attention/pspkv_decode/results/mixed-quad-20261129/SOURCE_SHA256SUMS`.
