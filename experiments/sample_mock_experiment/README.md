# MOCK / NOT REAL PROVIDER EVIDENCE

Sample output of `python -m benchmarks.runner --strategy research --mock --seed 42`. The "models" are a seeded simulator: no provider was called,
there are no request IDs, no tokens and no costs. Accuracy figures here say nothing about any real model. Its only use is to show the file
layout and to let the verifier run without API keys:

    python -m evaluation.verify_experiment --experiment experiments/sample_mock_experiment

`provider_request_evidence.csv` and `provider_attempt_ledger.jsonl` hold a header and no calls, on purpose: a mock run makes no provider
requests, and the verifier fails a mock run that carries provider IDs or ledger calls.

The `Verify experiment artifacts` workflow runs this check on every folder under `experiments/`. A passing check means the files agree with each
other and with the dataset and its test-set lock; it does not make a mock run evidence of anything.

