# Experiment verification

**MOCK / NOT REAL PROVIDER EVIDENCE**

- Verdict: **PASSED**
- Experiment: `sample-mock-001` (`experiments/sample_mock_experiment`)
- Mode: mock

| Status | Check | Detail |
|---|---|---|
| PASS | artifacts readable | benchmark_results.json, experiment_manifest.json |
| PASS | sha256 of benchmark_results.json |  |
| PASS | sha256 of benchmark_metadata.json |  |
| PASS | sha256 of benchmark_summary.md |  |
| PASS | sha256 of benchmark_comparison.csv |  |
| PASS | sha256 of provider_request_evidence.csv |  |
| PASS | sha256 of provider_attempt_ledger.jsonl |  |
| PASS | manifest lists benchmark_results.json |  |
| PASS | manifest lists benchmark_metadata.json |  |
| PASS | manifest lists provider_attempt_ledger.jsonl |  |
| PASS | predictions_hash |  |
| PASS | configuration_hash |  |
| PASS | seed equal in manifest and metadata |  |
| PASS | experiment_id present and equal |  |
| PASS | evidence_class matches execution_mode |  |
| PASS | mock label |  |
| PASS | config_fingerprint equals the hash of the configuration snapshot |  |
| PASS | manifest and results carry the same configuration |  |
| PASS | configuration snapshot agrees on execution_mode |  |
| PASS | configuration snapshot agrees on seed |  |
| PASS | configuration snapshot agrees on dataset checksum |  |
| PASS | configuration snapshot agrees on dataset version |  |
| PASS | configuration snapshot agrees on test fingerprint |  |
| PASS | configuration snapshot agrees on strategies |  |
| PASS | configuration snapshot agrees on include_image |  |
| PASS | artifact has dataset manifest |  |
| PASS | artifact has test fingerprint |  |
| PASS | artifact has ground truth reference |  |
| PASS | artifact has raw predictions |  |
| PASS | artifact has usage and cost evidence |  |
| PASS | artifact has evaluation report |  |
| PASS | artifact has evaluator version |  |
| PASS | dataset hash recomputed from the files | c66b04faad632387 |
| PASS | dataset hash equals the dataset's own manifest |  |
| PASS | ground truth records match the questions and use only allowed methods | 211 records |
| PASS | split manifest equals the splits in the question files | ids and hashes recomputed |
| PASS | every question is in exactly one split |  |
| PASS | the experiment ran on the recorded splits |  |
| PASS | the experiment ran on this test set |  |
| PASS | the test set is the locked one | 95226ad304e2c952 |
| PASS | test lock history is coherent | 1 entry |
| PASS | the experiment manifest records this lock |  |
| PASS | fitted state unchanged by validation and test scoring | 9 strategies |
| PASS | image benchmark used test images only |  |
| PASS | question ids unique |  |
| PASS | ground truth fields present |  |
| PASS | split counts equal the dataset files |  |
| PASS | image question count |  |
| PASS | verification breakdown equals the ground truth file |  |
| INFO | label verification | no scored question is independently verified: {'author_asserted': 211}. Accuracy rests on labels nobody else checked |
| PASS | no identical question text across splits |  |
| PASS | single: no duplicated predictions |  |
| PASS | single: only test-split questions |  |
| PASS | single: every test question has a prediction |  |
| PASS | single: split of each prediction equals the dataset's |  |
| PASS | single: ground truth and category equal the dataset |  |
| PASS | single: 'correct' recomputed from the label and the dataset answer | 35 multiple-choice/open rows agree |
| PASS | majority: no duplicated predictions |  |
| PASS | majority: only test-split questions |  |
| PASS | majority: every test question has a prediction |  |
| PASS | majority: split of each prediction equals the dataset's |  |
| PASS | majority: ground truth and category equal the dataset |  |
| PASS | majority: 'correct' recomputed from the label and the dataset answer | 35 multiple-choice/open rows agree |
| PASS | weighted: no duplicated predictions |  |
| PASS | weighted: only test-split questions |  |
| PASS | weighted: every test question has a prediction |  |
| PASS | weighted: split of each prediction equals the dataset's |  |
| PASS | weighted: ground truth and category equal the dataset |  |
| PASS | weighted: 'correct' recomputed from the label and the dataset answer | 35 multiple-choice/open rows agree |
| PASS | dynamic: no duplicated predictions |  |
| PASS | dynamic: only test-split questions |  |
| PASS | dynamic: every test question has a prediction |  |
| PASS | dynamic: split of each prediction equals the dataset's |  |
| PASS | dynamic: ground truth and category equal the dataset |  |
| PASS | dynamic: 'correct' recomputed from the label and the dataset answer | 35 multiple-choice/open rows agree |
| PASS | adaptive_base: no duplicated predictions |  |
| PASS | adaptive_base: only test-split questions |  |
| PASS | adaptive_base: every test question has a prediction |  |
| PASS | adaptive_base: split of each prediction equals the dataset's |  |
| PASS | adaptive_base: ground truth and category equal the dataset |  |
| PASS | adaptive_base: 'correct' recomputed from the label and the dataset answer | 35 multiple-choice/open rows agree |
| PASS | domain: no duplicated predictions |  |
| PASS | domain: only test-split questions |  |
| PASS | domain: every test question has a prediction |  |
| PASS | domain: split of each prediction equals the dataset's |  |
| PASS | domain: ground truth and category equal the dataset |  |
| PASS | domain: 'correct' recomputed from the label and the dataset answer | 35 multiple-choice/open rows agree |
| PASS | confidence: no duplicated predictions |  |
| PASS | confidence: only test-split questions |  |
| PASS | confidence: every test question has a prediction |  |
| PASS | confidence: split of each prediction equals the dataset's |  |
| PASS | confidence: ground truth and category equal the dataset |  |
| PASS | confidence: 'correct' recomputed from the label and the dataset answer | 35 multiple-choice/open rows agree |
| PASS | complementarity: no duplicated predictions |  |
| PASS | complementarity: only test-split questions |  |
| PASS | complementarity: every test question has a prediction |  |
| PASS | complementarity: split of each prediction equals the dataset's |  |
| PASS | complementarity: ground truth and category equal the dataset |  |
| PASS | complementarity: 'correct' recomputed from the label and the dataset answer | 35 multiple-choice/open rows agree |
| PASS | adaptive: no duplicated predictions |  |
| PASS | adaptive: only test-split questions |  |
| PASS | adaptive: every test question has a prediction |  |
| PASS | adaptive: split of each prediction equals the dataset's |  |
| PASS | adaptive: ground truth and category equal the dataset |  |
| PASS | adaptive: 'correct' recomputed from the label and the dataset answer | 35 multiple-choice/open rows agree |
| PASS | single: evaluated_n |  |
| PASS | single: coverage |  |
| PASS | single: accuracy_all |  |
| PASS | single: accuracy_answered |  |
| PASS | single: precision |  |
| PASS | single: recall |  |
| PASS | single: macro_f1 |  |
| PASS | single: micro_f1 |  |
| PASS | single: accuracy_ci_95 |  |
| PASS | single: mean_s |  |
| PASS | single: median_s |  |
| PASS | single: p95_s |  |
| PASS | single: min_s |  |
| PASS | single: max_s |  |
| PASS | single: requests_per_question |  |
| PASS | single: timeout_rate |  |
| PASS | single: error_rate |  |
| PASS | single: input_tokens not negative |  |
| PASS | single: input_tokens |  |
| PASS | single: output_tokens not negative |  |
| PASS | single: output_tokens |  |
| PASS | single: cost not negative |  |
| PASS | single: unknown_cost_questions |  |
| PASS | single: total_cost_usd |  |
| PASS | single: cost_per_correct_answer_usd |  |
| PASS | majority: evaluated_n |  |
| PASS | majority: coverage |  |
| PASS | majority: accuracy_all |  |
| PASS | majority: accuracy_answered |  |
| PASS | majority: precision |  |
| PASS | majority: recall |  |
| PASS | majority: macro_f1 |  |
| PASS | majority: micro_f1 |  |
| PASS | majority: accuracy_ci_95 |  |
| PASS | majority: mean_s |  |
| PASS | majority: median_s |  |
| PASS | majority: p95_s |  |
| PASS | majority: min_s |  |
| PASS | majority: max_s |  |
| PASS | majority: requests_per_question |  |
| PASS | majority: timeout_rate |  |
| PASS | majority: error_rate |  |
| PASS | majority: input_tokens not negative |  |
| PASS | majority: input_tokens |  |
| PASS | majority: output_tokens not negative |  |
| PASS | majority: output_tokens |  |
| PASS | majority: cost not negative |  |
| PASS | majority: unknown_cost_questions |  |
| PASS | majority: total_cost_usd |  |
| PASS | majority: cost_per_correct_answer_usd |  |
| PASS | majority: brier |  |
| PASS | majority: ece |  |
| PASS | weighted: evaluated_n |  |
| PASS | weighted: coverage |  |
| PASS | weighted: accuracy_all |  |
| PASS | weighted: accuracy_answered |  |
| PASS | weighted: precision |  |
| PASS | weighted: recall |  |
| PASS | weighted: macro_f1 |  |
| PASS | weighted: micro_f1 |  |
| PASS | weighted: accuracy_ci_95 |  |
| PASS | weighted: mean_s |  |
| PASS | weighted: median_s |  |
| PASS | weighted: p95_s |  |
| PASS | weighted: min_s |  |
| PASS | weighted: max_s |  |
| PASS | weighted: requests_per_question |  |
| PASS | weighted: timeout_rate |  |
| PASS | weighted: error_rate |  |
| PASS | weighted: input_tokens not negative |  |
| PASS | weighted: input_tokens |  |
| PASS | weighted: output_tokens not negative |  |
| PASS | weighted: output_tokens |  |
| PASS | weighted: cost not negative |  |
| PASS | weighted: unknown_cost_questions |  |
| PASS | weighted: total_cost_usd |  |
| PASS | weighted: cost_per_correct_answer_usd |  |
| PASS | weighted: brier |  |
| PASS | weighted: ece |  |
| PASS | dynamic: evaluated_n |  |
| PASS | dynamic: coverage |  |
| PASS | dynamic: accuracy_all |  |
| PASS | dynamic: accuracy_answered |  |
| PASS | dynamic: precision |  |
| PASS | dynamic: recall |  |
| PASS | dynamic: macro_f1 |  |
| PASS | dynamic: micro_f1 |  |
| PASS | dynamic: accuracy_ci_95 |  |
| PASS | dynamic: mean_s |  |
| PASS | dynamic: median_s |  |
| PASS | dynamic: p95_s |  |
| PASS | dynamic: min_s |  |
| PASS | dynamic: max_s |  |
| PASS | dynamic: requests_per_question |  |
| PASS | dynamic: timeout_rate |  |
| PASS | dynamic: error_rate |  |
| PASS | dynamic: input_tokens not negative |  |
| PASS | dynamic: input_tokens |  |
| PASS | dynamic: output_tokens not negative |  |
| PASS | dynamic: output_tokens |  |
| PASS | dynamic: cost not negative |  |
| PASS | dynamic: unknown_cost_questions |  |
| PASS | dynamic: total_cost_usd |  |
| PASS | dynamic: cost_per_correct_answer_usd |  |
| PASS | dynamic: brier |  |
| PASS | dynamic: ece |  |
| PASS | adaptive_base: evaluated_n |  |
| PASS | adaptive_base: coverage |  |
| PASS | adaptive_base: accuracy_all |  |
| PASS | adaptive_base: accuracy_answered |  |
| PASS | adaptive_base: precision |  |
| PASS | adaptive_base: recall |  |
| PASS | adaptive_base: macro_f1 |  |
| PASS | adaptive_base: micro_f1 |  |
| PASS | adaptive_base: accuracy_ci_95 |  |
| PASS | adaptive_base: mean_s |  |
| PASS | adaptive_base: median_s |  |
| PASS | adaptive_base: p95_s |  |
| PASS | adaptive_base: min_s |  |
| PASS | adaptive_base: max_s |  |
| PASS | adaptive_base: requests_per_question |  |
| PASS | adaptive_base: timeout_rate |  |
| PASS | adaptive_base: error_rate |  |
| PASS | adaptive_base: input_tokens not negative |  |
| PASS | adaptive_base: input_tokens |  |
| PASS | adaptive_base: output_tokens not negative |  |
| PASS | adaptive_base: output_tokens |  |
| PASS | adaptive_base: cost not negative |  |
| PASS | adaptive_base: unknown_cost_questions |  |
| PASS | adaptive_base: total_cost_usd |  |
| PASS | adaptive_base: cost_per_correct_answer_usd |  |
| PASS | adaptive_base: brier |  |
| PASS | adaptive_base: ece |  |
| PASS | domain: evaluated_n |  |
| PASS | domain: coverage |  |
| PASS | domain: accuracy_all |  |
| PASS | domain: accuracy_answered |  |
| PASS | domain: precision |  |
| PASS | domain: recall |  |
| PASS | domain: macro_f1 |  |
| PASS | domain: micro_f1 |  |
| PASS | domain: accuracy_ci_95 |  |
| PASS | domain: mean_s |  |
| PASS | domain: median_s |  |
| PASS | domain: p95_s |  |
| PASS | domain: min_s |  |
| PASS | domain: max_s |  |
| PASS | domain: requests_per_question |  |
| PASS | domain: timeout_rate |  |
| PASS | domain: error_rate |  |
| PASS | domain: input_tokens not negative |  |
| PASS | domain: input_tokens |  |
| PASS | domain: output_tokens not negative |  |
| PASS | domain: output_tokens |  |
| PASS | domain: cost not negative |  |
| PASS | domain: unknown_cost_questions |  |
| PASS | domain: total_cost_usd |  |
| PASS | domain: cost_per_correct_answer_usd |  |
| PASS | domain: brier |  |
| PASS | domain: ece |  |
| PASS | confidence: evaluated_n |  |
| PASS | confidence: coverage |  |
| PASS | confidence: accuracy_all |  |
| PASS | confidence: accuracy_answered |  |
| PASS | confidence: precision |  |
| PASS | confidence: recall |  |
| PASS | confidence: macro_f1 |  |
| PASS | confidence: micro_f1 |  |
| PASS | confidence: accuracy_ci_95 |  |
| PASS | confidence: mean_s |  |
| PASS | confidence: median_s |  |
| PASS | confidence: p95_s |  |
| PASS | confidence: min_s |  |
| PASS | confidence: max_s |  |
| PASS | confidence: requests_per_question |  |
| PASS | confidence: timeout_rate |  |
| PASS | confidence: error_rate |  |
| PASS | confidence: input_tokens not negative |  |
| PASS | confidence: input_tokens |  |
| PASS | confidence: output_tokens not negative |  |
| PASS | confidence: output_tokens |  |
| PASS | confidence: cost not negative |  |
| PASS | confidence: unknown_cost_questions |  |
| PASS | confidence: total_cost_usd |  |
| PASS | confidence: cost_per_correct_answer_usd |  |
| PASS | confidence: brier |  |
| PASS | confidence: ece |  |
| PASS | complementarity: evaluated_n |  |
| PASS | complementarity: coverage |  |
| PASS | complementarity: accuracy_all |  |
| PASS | complementarity: accuracy_answered |  |
| PASS | complementarity: precision |  |
| PASS | complementarity: recall |  |
| PASS | complementarity: macro_f1 |  |
| PASS | complementarity: micro_f1 |  |
| PASS | complementarity: accuracy_ci_95 |  |
| PASS | complementarity: mean_s |  |
| PASS | complementarity: median_s |  |
| PASS | complementarity: p95_s |  |
| PASS | complementarity: min_s |  |
| PASS | complementarity: max_s |  |
| PASS | complementarity: requests_per_question |  |
| PASS | complementarity: timeout_rate |  |
| PASS | complementarity: error_rate |  |
| PASS | complementarity: input_tokens not negative |  |
| PASS | complementarity: input_tokens |  |
| PASS | complementarity: output_tokens not negative |  |
| PASS | complementarity: output_tokens |  |
| PASS | complementarity: cost not negative |  |
| PASS | complementarity: unknown_cost_questions |  |
| PASS | complementarity: total_cost_usd |  |
| PASS | complementarity: cost_per_correct_answer_usd |  |
| PASS | complementarity: brier |  |
| PASS | complementarity: ece |  |
| PASS | adaptive: evaluated_n |  |
| PASS | adaptive: coverage |  |
| PASS | adaptive: accuracy_all |  |
| PASS | adaptive: accuracy_answered |  |
| PASS | adaptive: precision |  |
| PASS | adaptive: recall |  |
| PASS | adaptive: macro_f1 |  |
| PASS | adaptive: micro_f1 |  |
| PASS | adaptive: accuracy_ci_95 |  |
| PASS | adaptive: mean_s |  |
| PASS | adaptive: median_s |  |
| PASS | adaptive: p95_s |  |
| PASS | adaptive: min_s |  |
| PASS | adaptive: max_s |  |
| PASS | adaptive: requests_per_question |  |
| PASS | adaptive: timeout_rate |  |
| PASS | adaptive: error_rate |  |
| PASS | adaptive: input_tokens not negative |  |
| PASS | adaptive: input_tokens |  |
| PASS | adaptive: output_tokens not negative |  |
| PASS | adaptive: output_tokens |  |
| PASS | adaptive: cost not negative |  |
| PASS | adaptive: unknown_cost_questions |  |
| PASS | adaptive: total_cost_usd |  |
| PASS | adaptive: cost_per_correct_answer_usd |  |
| PASS | adaptive: brier |  |
| PASS | adaptive: ece |  |
| PASS | single: accuracy_all in benchmark_comparison.csv |  |
| PASS | majority: accuracy_all in benchmark_comparison.csv |  |
| PASS | weighted: accuracy_all in benchmark_comparison.csv |  |
| PASS | dynamic: accuracy_all in benchmark_comparison.csv |  |
| PASS | adaptive_base: accuracy_all in benchmark_comparison.csv |  |
| PASS | domain: accuracy_all in benchmark_comparison.csv |  |
| PASS | confidence: accuracy_all in benchmark_comparison.csv |  |
| PASS | complementarity: accuracy_all in benchmark_comparison.csv |  |
| PASS | adaptive: accuracy_all in benchmark_comparison.csv |  |
| INFO | per-model accuracy recomputed | only replies that gave a valid option; failed calls are not counted here |
| PASS | paired domain vs adaptive_base: paired_n |  |
| PASS | paired domain vs adaptive_base: accuracy_delta |  |
| PASS | paired domain vs adaptive_base: ci_95 |  |
| PASS | paired domain vs adaptive_base: mcnemar_p |  |
| PASS | paired domain vs adaptive_base: category database |  |
| PASS | paired domain vs adaptive_base: category general_knowledge |  |
| PASS | paired domain vs adaptive_base: category mathematics |  |
| PASS | paired domain vs adaptive_base: category networking |  |
| PASS | paired domain vs adaptive_base: category programming |  |
| PASS | paired confidence vs adaptive_base: paired_n |  |
| PASS | paired confidence vs adaptive_base: accuracy_delta |  |
| PASS | paired confidence vs adaptive_base: ci_95 |  |
| PASS | paired confidence vs adaptive_base: mcnemar_p |  |
| PASS | paired confidence vs adaptive_base: category database |  |
| PASS | paired confidence vs adaptive_base: category general_knowledge |  |
| PASS | paired confidence vs adaptive_base: category mathematics |  |
| PASS | paired confidence vs adaptive_base: category networking |  |
| PASS | paired confidence vs adaptive_base: category programming |  |
| PASS | paired complementarity vs adaptive_base: paired_n |  |
| PASS | paired complementarity vs adaptive_base: accuracy_delta |  |
| PASS | paired complementarity vs adaptive_base: ci_95 |  |
| PASS | paired complementarity vs adaptive_base: mcnemar_p |  |
| PASS | paired complementarity vs adaptive_base: category database |  |
| PASS | paired complementarity vs adaptive_base: category general_knowledge |  |
| PASS | paired complementarity vs adaptive_base: category mathematics |  |
| PASS | paired complementarity vs adaptive_base: category networking |  |
| PASS | paired complementarity vs adaptive_base: category programming |  |
| PASS | paired adaptive vs adaptive_base: paired_n |  |
| PASS | paired adaptive vs adaptive_base: accuracy_delta |  |
| PASS | paired adaptive vs adaptive_base: ci_95 |  |
| PASS | paired adaptive vs adaptive_base: mcnemar_p |  |
| PASS | paired adaptive vs adaptive_base: category database |  |
| PASS | paired adaptive vs adaptive_base: category general_knowledge |  |
| PASS | paired adaptive vs adaptive_base: category mathematics |  |
| PASS | paired adaptive vs adaptive_base: category networking |  |
| PASS | paired adaptive vs adaptive_base: category programming |  |
| PASS | paired adaptive vs single: paired_n |  |
| PASS | paired adaptive vs single: accuracy_delta |  |
| PASS | paired adaptive vs single: ci_95 |  |
| PASS | paired adaptive vs single: mcnemar_p |  |
| PASS | paired adaptive vs majority: paired_n |  |
| PASS | paired adaptive vs majority: accuracy_delta |  |
| PASS | paired adaptive vs majority: ci_95 |  |
| PASS | paired adaptive vs majority: mcnemar_p |  |
| PASS | paired adaptive vs majority: category database |  |
| PASS | paired adaptive vs majority: category general_knowledge |  |
| PASS | paired adaptive vs majority: category mathematics |  |
| PASS | paired adaptive vs majority: category networking |  |
| PASS | paired adaptive vs majority: category programming |  |
| PASS | paired adaptive vs weighted: paired_n |  |
| PASS | paired adaptive vs weighted: accuracy_delta |  |
| PASS | paired adaptive vs weighted: ci_95 |  |
| PASS | paired adaptive vs weighted: mcnemar_p |  |
| PASS | paired adaptive vs weighted: category database |  |
| PASS | paired adaptive vs weighted: category general_knowledge |  |
| PASS | paired adaptive vs weighted: category mathematics |  |
| PASS | paired adaptive vs weighted: category networking |  |
| PASS | paired adaptive vs weighted: category programming |  |
| PASS | paired adaptive vs dynamic: paired_n |  |
| PASS | paired adaptive vs dynamic: accuracy_delta |  |
| PASS | paired adaptive vs dynamic: ci_95 |  |
| PASS | paired adaptive vs dynamic: mcnemar_p |  |
| PASS | paired adaptive vs dynamic: category database |  |
| PASS | paired adaptive vs dynamic: category general_knowledge |  |
| PASS | paired adaptive vs dynamic: category mathematics |  |
| PASS | paired adaptive vs dynamic: category networking |  |
| PASS | paired adaptive vs dynamic: category programming |  |
| PASS | paired adaptive vs domain: paired_n |  |
| PASS | paired adaptive vs domain: accuracy_delta |  |
| PASS | paired adaptive vs domain: ci_95 |  |
| PASS | paired adaptive vs domain: mcnemar_p |  |
| PASS | paired adaptive vs domain: category database |  |
| PASS | paired adaptive vs domain: category general_knowledge |  |
| PASS | paired adaptive vs domain: category mathematics |  |
| PASS | paired adaptive vs domain: category networking |  |
| PASS | paired adaptive vs domain: category programming |  |
| PASS | paired majority vs single: paired_n |  |
| PASS | paired majority vs single: accuracy_delta |  |
| PASS | paired majority vs single: ci_95 |  |
| PASS | paired majority vs single: mcnemar_p |  |
| PASS | paired weighted vs single: paired_n |  |
| PASS | paired weighted vs single: accuracy_delta |  |
| PASS | paired weighted vs single: ci_95 |  |
| PASS | paired weighted vs single: mcnemar_p |  |
| PASS | paired dynamic vs single: paired_n |  |
| PASS | paired dynamic vs single: accuracy_delta |  |
| PASS | paired dynamic vs single: ci_95 |  |
| PASS | paired dynamic vs single: mcnemar_p |  |
| PASS | paired adaptive_base vs single: paired_n |  |
| PASS | paired adaptive_base vs single: accuracy_delta |  |
| PASS | paired adaptive_base vs single: ci_95 |  |
| PASS | paired adaptive_base vs single: mcnemar_p |  |
| PASS | paired domain vs single: paired_n |  |
| PASS | paired domain vs single: accuracy_delta |  |
| PASS | paired domain vs single: ci_95 |  |
| PASS | paired domain vs single: mcnemar_p |  |
| PASS | paired confidence vs single: paired_n |  |
| PASS | paired confidence vs single: accuracy_delta |  |
| PASS | paired confidence vs single: ci_95 |  |
| PASS | paired confidence vs single: mcnemar_p |  |
| PASS | paired complementarity vs single: paired_n |  |
| PASS | paired complementarity vs single: accuracy_delta |  |
| PASS | paired complementarity vs single: ci_95 |  |
| PASS | paired complementarity vs single: mcnemar_p |  |
| PASS | ledger starts with its header line |  |
| PASS | evidence columns |  |
| PASS | verification_status limited to what the artifact can show |  |
| PASS | provider_id_available rows carry a provider id |  |
| PASS | mock run carries no provider evidence |  |
| PASS | one evidence row per real HTTP attempt (cache hits excluded) | 0 rows |
| PASS | ledger calls numbered 1..n without gaps |  |
| PASS | ledger sessions never go backwards |  |
| PASS | every ledger call is internally consistent | 0 calls |
| PASS | evidence CSV rows equal the ledger's attempts, in order |  |
| PASS | no provider id shared by two different calls |  |
| PASS | every cache hit has an original call in this experiment |  |
| PASS | strategies read the same model outputs (shared responses) |  |
| PASS | summary header matches execution mode |  |

## What this does not show

- Hashes show that a file was not changed after the manifest was written. They do not show that the inputs were true.
- Provider request IDs are checked for consistency only. No ID was matched against any provider's own records here.
- The ground truth is checked against the dataset file, not against the world: a wrong label in the dataset stays wrong.
- The test lock detects a changed test set; it does not prevent one. Whoever can edit the repository can edit the set and its lock together.
- The fitted-state fingerprint covers what each strategy reports as learned. It cannot see state a strategy does not report.
- The percentile-bootstrap intervals are recomputed with the documented method and seed; a different method would differ.
