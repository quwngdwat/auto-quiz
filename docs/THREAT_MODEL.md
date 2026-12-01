# Threat model

## Assets
API keys; screenshots and the text read from them; local history; the user's cloud quota.

## Who might get at them
Other programs or users on the same computer; someone who receives the project folder or a bug report;
the cloud providers (and, for OpenRouter's free router, whichever upstream model it picks); a network attacker.

| Risk | Mitigation | Remaining risk |
| --- | --- | --- |
| Key read from a file | Windows Credential Manager via `keyring`; old plain-text keys are migrated | Malware running as the same user can read the credential store. Without `keyring` keys stay plain text (the app warns) |
| Key in logs or errors | redaction of known values and common key shapes | an unknown key format echoed by a server |
| Key committed to Git | `.gitignore`, gitleaks in CI | environment dumps pasted by hand |
| Screen content sent unexpectedly | per-provider consent, enforced in the engine; "-cloud" Ollama models are ignored | whatever is visible in the captured area is sent |
| Sensitive history on disk | can be disabled, retention period, delete button | history is **not encrypted**; it holds answers, not screenshots |
| Network interception | HTTPS to all cloud APIs | local Ollama is plain HTTP on 127.0.0.1 |
| Quota exhaustion | cooldowns, bounded retries, concurrency limit | auto loop keeps spending until stopped |

Screenshots are held in memory only and never written to disk. The log panel shows the copied question
and is not saved. Cloud providers keep data under their own terms.
