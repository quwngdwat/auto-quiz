"""Independent re-computation of a benchmark experiment from its saved artifacts.

Nothing in this package imports `benchmarks` or `autoquiz`: it must not share code (or bugs) with the runner it checks.
It reads only the artifacts, the dataset files and the documented formulas in docs/RESEARCH_METHODOLOGY.md."""

EVALUATOR_VERSION = "1.0.0"
