# First Steps Toward Automated AI Research

Accompanying release of research outcomes for the post
[**First Steps Toward Automated AI Research**](https://www.recursive.com/articles/first-steps-toward-automated-ai-research)
by Recursive.

This repo collects the training scripts and kernel implementations discovered
by Recursive's automated AI-research system, as referenced in the post.

## Contents

- [`nanoGPT_speedrun/`](nanoGPT_speedrun/) — NanoGPT-speedrun Track-1
  solutions. Best run reaches the ≤ 3.28 FineWeb val-loss target in **77.3 s**
  on 8× H100 (measured on Modal — faster than record #83 on the same hardware;
  official PrimeIntellect leaderboard timing pending). Derived from
  [KellerJordan/modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt) (MIT).
- [`SOL-ExecBench/`](SOL-ExecBench/) — 10 of the 235 GPU kernel implementations
  produced by Recursive's automated AI-research system for the
  [NVIDIA SOL-ExecBench](https://github.com/NVIDIA/SOL-ExecBench) leaderboard,
  shared as illustrative examples (scored on B200). The rest stay private to
  avoid biasing the leaderboard.
- [`nanochat_autoresearch/`](nanochat_autoresearch/) — NanoChat training
  scripts plus per-seed validation BPB and training trajectories across 10
  seeds (single B200, 5-minute budget). Builds on
  [karpathy/nanochat](https://github.com/karpathy/nanochat) (MIT).

See each subdirectory's README for details.

## License

This repository is licensed under the Apache License, Version 2.0 (see
[`LICENSE`](LICENSE)).

Two subdirectories include code derived from upstream MIT-licensed projects.
The upstream MIT copyright and permission notices are preserved alongside the
derived code, per MIT's requirements:

- [`nanoGPT_speedrun/`](nanoGPT_speedrun/) — derived from
  [KellerJordan/modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt);
  upstream notice at
  [`nanoGPT_speedrun/LICENSE-modded-nanogpt`](nanoGPT_speedrun/LICENSE-modded-nanogpt).
- [`nanochat_autoresearch/`](nanochat_autoresearch/) — builds on
  [karpathy/nanochat](https://github.com/karpathy/nanochat); upstream notice at
  [`nanochat_autoresearch/LICENSE-nanochat`](nanochat_autoresearch/LICENSE-nanochat).

See [`NOTICE`](NOTICE) for the full attribution.
