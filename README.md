# Mining Research

R&D: PowMachina, Neural Engine Byte, z0, Tenrai, Pearl and Proxima.

Objective: >=2x validated sustained hashrate on the same GPU compared to a competitive existing miner; ideally 5–10x. Not ordinary tuning.

## Status

| Project | Research |
|---|---|
| NEB | Experiment 01: experimental INT8 WMMA patch; experiment 02: sparse digest algebra |
| PowMachina | Source audit |
| z0 | Source audit |
| Tenrai | Source audit |
| Pearl | Source audit |
| Proxima | Source audit |

Neither NEB experiment has yet been validated on an NVIDIA GPU. The target has not yet been demonstrated.

## Build and test

The NEB CUDA CI workflow builds the original and modified mainnet miner and an offline A/B benchmark, pinned to one upstream commit. GitHub-hosted runners do not test GPU throughput. Download the artifact and run the self-tests and A/B benchmark on an appropriate NVIDIA GPU. No wallet or mining pool is required for that test. See neb/experiment-01/README_RU.md.

The workflow is deliberately limited to manual runs or changes to the CI/experiment-01 code, and the time limit is 30 minutes. It performs no mining, deployment, driver updates, or live administrative actions.
