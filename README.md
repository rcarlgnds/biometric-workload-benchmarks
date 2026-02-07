# Benchmarking Artifacts: Scalable AI Architecture Capacity Planning
This repository contains the empirical validation artifacts for the research **"Scalable Cloud-Native Architecture for High-Concurrency Smart Learning Ecosystems"**. 

It provides the raw telemetry data and execution scripts used to determine the hardware throughput limits (Supply) against projected peak loads (Demand).


## Repository Contents
| File | Description |
|------|-------------|
| `benchmark_script.py` | The Python script used to stress-test the GPU. Uses `torch.cuda.Event` for precise kernel timing and `pynvml` for power monitoring. |
| `thesis_benchmark_data.csv` | **Raw Telemetry Logs.** Contains the output metrics including VRAM usage, Power Draw (Watts), and Inference Latency (p99) across varying batch sizes. |


## Methodology & Reproducibility
To adhere to **privacy-by-design** principles, no human biometric data is stored or processed in this repository.

* **Synthetic Workload:** Performance is measured using randomized synthetic tensors (`torch.randn`) with dimensions identical to production payloads:
    * *Face Recognition Proxy:* Input `[Batch, 3, 112, 112]` (Simulating AdaFace/ResNet101 compute density).
    * *Engagement Analysis Proxy:* Input `[Batch, 3, 224, 224]` (Simulating CLIP/ViT compute density).
* **Hardware Environment:** Data was collected on an **NVIDIA GeForce RTX 4060 Ti (8GB)** running within a containerized RKE2 node.


## Data Dictionary (CSV Columns)
If you are analyzing `thesis_benchmark_data.csv`, here is the definition of the metrics:

* **Batch:** Number of concurrent tensor requests processed in a single forward pass.
* **VRAM_GB:** Peak GPU memory allocated during execution.
* **Util_Pct:** GPU Compute Utilization percentage (via `nvidia-smi` API).
* **Power_W:** Instantaneous power draw in Watts.
* **Latency_p99_ms:** The 99th percentile latency (worst-case scenario for user experience).
* **Throughput_RPS:** Requests Per Second capacity ($\frac{1000}{Avg\_Latency} \times Batch$).


## How to Reproduce
Prerequisites: Python 3.8+, PyTorch (CUDA 11.x+), `pynvml`.

```bash
# 1. Clone this repository
https://github.com/rcarlgnds/biometric-workload-benchmarks.git

# 2. Run the profiling script
python3 benchmark_script.py
