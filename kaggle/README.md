# Kaggle copy of the coupling study

This folder is a self-contained copy of the study code for cloud sessions with time limits. The parent folder keeps the original code unchanged; results from both are comparable when this copy runs in float64.

| File | Purpose |
|---|---|
| `molecular_lgnn.py` | The parent's code (R1–R10) plus `--precision float32` and resumable runs (`--resume`, `--checkpoint-every`) |
| `run_study.py` | Runs every model and seed on one trajectory, resumes unfinished runs, skips finished ones, evaluates each run, and stops cleanly before a time limit |
| `benchmark.py` | Times one update per model on whatever device JAX sees |
| `m1_plain_lnn.py` … `m4_gns.py` | Per-model entry points, as in the parent |

If the parent's `molecular_lgnn.py` changes, copy the change here too.

## Upload and start a session

`upload_to_kaggle.py` uploads this folder as a private dataset (`lgnn-coupling-code`) and pushes `kaggle_notebook.py` as a private notebook (`lgnn-coupling-md22`) with internet on and a TPU v5e-8 by default (Kaggle no longer lists the v3-8 or P100; `--accelerator NvidiaTeslaT4` picks a GPU). Pushing starts the run. It needs the Kaggle CLI and your API token, saved by you as `~/.kaggle/access_token` (new-style token) or `~/.kaggle/kaggle.json`.

```powershell
pip install kaggle six
python upload_to_kaggle.py --user <your-kaggle-username>
python upload_to_kaggle.py --user <your-kaggle-username> --status
```

The notebook downloads Ac-Ala3-NHMe, runs the self-tests, checks that JAX sees the TPU and that one process per chip works, and benchmarks both devices. It then trains M6 for seeds 0–2 on the TPU in float32, one run per chip, alongside M6 seed 0 on the VM's CPUs in float64 to check float32 against float64. M1–M3 on MD22 run on an Oracle Cloud CPU VM in float64 instead (`../oci_cloud/run_md22.py`). Without a TPU it runs everything on the CPUs in float64. It stops cleanly after 8.5 hours (11.5 on CPU-only VMs). To continue, open the notebook on Kaggle, add its previous output as an input, and run it again: finished runs are skipped and paused runs resume.

## Which Kaggle hardware

Benchmark before spending quota. The code runs in float64 by default, and the work is many small sequential operations, not large matrix products.

- **TPU cores (v5e-8 now; v3-8 earlier).** TPUs have no float64 hardware, so use `--precision float32` (or `LGNN_PRECISION=float32`). In float32 the code asks for full-precision matrix products, since TPUs otherwise use a single bfloat16 pass. One JAX process takes every chip, so to train several runs at once use one process per chip (`--tpu-core-per-worker --workers 8`); the notebook tests this before relying on it. Install optax with the image's JAX pinned (the notebook does), or pip can swap in a CPU-only JAX and the TPU goes unused. Validate float32 against float64 on one system before mixing results.
- **The TPU VM's own CPUs.** These run the code unchanged in float64 (`--platform cpu`). Check the core count with `nproc` and set `--workers` to about a quarter of it.
- **GPUs.** Kaggle's P100, which had fast float64, is retired; the T4's float64 is slow, so benchmark it before use.

## Notebook cells

Upload this folder as a Kaggle dataset (for example `lgnn-code`), and the trajectory as another (for example `md22`, holding `md22_Ac-Ala3-NHMe.npz` from sgdml.org).

```python
!pip install -q optax
!cp -r /kaggle/input/lgnn-code /kaggle/working/code
%cd /kaggle/working/code
!python molecular_lgnn.py smoke
!nproc
```

Benchmark each device you might use. The output is milliseconds per update at the longest horizon; the curriculum averages about 0.4 times that.

```python
DATA = "/kaggle/input/md22/md22_Ac-Ala3-NHMe.npz"
!JAX_PLATFORMS=cpu python benchmark.py {DATA} --family MD22 --params 50000 --batch 8 --horizons 16 --repeats 3
!JAX_PLATFORMS=tpu LGNN_PRECISION=float32 python benchmark.py {DATA} --family MD22 --params 50000 --batch 8 --horizons 16 --repeats 3
```

Run the study with "Save Version" (Save & Run All), so `/kaggle/working` is kept as the notebook's output. Set the time limit about 30 minutes below the session limit.

```python
!python run_study.py {DATA} /kaggle/working/ala3 --family MD22 --params 50000 --steps 20000 --batch 8 \
    --seeds 0 1 2 --workers 8 --platform cpu --time-limit-hours 8.5
```

To continue in a new session, add the previous version's output as an input, copy it back, and rerun the same command. Finished runs are skipped and paused runs resume from their last checkpoint.

```python
!cp -r /kaggle/input/<previous-output>/ala3 /kaggle/working/
```

`summary.json` in the run folder lists each run's status and held-out metrics. Copy the run folder back into the parent's `runs/` to keep all results together.

## Desktop runs on Kaggle CPU sessions

`push_cpu_jobs.py` hands a few of the desktop study's waiting runs to private Kaggle CPU notebooks (4 cores, 12 h each). It claims the runs in `runs/local_study/claims` (device `kaggle cpu`) so the desktop launchers skip them, and pushes `cpu_jobs_notebook.py` filled in with the runs and the desktop's `molecular_lgnn.py`. The notebook installs the desktop's pinned versions and checks the data against the desktop copies' SHA-256. It stops any run predicted to overrun the session.

```
python kaggle/push_cpu_jobs.py push lgnn-desktop-cpu-a ethanol/main/M2_s3 ethanol/main/M2_s4
python kaggle/push_cpu_jobs.py watch lgnn-desktop-cpu-a      # fetch when it ends
```

Finished runs are copied into `runs/local_study`. Runs it skipped or did not finish are released back to the desktop.
