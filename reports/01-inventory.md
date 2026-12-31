# 01 — Inventory

## Host

| Item | Value |
|---|---|
| OS | Red Hat Enterprise Linux 8.8 (Ootpa) |
| Kernel | 4.18.0-477.27.1.el8_8.x86_64 |
| CPU | 72 logical CPUs, 2 NUMA nodes, AVX2 + AVX-512 (F/BW/DQ/VL/VNNI) |
| RAM | 376 GiB total, ~190 GiB available |
| Swap | none |
| Storage | `/home/cimatec` on NFS (120 TB, 44 TB free); `/` 893 GB, 870 GB free |

## GPU

| Item | Value |
|---|---|
| Cards | 3 × Tesla V100-PCIE-32GB |
| Compute capability | 7.0 (sm_70, Volta) |
| VRAM | 32,768 MiB each |
| Driver | 560.35.03 |
| Used | **GPU 0 only** (`CUDA_VISIBLE_DEVICES=0`) |

## Toolchain

| Tool | Version | Note |
|---|---|---|
| CUDA toolkit | 12.6 (`/usr/local/cuda-12.6`) | CUDA 13 dropped Volta |
| nvcc | 12.6.77 | |
| GCC | 13.4.0 | `module load gcc/13.4.0` |
| binutils | 2.42 | built locally; system 2.30 cannot assemble AVX-VNNI |
| CMake | 3.31.6 | in `.venv` (system 3.20.2 is below the 3.24 minimum) |
| Ninja | 1.13.2 | in `.venv` |
| Python | 3.11.15 | `module load python/3.11.15`, venv at `.venv` |

## Why not the prebuilt engines

The signed feed offers CUDA 12 engine packages built with CUDA 12.9, whose
`min_driver` is 575.51. This host runs driver 560.35.03, so those packages are
refused. Both engines were compiled here with CUDA 12.6 for `sm_70`.
