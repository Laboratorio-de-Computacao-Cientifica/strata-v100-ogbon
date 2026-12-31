# 02 — Build

## Environment

```sh
module load gcc/13.4.0
export PATH=/home/cimatec/william.vianna/strata-deepseek-v100/tools/binutils/bin:$PATH
export PATH=/home/cimatec/william.vianna/strata-deepseek-v100/.venv/bin:$PATH
export CUDA_HOME=/usr/local/cuda-12.6
export PATH=$CUDA_HOME/bin:$PATH
```

## Qwen4 engine (`strata`, geometry `q4_lite`)

```sh
cmake -G Ninja -S engine -B build-q4lite -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF -DSTRATA_NATIVE_EXPERTS=ON \
  -DSTRATA_EXPERIMENTAL_SM60=ON -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DSTRATA_GEOMETRY=q4_lite -DCMAKE_CUDA_COMPILER=$CUDA_HOME/bin/nvcc
cmake --build build-q4lite --target strata -j 32
```

Result: `build-q4lite/strata`, 133 MB, `--geometry` prints `q4_lite`.

## DeepSeek engine (`strata-dsv41`)

```sh
cmake -G Ninja -S engine/src/dsv41 -B build-dsv41 -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF \
  -DCMAKE_CUDA_ARCHITECTURES=70 -DCMAKE_CUDA_COMPILER=$CUDA_HOME/bin/nvcc
cmake --build build-dsv41 --target strata-dsv41 -j 32
```

Result: `build-dsv41/strata-dsv41`, 43 MB, `--version` prints
`strata-dsv41 0.1.99 build 03bfd7fa6`.

## Problems hit and how they were solved

1. **CMake 3.20.2 is below the 3.24 minimum.** Installed CMake 3.31.6 and Ninja
   1.13.2 into `.venv`.
2. **`nvcc` not on `PATH`.** The toolkit is at `/usr/local/cuda-12.6`; passed
   `-DCMAKE_CUDA_COMPILER` and added its `bin` to `PATH`.
3. **`strata-dsv41` failed to assemble `{vex} vpdpbusd`.** GCC 13 emits
   AVX-VNNI for `ds4_gguf_cpu.cpp`, but the system assembler is binutils 2.30.
   Built binutils 2.42 into `tools/binutils` and put it first on `PATH`.
4. **Engines failed at runtime with `GLIBCXX_3.4.32 not found`.** They link GCC
   13's `libstdc++`; the run configs carry
   `"lib_dirs": ["/opt/share/gcc/13.4.0/lib64"]`.

## Notes

- `STRATA_EXPERIMENTAL_SM60=ON` is required for `sm_70`; without it CMake
  refuses the architecture.
- Only `sm_70` machine code is in these binaries.
