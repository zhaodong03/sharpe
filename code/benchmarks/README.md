# Evaluation applications

Only the nine applications evaluated in the paper are included. The exact mapper
input and verification descriptor are selected in `../benchmark_support.py`.

| Application | Suite | Mapper input |
| --- | --- | --- |
| 3D rendering | Rosetta | `3d-rendering/rendering_combined.cpp` |
| Digit recognition | Rosetta | `digit-recognition/digitrec_combined.cpp` |
| Spam filter | Rosetta | `spam-filter/src/sw/sgd_sw.cpp` |
| Face detection | Rosetta | `face-detection/src/sw/face_detect_sw.cpp` |
| Optical flow | Rosetta | `optical-flow/optical_combined.cpp` |
| Canny | HeteroBench | `heterobench-canny-edge-detection/input.cpp` |
| CNN | HeteroBench | `heterobench-convolutional-neural-network/input.cpp` |
| Attention | HeteroBench | `heterobench-one-head-attention/input.cpp` |
| Particle | HeteroBench | `heterobench-parallelize-particle/input.cpp` |

Rosetta sources come from [cornell-zhang/rosetta](https://github.com/cornell-zhang/rosetta),
revision `2feed1ce02d871603bf1fc344a65051837ac780f`.
HeteroBench sources come from [HewlettPackard/HeteroBench](https://github.com/HewlettPackard/HeteroBench),
revision `bfb2bda1ff8f2efc5ebd6c8fae91db02f8211d99`.
Applicable license notices are in `LICENSES/`.

Prepared translation units, fixed drivers and verification contracts are part
of the experiment setup. Spam filter retains its original software sigmoid;
face detection uses the software reference. HeteroBench inputs use bounded
profiles: 16×16 images for Canny/CNN, 8×8 matrices for Attention, and 16 particles
for two steps. Required upstream reference units are vendored in each
HeteroBench application's `reference/` directory.

Each `verify.json` specifies native comparison behavior, source files, includes,
compile flags and runtime inputs. Input data are retained only where read by
these drivers or included by the source. Bambu-compatible type headers are
staged by the driver without changing the reference verification contract.
