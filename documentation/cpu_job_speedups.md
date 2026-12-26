# Faster CPU jobs: MaskCreate, LocalRes, Reconstruct, AutoPick (template, Topaz), Polish training, CtfRefine, Subtract, PostProcess, helical symmetry search, Blush

Every program here gives the same output as before (bit for bit, except where
noted), whatever the number of threads or MPI processes. Measured on EMPIAR-10940
(8 CPUs, one node, cold cache unless noted).

| Job | Before | After |
|---|---|---|
| MaskCreate (`relion_mask_create`, extend + soft edge) | 44 s | 6 s |
| LocalRes (`relion_postprocess --locres`, sampling 50 A), one process | 716 s | 113 s |
| LocalRes, 8 MPI processes | 1206 s | 808 s |
| Reconstruct (15k particles, `--j 8`, cold cache) | 241 s | 145 s |
| Reconstruct, warm cache, `--j 8` (`--j 1`: 232 s) | 156 s | 57 s |
| Reconstruct MPI, 2 processes x 4 threads, warm cache | 151 s (2 x 1) | 60 s |
| AutoPick template, 8 MPI processes (24 micrographs) | 275 s | 167 s |
| AutoPick template, one process (3 micrographs) | 170 s | 100 s |
| Polish training (`--params3`) | 598 s | 564 s |

## MaskCreate

`autoMask` (also used for the helical Fourier mask of `relion_refine`) extended,
shrank and softened the edge by searching the neighbourhood of every voxel. It now
uses an exact squared Euclidean distance transform (`autoMaskSquaredDistance`) and
the same rules on the integer distances. Test: `[mask_edge]`.

## LocalRes

`--j` gives the threads (default: from the cores per node and the free memory; the
choice and its reason are printed). Each sampling point has its own work arrays and
only touches the cube its mask covers; results are added to the maps in the original
order, so the maps and `*_fscs.star` do not depend on `--j`.

## Reconstruct

With `--j` above 1 the threads first prepare a batch of images (read, FFT, CTF,
shift), then add them to the 3D map together: each thread owns ranges of z planes
(`BackProjector::backproject2Dto3D(..., z_lo, z_hi)`), and a row of the image is only
visited where it can reach those planes. Chunk boundaries are balanced per batch from
the viewing angles; while the current batch is added, the next one is prepared.
Every voxel receives its terms in particle order, so the map equals the old `--j 1`
map. Not used for Ewald sphere, s-squared mode, subtraction, 2D data or rectangular
boxes (they keep the old path), nor with `--j 1`. `RELION_RECONSTRUCT_PLANES=0`
switches it off. Test: `[bp_planes]`, `relion_reconstruct_mpi` check by hand.

## AutoPick (template)

Each MPI process used to prepare all references (a padded micrograph-size FFT each),
and the first-psi statistics resized one array per reference. Now every process
makes every n-th reference, with threads inside, and broadcasts them; the statistics
use their own full-size array and transformer. With the NUFFT interpolator the
projectors hold more than `data`, so each process prepares all references as before.
Picks are identical. `RELION_AUTOPICK_PREP_THREADS` sets the threads.

## Polish training

Only the reference prediction, which does not depend on the frame, is no longer
repeated per frame (stage "prepare alignment"). The track fitting (about 450 s of
564 s) was already using about 7.5 cores and is unchanged. Stage times:
`RELION_POLISH_TIMING=1`.

## Padded 3D transforms: Subtract, CtfRefine, Reconstruct, CPU refinement, InitialModel

A box of 384 at padding 2 used to be copied into 768^3 voxels, 7/8 of them zero, and
transformed as a whole, although only the sphere up to the current resolution is kept:
two arrays of 3.6 GB per map. `Projector::prunedTransform` transforms line by line, along x,
y and z, only the lines that cross the map and end inside the sphere, and keeps what it has
between the steps in the output array. `BackProjector::prunedInverse` does the reverse at
the end of a reconstruction. The idea is from RELION-5 Neon (LabBMH/relion-5-neon, after
moritztng/tt-cryo); the code is new. The result equals the old one to 1e-14 (relative),
and does not depend on the number of threads. The GPU paths, 2D references and rectangular
boxes are unchanged. `RELION_PRUNED_FT=0` switches both off. Test: `[pruned_ref_ft]`.

## CtfRefine

Most of the time went into sin, cos and exp, one pixel at a time. `ctf_fit_kernel.h` does
four at a time (AVX2, chosen when the program runs; other processors keep the old loop).
A defocus-only fit wrote the same star file. A joint fit of defocus, astigmatism and B factor that
runs into the iteration limit of the optimiser is not reproducible to the last digit: the
defocus moved by a median of 1.4 A (at most 48 A), as much as when the old loop adds the pixels
in reverse order (1.3 A, at most 41 A). `RELION_CTF_REFINE_SIMD=0` switches it off. Test: `[ctf_fit]`.

## Local search of the helical symmetry

`localSearchHelicalSymmetry` (3D refinement and classification with a search of twist and rise, for each class and
iteration after the first; `relion_helix_toolbox --search`) scored one symmetry after the other on one thread, and for
each it looped over the whole box although it needs only a few central planes. Now it visits those planes only, and
the symmetries of a round are spread over the threads (`--j` in refinement, all cores in `relion_helix_toolbox`, where
`OMP_NUM_THREADS` limits them). Each symmetry is scored by one thread in the old order, so every score, and the twist and
rise, are bit for bit the same. RELION-5 Neon (LabBMH/relion-5-neon) also spreads it over threads. Test: `[helix_symmetry]`.

## PostProcess

The loops over the maps already asked for threads, but nothing told FFTW (and through `relionBulkThreads` the loops) how
many to use, so all ran on one. `--j` now sets the number, by default all cores (shared by the MPI processes of a
node). The random phases of the phase-randomised FSC are drawn in the old order, so the FSC curves and the resolution
are the same; the maps differ in the last digit (1e-9 of the maximum). `RELION_FFTW_THREADS=1` goes back to one thread.
The solvent-corrected FSC of `relion_refine_mpi` uses the same phase randomisation. Tests: `[bulk_threads]`,
`test_postprocess_threads.py`.

## Topaz picking and Blush: Python starts once

Topaz ran as a new Python process for every micrograph, and Blush for every reconstruction. Each start loads PyTorch and
hundreds of other modules: 15,000 to 20,000 file operations, which takes seconds on a local disk and much longer on a busy
network file system. Now each MPI process starts Python once and keeps it until the job ends (`src/python_server.h`,
`scripts/python_server.py`). It runs the same, unchanged Topaz or Blush with the same arguments, so the picks are the same;
Blush maps differ as much as those of two runs without it (6e-5 of the maximum, from the GPU).

- Topaz runs inside the waiting process, which also keeps the model and the GPU ready. Between micrographs it holds about
  150 MB of GPU memory and 1 GB of host memory per MPI process.
- Blush runs in a copy (fork) of the waiting process, which itself never uses the GPU: all GPU memory is free again for the
  expectation step. It holds about 0.5 GB of host memory in each MPI process that reconstructs.
- The process ends with RELION, also when RELION is killed. If it does not start or dies, RELION prints one warning and
  starts Python for every call, as before. So it does with another Topaz executable (`--fn_topaz_exe`), and with
  additional arguments that need a shell (`$`, `*`, `;` and so on).
- `RELION_PYTHON_SERVER=0` switches it off. Topaz training starts Python once per job anyway.

The idea is from RELION-5 Neon (LabBMH/relion-5-neon), which has its own rewritten Topaz and Blush for it. Test:
`test_python_server.py`.

Measured on an i7-10700KF with an RTX 3060 Ti, local disk, warm cache; "slow disk" adds 1 ms to each file operation of Python
that the test could intercept (about a tenth of them):

| Job | Before | After |
|---|---|---|
| Topaz picking, per micrograph after the first | 3.4 s | 0.8 s |
| Topaz picking, per micrograph after the first, slow disk | 6.7 s | 0.7 s |
| Topaz picking, 6 micrographs, 3 MPI processes on two GPUs, whole job | 9.9 s | 6.1 s |
| Class3D with Blush, 3 reconstructions, whole job | 30 s | 26 s |
| Class3D with Blush, 3 reconstructions, whole job, slow disk | 36 s | 29 s |

## The other jobs

Measured on an i7-10700KF with `--j 8`, box 384, warm cache:

| Job | Before | After |
|---|---|---|
| CtfRefine (1000 particles, `--fit_mode fpmfm`) | 44.5 s | 10.8 s |
| Subtract (2000 particles, 3 references) | 16.7 s | 5.2 s |
| Reconstruct (1000 particles), peak memory | 11.3 s, 14.4 GB | 7.2 s, 11.3 GB |
| Class3D on the CPU (200 particles, 2 iterations) | 24.7 s | 15.0 s |
| InitialModel, M-step per iteration (padding 1) | 0.56 s | 0.18 s |
| `relion_helix_toolbox --search` (204 symmetries) | 19.4 s | 1.9 s (`--j 1`: 7.5 s) |
| PostProcess, all 16 threads | 16 s | 5 to 7 s |
| Class3D with a symmetry search, GPU, box 256 (90 particles, 2 classes, 3 iterations) | 29.3 s | 8.6 s |
