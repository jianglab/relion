# Half-sets by micrograph (`--halves_by_micrograph`)

By default 3D auto-refine divides the data into random half-sets by particle, or by filament with
`--helix`. Particles of one micrograph (and filaments of one micrograph) then end up in both halves.
With `--halves_by_micrograph` ("Split half-sets by micrograph?" on the Optimisation tab of 3D
auto-refine, default No) all particles of a micrograph go to the same half. For subtomograms, whole
tomograms (`rlnTomoName`) are divided.

## How the halves are made

* The micrographs are shuffled with `--random_seed`, and the division with the **smallest possible
  difference in particle numbers** is found exactly (a subset-sum search over the particles per
  micrograph, not the greedy "add to the smaller half"). With more than a few micrographs the
  difference is normally 0, or 1 for an odd number of particles. It is larger only if no division of
  whole micrographs does better, e.g. when one micrograph holds most of the particles; more than 10%
  gives a warning.
* The numbers of particles and micrographs of both halves are printed in `run.out`.
* `Type/jobNNN/` is ignored in micrograph names: `MotionCorr/job002/Movies/a.mrc` and
  `MotionCorr/job007/Movies/a.mrc` count as the same micrograph. Different micrographs that share the
  rest of their name are therefore also kept together, which is harmless for the separation.
* With `--helix`, all filaments of a micrograph stay together.

## Input that already has half-sets

`rlnRandomSubset` in the input STAR file (e.g. `run_data.star` of an earlier refinement) is kept if no
micrograph is in both halves, even if the halves differ in size. Otherwise new half-sets are made, with a
warning in `run.err`. The input orientations then come from a refinement with other half-sets, so use
global angular searches from a low-pass filtered reference rather than local searches around them.
Masks and later jobs should use the half-maps of the new refinement.

`--continue` always keeps the half-sets of the run. Jobs that start from the resulting `run_data.star`
(CTF refinement, polishing, further refinements) inherit its half-sets.

The option needs particles from at least two micrographs, micrograph names in the input, and
`--split_random_halves`.

Tests: `tests/unit/test_halves_by_micrograph.cpp`, `tests/integration/test_halves_by_micrograph.py`.
