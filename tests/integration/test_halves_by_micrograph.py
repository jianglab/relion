#!/usr/bin/env python3
"""
Integration test for --halves_by_micrograph: a 3D auto-refine under MPI whose half-sets share no
micrographs and are as equal in size as whole micrographs allow, also when the input has other half-sets.
"""

import os
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor

import pytest

from fixtures import generate_test_dataset
from test_mpi_align_halves import _parse

COUNTS = (31, 5, 17, 2, 23, 11, 9, 22)  # 120 particles; unequal, but 60 + 60 is possible


def _with_micrographs(star_in, star_out, mixed_halves):
    """Set the micrograph names; no half-sets in the file, or (mixed_halves) ones that share micrographs"""
    lines, c, start, rows = _parse(star_in)
    names = [n for n in sorted(c, key=c.get) if n not in ("rlnMicrographName", "rlnRandomSubset")]
    mics = [f"MotionCorr/job002/Movies/mic{m}.mrc" for m, n in enumerate(COUNTS) for _ in range(n)]
    assert len(rows) == len(mics)
    rows = [[r[c[n]] for n in names] + [m] for r, m in zip(rows, mics)]
    names.append("rlnMicrographName")
    if mixed_halves:
        rows = [r + [str(1 + i % 2)] for i, r in enumerate(rows)]
        names.append("rlnRandomSubset")
    header = lines[:start - len(c)] + [f"_{n} #{i + 1}" for i, n in enumerate(names)]
    with open(star_out, "w") as f:
        f.write("\n".join(header + [" ".join(r) for r in rows]) + "\n")


def _halves(star):
    """{micrograph: set of its half-sets}, and the numbers of particles in halves 1 and 2"""
    _, c, _, rows = _parse(star)
    mics, sizes = {}, [0, 0]
    for r in rows:
        half = int(r[c["rlnRandomSubset"]])
        mics.setdefault(r[c["rlnMicrographName"]], set()).add(half)
        sizes[half - 1] += 1
    return mics, sizes


def _run(relion_bin, args):
    cmd = ["mpirun", "--oversubscribe", "-n", "3", str(relion_bin / "relion_refine_mpi")] + [str(a) for a in args]
    return subprocess.run(cmd, text=True, capture_output=True, timeout=600, env=dict(os.environ))


def _refine_args(star, ref, out, extra=()):
    out.mkdir(parents=True, exist_ok=True)
    return ["--auto_refine", "--split_random_halves", "--i", star, "--o", out / "run", "--ref", ref,
            "--ini_high", "15", "--particle_diameter", "25", "--ctf", "--flatten_solvent", "--zero_mask",
            "--oversampling", "1", "--healpix_order", "1", "--auto_local_healpix_order", "4",
            "--offset_range", "2", "--offset_step", "1", "--sym", "c1", "--norm", "--scale", "--j", "1",
            "--dont_combine_weights_via_disc", "--random_seed", "7", "--auto_iter_max", "1", "--keep_all_iterations"] + list(extra)


@pytest.mark.integration
def test_halves_by_micrograph(test_data_dir, relion_bin, relion_runner):
    if shutil.which("mpirun") is None or not (relion_bin / "relion_refine_mpi").exists():
        pytest.skip("no MPI build")
    paths = generate_test_dataset(str(test_data_dir / "data"), relion_bin, relion_runner,
                                  num_particles=sum(COUNTS), size=32, angpix=1.0)
    star, mixed, ref = test_data_dir / "mics.star", test_data_dir / "mixed.star", paths["initial_model"]
    _with_micrographs(paths["star_file"], star, mixed_halves=False)
    _with_micrographs(paths["star_file"], mixed, mixed_halves=True)

    option = ["--halves_by_micrograph"]
    runs = {name: _refine_args(inp, ref, test_data_dir / name, extra)
            for name, inp, extra in (("default", star, []), ("new", star, option), ("replaced", mixed, option))}
    runs["nosplit"] = [a for a in _refine_args(star, ref, test_data_dir / "nosplit", option)
                       if a not in ("--auto_refine", "--split_random_halves")]
    # Independent single-threaded runs of 3 ranks each: at the same time where there are cores for it
    with ThreadPoolExecutor(max(1, min(len(runs), (os.cpu_count() or 1) // 3))) as pool:
        res = dict(zip(runs, pool.map(lambda args: _run(relion_bin, args), runs.values())))

    for name in ("default", "new", "replaced"):
        assert res[name].returncode == 0, (name, res[name].stderr[-3000:])

    # Default: divided by particle, micrographs are in both halves
    mics, _ = _halves(test_data_dir / "default" / "run_it000_data.star")
    assert any(len(h) == 2 for h in mics.values())
    assert "Half-sets by micrograph" not in res["default"].stdout

    # From scratch, and with half-sets in the input that share micrographs
    for name in ("new", "replaced"):
        for it in ("it000", "it001"):
            mics, sizes = _halves(test_data_dir / name / f"run_{it}_data.star")
            assert len(mics) == len(COUNTS) and all(len(h) == 1 for h in mics.values()), (name, it, mics)
            assert sizes == [60, 60], (name, it)
        # printed once, by the leader
        out = res[name].stdout
        assert len(re.findall(r"Half-sets by micrograph: 60 particles .* 60 particles", out)) == 1, out[:3000]
        assert res[name].stderr.count("have particles in both half-sets") == (1 if name == "replaced" else 0)

    # Without split halves the option is refused rather than ignored
    assert res["nosplit"].returncode != 0
    assert "only works together with --split_random_halves" in res["nosplit"].stdout + res["nosplit"].stderr
