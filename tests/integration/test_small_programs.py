#!/usr/bin/env python3
"""
Regression tests of small programs, all for bugs inherited from upstream RELION 5:

relion_particle_symmetry_expand --helix   left out the original particle (--asu 3 gave 2 copies, --asu 2 only 1)
relion_flex_analyse_mpi                   never called MPI_Finalize, so mpirun reported a finished job as failed; and with
                                          --3dmodels the ranks overwrote each other's maps
relion_helix_inimodel2d --j N             crashed now and then ("double free") if the input has no rlnOriginYAngst and
                                          rlnAnglePsi, as class averages: every thread added the columns to the table
"""

import re
import shutil
import subprocess

import numpy as np
import pytest

from fixtures import generate_test_dataset, read_mrc, write_mrc, write_volume_mrc


def _run(cmd, cwd, timeout=300):
    return subprocess.run([str(c) for c in cmd], cwd=cwd, capture_output=True, text=True, timeout=timeout)


def _rows(star):
    """The columns and rows of the last loop of a STAR file"""
    names, rows = [], []
    for line in star.read_text().splitlines():
        if line.startswith("loop_"):
            names, rows = [], []
        elif line.startswith("_rln"):
            names.append(line.split()[0])
        elif names and line.strip() and not line.startswith(("#", "data_")):
            rows.append(line.split())
    return names, rows


# --- relion_particle_symmetry_expand ---

TWIST, RISE = -1.2, 4.75
PARTICLES = [(10.0, 90.0, 0.0, 1.0, 2.0), (50.0, 85.0, 30.0, -1.5, 0.5)]


@pytest.mark.parametrize("option, positions", [
    (["--asu", "3"], [-1, 0, 1]),
    (["--asu", "2"], [0, 1]),
    (["--frac_sampling", "4"], [-0.5, -0.25, 0, 0.25]),
    (["--frac_sampling", "3"], [-1 / 2, -1 / 6, 1 / 6]),     # evenly spaced; the original is not one of them
    (["--frac_sampling", "400"], [-0.5 + i / 400 for i in range(400)]),
], ids=["asu3", "asu2", "frac4", "frac3", "frac400"])
def test_helical_expansion_keeps_the_original(relion_bin, tmp_path, option, positions):
    (tmp_path / "in.star").write_text(
        "\ndata_\n\nloop_\n_rlnImageName #1\n_rlnAngleRot #2\n_rlnAngleTilt #3\n_rlnAnglePsi #4\n_rlnOriginXAngst #5\n"
        "_rlnOriginYAngst #6\n" + "".join("%06d@p.mrcs %f %f %f %f %f\n" % ((i + 1,) + p) for i, p in enumerate(PARTICLES)))
    r = _run([relion_bin / "relion_particle_symmetry_expand", "--i", "in.star", "--o", "out.star", "--helix",
              "--twist", TWIST, "--rise", RISE, "--ignore_optics"] + option, tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr
    names, rows = _rows(tmp_path / "out.star")
    columns = [names.index("_rln" + n) for n in ("AngleRot", "AngleTilt", "AnglePsi", "OriginXAngst", "OriginYAngst")]
    got = np.array([[float(row[c]) for c in columns] for row in rows])
    expected = []
    for rot, tilt, psi, x, y in PARTICLES:
        for z in positions:
            shift = np.sin(np.radians(tilt)) * z * RISE
            expected.append((rot - z * TWIST, tilt, psi, x + np.cos(np.radians(-psi)) * shift, y + np.sin(np.radians(-psi)) * shift))
    assert got.shape == (len(expected), 5)
    assert np.allclose(got, expected, atol=1e-4)


# --- relion_flex_analyse_mpi ---

NR_PARTICLES = 9


@pytest.fixture
def multibody(relion_bin, relion_runner, tmp_path):
    """The files of a multi-body refinement with two bodies: made from a small classification with two classes"""
    paths = generate_test_dataset(str(tmp_path), relion_bin, relion_runner, num_particles=NR_PARTICLES, size=32, angpix=1.0)
    r = _run([relion_bin / "relion_refine", "--i", paths["star_file"], "--ref", paths["initial_model"], "--o", tmp_path / "run",
              "--K", "2", "--iter", "1", "--ini_high", "15", "--particle_diameter", "25", "--ctf", "--healpix_order", "0",
              "--offset_range", "1", "--offset_step", "1", "--sym", "c1", "--j", "4", "--random_seed", "1"], tmp_path)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]

    model = (tmp_path / "run_it001_model.star").read_text()
    model = re.sub(r"(_rlnNrClasses\s+)2", r"\g<1>1", model)
    model = re.sub(r"(_rlnNrBodies\s+)1", r"\g<1>2", model)
    model = model.replace("data_model_classes", "data_model_bodies").replace("data_model_class_", "data_model_body_")
    model = model.replace("data_model_pdf_orient_class_", "data_model_pdf_orient_body_")
    (tmp_path / "bodies_model.star").write_text(model)

    data = (tmp_path / "run_it001_data.star").read_text()
    rng = np.random.default_rng(1)
    for body in (1, 2):
        data += (f"\ndata_images_body_{body}\n\nloop_\n_rlnAngleRot #1\n_rlnAngleTilt #2\n_rlnAnglePsi #3\n"
                 "_rlnOriginXAngst #4\n_rlnOriginYAngst #5\n")
        for _ in range(NR_PARTICLES):               # every particle has bodies in other places, so its own 3D model
            data += "%f %f %f %f %f\n" % (*(np.array([0, 90, 0]) + rng.normal(0, 8, 3)), *rng.normal(0, 1, 2))
    (tmp_path / "bodies_data.star").write_text(data)

    z, y, x = np.mgrid[0:32, 0:32, 0:32] - 16
    for body, centre in ((1, -6), (2, 6)):
        mask = (np.sqrt(x ** 2 + y ** 2 + (z - centre) ** 2) < 7).astype(np.float32)
        write_volume_mrc(mask, str(tmp_path / f"mask{body}.mrc"))
    (tmp_path / "bodies.star").write_text("\ndata_\n\nloop_\n_rlnBodyMaskName #1\n_rlnBodyRotateRelativeTo #2\n_rlnBodySigmaAngles #3\n"
                                          "_rlnBodySigmaOffsetAngst #4\nmask1.mrc 2 10 2\nmask2.mrc 1 10 2\n")
    return tmp_path


def _flex(relion_bin, d, out, ranks, model="bodies_model.star"):
    cmd = [relion_bin / ("relion_flex_analyse_mpi" if ranks else "relion_flex_analyse")]
    if ranks:
        cmd = ["mpirun", "--oversubscribe", "-n", ranks] + cmd
    return _run(cmd + ["--data", "bodies_data.star", "--model", model, "--bodies", "bodies.star", "--o", out, "--3dmodels",
                       "--size_3dmodels", "32"], d, timeout=120)


@pytest.mark.skipif(shutil.which("mpirun") is None, reason="no mpirun")
def test_flex_analyse_mpi(relion_bin, multibody):
    for ranks, out in ((0, "serial"), (2, "mpi")):
        r = _flex(relion_bin, multibody, out, ranks)
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    maps = {}
    for out in ("serial", "mpi"):
        files = sorted(multibody.glob(out + "_part*.mrc"))
        assert len(files) == NR_PARTICLES, f"{out}: {[f.name for f in files]}"
        maps[out] = [read_mrc(f) for f in files]
    assert not np.array_equal(maps["serial"][0], maps["serial"][1])
    for serial, mpi in zip(maps["serial"], maps["mpi"]):
        assert np.array_equal(serial, mpi)

    # the lists of all ranks together name every model once, with its particle
    def listed(files):
        found = {}
        for f in files:
            names, rows = _rows(f)
            for row in rows:
                found[row[names.index("_rlnImageName")]] = row[names.index("_rlnReferenceImage")].split("_part")[1]
        return found
    serial, mpi = listed([multibody / "serial_3dmodels.star"]), listed(multibody.glob("mpi_*_3dmodels.star"))
    assert len(serial) == NR_PARTICLES and serial == mpi


@pytest.mark.skipif(shutil.which("mpirun") is None, reason="no mpirun")
def test_flex_analyse_mpi_reports_an_error(relion_bin, multibody):
    r = _flex(relion_bin, multibody, "error", 2, model="missing_model.star")
    assert r.returncode != 0
    assert "missing_model.star" in r.stdout + r.stderr


# --- relion_helix_inimodel2d ---

def test_helix_inimodel2d_threads(relion_bin, tmp_path):
    n, size = 3000, 16                              # many lines, so that threads adding a column are likely to meet
    rng = np.random.default_rng(3)
    x, y = np.arange(size), np.arange(size) - size // 2
    images = np.empty((n, size, size), np.float32)
    for k in range(n):
        centre = 2.5 * np.sin(2 * np.pi * x / 32 + rng.uniform(0, 2 * np.pi))
        images[k] = np.exp(-(y[:, None] - centre) ** 2 / 3) + np.exp(-(y[:, None] + centre) ** 2 / 3)
    images += rng.normal(0, 0.3, images.shape)
    write_mrc(images, str(tmp_path / "averages.mrcs"), angpix=4.0)
    (tmp_path / "averages.star").write_text("\ndata_\n\nloop_\n_rlnReferenceImage #1\n_rlnClassDistribution #2\n"
                                            + "".join("%06d@averages.mrcs %f\n" % (k + 1, 1 / n) for k in range(n)))

    def run(name, threads):
        r = _run([relion_bin / "relion_helix_inimodel2d", "--i", "averages.star", "--o", name, "--crossover_distance", "64",
                  "--angpix", "4", "--iter", "1", "--K", "1", "--search_shift", "4", "--search_size", "0", "--random_seed", "1",
                  "--j", threads], tmp_path)
        assert r.returncode == 0, f"{name}: exit {r.returncode} " + r.stderr[-1000:]
        return _rows(tmp_path / f"{name}_it001.star")

    names, rows = run("serial", 1)
    assert len(rows) == n
    assert {"_rlnOriginYAngst", "_rlnAnglePsi"} <= set(names)
    for i in range(10):
        got_names, got = run(f"threads{i}", 16)
        assert sorted(got_names) == sorted(names)
        order = [got_names.index(c) for c in names]
        assert [[row[c] for c in order] for row in got] == rows
