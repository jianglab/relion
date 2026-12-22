"""Virtual particles are bitwise identical to extracted ones.

relion_preprocess --virtual writes .vstack descriptors instead of particle
images, and the particles are computed from the micrographs when read. The
contract that makes this safe to adopt is that a virtual particle is exactly
the particle relion_preprocess would have written with the same options. These
tests extract the same synthetic micrographs both ways and compare every pixel,
reading both sets through relion_stack_create (which goes through the ordinary
image reader, as every other program does).

Run with RELION_BIN_DIR pointing at a built RELION bin directory.
"""
import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

NX, NY = 360, 300


# ---------------------------------------------------------------------------
# Small file helpers (no external STAR/MRC libraries needed)
# ---------------------------------------------------------------------------

def write_mrc(path, data, mode=2):
    """Minimal MRC writer: float32 (mode 2) or float16 (mode 12), no extended header."""
    data = np.asarray(data, dtype=np.float32 if mode == 2 else np.float16)
    ny, nx = data.shape
    header = np.zeros(256, dtype=np.int32)
    header[0:3] = (nx, ny, 1)
    header[3] = mode
    header[7:10] = (nx, ny, 1)
    hf = header.view(np.float32)
    hf[10:13] = (nx * 1.5, ny * 1.5, 1.5)         # cell: pixel size 1.5 A
    hf[13:16] = 90.0
    header[16:19] = (1, 2, 3)
    header[52] = int.from_bytes(b"MAP ", "little")
    header[53] = int.from_bytes(bytes([0x44, 0x44, 0, 0]), "little")
    with open(path, "wb") as f:
        f.write(header.tobytes())
        f.write(data.tobytes())


def read_mrc_stack(path):
    with open(path, "rb") as f:
        raw = f.read()
    h = np.frombuffer(raw[:1024], dtype=np.int32)
    nx, ny, nz, mode, nsymbt = h[0], h[1], h[2], h[3], h[23]
    dtype = {2: np.float32, 12: np.float16}[int(mode)]
    return np.frombuffer(raw[1024 + nsymbt:], dtype=dtype).reshape(nz, ny, nx).astype(np.float64)


def micrograph(seed):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:NY, 0:NX]
    blobs = sum(np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / 90.0)
                for cx, cy in rng.uniform(0, [NX, NY], size=(25, 2)))
    return 5.0 * blobs + 0.02 * y + rng.normal(0, 1, (NY, NX))


def write_loop(path, blocks):
    """blocks: list of (name, [labels], [rows])"""
    with open(path, "w") as f:
        for name, labels, rows in blocks:
            f.write(f"\n# version 50001\n\ndata_{name}\n\nloop_\n")
            for i, lab in enumerate(labels):
                f.write(f"_rln{lab} #{i + 1}\n")
            for row in rows:
                f.write(" ".join(str(v) for v in row) + "\n")
            f.write("\n")


def read_particles(path):
    """Labels and rows of the data_particles block of a STAR file."""
    labels, rows, inside = [], [], False
    with open(path) as f:
        lines = f.readlines()
    for line in lines:
        s = line.strip()
        if s.startswith("data_"):
            inside = (s == "data_particles")
            continue
        if not inside or not s or s == "loop_" or s.startswith("#"):
            continue
        if s.startswith("_rln"):
            labels.append(s.split()[0][4:])
        else:
            rows.append(s.split())
    return labels, rows


# ---------------------------------------------------------------------------
# A tiny project: two micrographs with CTF, coordinates including edge cases
# ---------------------------------------------------------------------------

@pytest.fixture
def project(tmp_path):
    (tmp_path / "Micrographs").mkdir()
    (tmp_path / "Coords").mkdir()

    coords = {
        # centre, near and hanging off each edge, and fractional coordinates
        "mic001": [(180, 150), (60.4, 70.7), (8, 9), (NX - 4, 150), (180, NY - 6.2), (250.9, 99.5)],
        "mic002": [(100, 100), (300.5, 210.2), (3.7, NY - 2), (200, 12), (NX - 30, 40)],
    }
    mic_rows, coord_rows = [], []
    for k, (name, cs) in enumerate(coords.items()):
        write_mrc(tmp_path / "Micrographs" / f"{name}.mrc", micrograph(k + 1),
                  mode=12 if k == 1 else 2)   # one float16, one float32 micrograph
        write_loop(tmp_path / "Coords" / f"{name}.star",
                   [("", ["CoordinateX", "CoordinateY"], cs)])
        mic_rows.append([f"Micrographs/{name}.mrc", 1, 12000 + 500 * k, 11800 + 500 * k, 30.0])
        coord_rows.append([f"Micrographs/{name}.mrc", f"Coords/{name}.star"])

    write_loop(tmp_path / "micrographs_ctf.star", [
        ("optics", ["OpticsGroupName", "OpticsGroup", "MicrographPixelSize", "Voltage",
                    "SphericalAberration", "AmplitudeContrast"],
         [["opticsGroup1", 1, 1.5, 300, 2.7, 0.1]]),
        ("micrographs", ["MicrographName", "OpticsGroup", "DefocusU", "DefocusV", "DefocusAngle"],
         mic_rows),
    ])
    write_loop(tmp_path / "coords.star",
               [("coordinate_files", ["MicrographName", "MicrographCoordinates"], coord_rows)])
    return tmp_path


def run(relion_bin, project, args, env_extra=None, prefix=()):
    env = dict(os.environ)
    env["RELION_VPARTICLE_CACHE"] = str(project / "vcache")
    env.pop("RELION_VIRTUAL_PARTICLES", None)
    if env_extra:
        env.update(env_extra)
    r = subprocess.run(list(prefix) + [str(relion_bin / args[0])] + args[1:], cwd=project, env=env,
                       capture_output=True, text=True, timeout=600)
    return r


def extract(relion_bin, project, outdir, options, virtual):
    (project / outdir).mkdir(parents=True, exist_ok=True)
    args = ["relion_preprocess", "--i", "micrographs_ctf.star",
            "--part_star", f"{outdir}/particles.star", "--part_dir", f"{outdir}/",
            "--extract"] + options + (["--virtual"] if virtual else ["--no_virtual"])
    r = run(relion_bin, project, args)
    assert r.returncode == 0, r.stdout + r.stderr
    return project / outdir / "particles.star"


def materialise(relion_bin, project, star, out):
    r = run(relion_bin, project, ["relion_stack_create", "--i", str(star), "--o", out])
    assert r.returncode == 0, r.stdout + r.stderr
    return read_mrc_stack(project / f"{out}.mrcs")


def assert_same_particles(relion_bin, project, real_star, virtual_star):
    a = materialise(relion_bin, project, real_star, "cmp_real")
    b = materialise(relion_bin, project, virtual_star, "cmp_virtual")
    assert a.shape == b.shape
    assert np.array_equal(a, b), f"max |diff| {np.abs(a - b).max()}"

    # And the metadata is the same apart from the stack file each name points at
    la, ra = read_particles(real_star)
    lb, rb = read_particles(virtual_star)
    assert la == lb
    i = la.index("ImageName")
    assert [r[:i] + r[i + 1:] for r in ra] == [r[:i] + r[i + 1:] for r in rb]
    assert all(r[i].endswith(".mrcs") for r in ra)
    assert all(r[i].endswith(".vstack") for r in rb)
    assert [r[i].split("@")[0] for r in ra] == [r[i].split("@")[0] for r in rb]
    return a


# ---------------------------------------------------------------------------

@pytest.mark.parametrize("options", [
    # binned, normalised, inverted, float16: the usual first extraction
    ["--extract_size", "64", "--scale", "48", "--norm", "--bg_radius", "18",
     "--white_dust", "-1", "--black_dust", "-1", "--invert_contrast", "--float16"],
    # full size, float32, plain mean subtraction
    ["--extract_size", "56", "--norm", "--bg_radius", "20", "--no_ramp"],
    # re-windowed after rescaling, no normalisation
    ["--extract_size", "80", "--scale", "60", "--window", "48"],
], ids=["binned_float16", "fullsize_float32", "rewindowed"])
def test_virtual_particles_match_extracted(relion_bin, project, options):
    opts = ["--coord_list", "coords.star"] + options
    real = extract(relion_bin, project, "Extract/real", opts, virtual=False)
    virt = extract(relion_bin, project, "Extract/virtual", opts, virtual=True)

    # No particle pixels written for the virtual set
    assert not list((project / "Extract/virtual").rglob("*.mrcs"))
    assert list((project / "Extract/virtual").rglob("*.vstack"))

    particles = assert_same_particles(relion_bin, project, real, virt)
    assert particles.shape[0] == 11


def test_recentred_reextraction_matches(relion_bin, project):
    """Re-extraction moves the boxes by the refined offsets: the path most
    likely to disagree, since the coordinates are computed rather than read."""
    opts = ["--coord_list", "coords.star", "--extract_size", "64", "--norm", "--bg_radius", "20"]
    first = extract(relion_bin, project, "Extract/first", opts, virtual=False)

    # Pretend a refinement found sub-pixel and multi-pixel offsets
    labels, rows = read_particles(first)
    rng = np.random.default_rng(7)
    labels2 = labels + ["OriginXAngst", "OriginYAngst"]
    rows2 = [r + [f"{x:.4f}", f"{y:.4f}"] for r, (x, y) in zip(rows, rng.uniform(-9, 9, (len(rows), 2)))]
    optics = Path(first).read_text().split("data_particles")[0]
    write_loop(project / "refined_particles.tmp", [("particles", labels2, rows2)])
    (project / "refined.star").write_text(optics + (project / "refined_particles.tmp").read_text())

    reopts = ["--reextract_data_star", "refined.star", "--recenter", "--recenter_x", "0",
              "--recenter_y", "0", "--recenter_z", "0", "--extract_size", "72", "--scale", "48",
              "--norm", "--bg_radius", "16", "--invert_contrast", "--float16"]
    real = extract(relion_bin, project, "Extract/re_real", reopts, virtual=False)
    virt = extract(relion_bin, project, "Extract/re_virtual", reopts, virtual=True)
    assert_same_particles(relion_bin, project, real, virt)


def test_reextraction_from_imported_picks(relion_bin, project):
    """Picks that were never extracted, as relion_import_cryosparc writes a
    filament tracer job: no particle images, rlnImageSize 0 in the optics
    table, and helical columns. Re-extraction must accept them, use its own
    box, and carry the helical columns through."""
    picks = [("Micrographs/mic001.mrc", 180, 150, 1), ("Micrographs/mic001.mrc", 200, 160, 1),
             ("Micrographs/mic002.mrc", 100, 100, 1), ("Micrographs/mic002.mrc", 120, 110, 2)]
    write_loop(project / "picks.star", [
        ("optics", ["OpticsGroupName", "OpticsGroup", "MicrographOriginalPixelSize",
                    "MicrographPixelSize", "ImagePixelSize", "ImageDimensionality",
                    "ImageSize", "Voltage", "SphericalAberration", "AmplitudeContrast"],
         [["opticsGroup1", 1, 1.5, 1.5, 1.5, 2, 0, 300, 2.7, 0.1]]),
        ("particles", ["MicrographName", "CoordinateX", "CoordinateY", "DefocusU", "DefocusV",
                       "DefocusAngle", "OpticsGroup", "HelicalTubeID", "AngleTiltPrior",
                       "AnglePsiPrior", "AnglePsiFlipRatio", "HelicalTrackLengthAngst"],
         [[m, x, y, 12000, 11800, 30.0, 1, t, 90.0, -26.6, 0.5, 30.0 * i]
          for i, (m, x, y, t) in enumerate(picks)]),
    ])

    star = extract(relion_bin, project, "Extract/from_picks",
                   ["--reextract_data_star", "picks.star", "--extract_size", "64"], virtual=False)

    labels, rows = read_particles(star)
    assert len(rows) == 4
    for lab in ("HelicalTubeID", "AngleTiltPrior", "AnglePsiPrior",
                "AnglePsiFlipRatio", "HelicalTrackLengthAngst"):
        assert lab in labels, f"lost {lab}"
    assert [int(r[labels.index("HelicalTubeID")]) for r in rows] == [1, 1, 1, 2]
    assert all(float(r[labels.index("AnglePsiPrior")]) == pytest.approx(-26.6) for r in rows)
    # Coordinates are unchanged: picks have no offsets to apply
    assert [(float(r[labels.index("CoordinateX")]), float(r[labels.index("CoordinateY")]))
            for r in rows] == [(x, y) for _, x, y, _ in picks]
    # The extracted particles have the extraction box, not the placeholder
    optics = Path(star).read_text().split("data_particles")[0]
    olabels = [l.split()[0] for l in optics.splitlines() if l.startswith("_rln")]
    orow = [l.split() for l in optics.splitlines()
            if l.strip() and not l.startswith(("_", "#", "data_", "loop_"))][0]
    assert int(orow[olabels.index("_rlnImageSize")]) == 64


def test_environment_variable_sets_the_default(relion_bin, project):
    opts = ["--coord_list", "coords.star", "--extract_size", "48"]
    (project / "Extract/env").mkdir(parents=True)
    args = ["relion_preprocess", "--i", "micrographs_ctf.star", "--part_star", "Extract/env/particles.star",
            "--part_dir", "Extract/env/", "--extract"] + opts
    r = run(relion_bin, project, args, {"RELION_VIRTUAL_PARTICLES": "1"})
    assert r.returncode == 0, r.stdout + r.stderr
    assert list((project / "Extract/env").rglob("*.vstack"))
    assert not list((project / "Extract/env").rglob("*.mrcs"))

    # --no_virtual wins over the environment
    (project / "Extract/env2").mkdir(parents=True)
    args2 = [a.replace("Extract/env/", "Extract/env2/") for a in args] + ["--no_virtual"]
    r = run(relion_bin, project, args2, {"RELION_VIRTUAL_PARTICLES": "1"})
    assert r.returncode == 0, r.stdout + r.stderr
    assert list((project / "Extract/env2").rglob("*.mrcs"))


@pytest.mark.parametrize("option,message", [
    # CTF phase flipping cannot be expressed yet
    (["--phase_flip"], "phase flipping"),
    # dust removal fills pixels with random numbers: never the same particle twice
    (["--norm", "--bg_radius", "20", "--white_dust", "5"], "dust removal"),
], ids=["phase_flip", "dust"])
def test_unsupported_recipes_are_refused(relion_bin, project, option, message):
    """Refuse rather than approximate."""
    (project / "Extract/bad").mkdir(parents=True)
    r = run(relion_bin, project, ["relion_preprocess", "--i", "micrographs_ctf.star",
            "--coord_list", "coords.star", "--part_star", "Extract/bad/particles.star",
            "--part_dir", "Extract/bad/", "--extract", "--extract_size", "64",
            "--virtual"] + option)
    assert r.returncode != 0
    assert message in (r.stdout + r.stderr)


def test_particles_survive_deleting_the_cache(relion_bin, project):
    opts = ["--coord_list", "coords.star", "--extract_size", "64", "--scale", "48",
            "--norm", "--bg_radius", "18", "--float16"]
    virt = extract(relion_bin, project, "Extract/v", opts, virtual=True)
    first = materialise(relion_bin, project, virt, "cmp_first")
    assert list((project / "vcache").rglob("*.vpc"))

    subprocess.run(["rm", "-rf", str(project / "vcache")], check=True)
    again = materialise(relion_bin, project, virt, "cmp_again")
    assert np.array_equal(first, again)


# ---------------------------------------------------------------------------
# CTF premultiplication in a big box, then the cut: the CTF follows the STAR file
# ---------------------------------------------------------------------------

def set_micrograph_defocus(project, star, shift, fu, fv):
    """micrographs_ctf.star with every defocus moved by `shift` + fu (U) or + fv (V) A."""
    text = (project / "micrographs_ctf.star").read_text()
    for u, v in [(12000, 11800), (12500, 12300)]:
        text = text.replace(f" {u} {v} ", f" {u + shift + fu:.9f} {v + shift + fv:.9f} ")
    (project / star).write_text(text)


@pytest.mark.parametrize("options", [
    ["--extract_size", "64", "--premultiply_extract_size", "128", "--scale", "48", "--norm",
     "--bg_radius", "18", "--invert_contrast", "--float16"],
    ["--extract_size", "56", "--norm", "--bg_radius", "20", "--ctf_intact_first_peak"],
    # per particle from its defocus, so the defocus edit below also changes the box
    ["--extract_size", "64", "--premultiply_extract_size", "auto", "--scale", "48", "--norm",
     "--bg_radius", "18", "--invert_contrast"],
], ids=["big_box_binned", "same_box_intact_first_peak", "auto_box"])
def test_premultiplied_virtual_particles_follow_the_ctf(relion_bin, project, options):
    # More digits than the 6 decimals a STAR file keeps, so the read-back round-off must not
    # count as a change; "b" is what the edit below writes, to the digit
    set_micrograph_defocus(project, "mics_a.star", 0, 0.123456789, 0.987654321)
    set_micrograph_defocus(project, "mics_b.star", 700, 0.123457, 0.987654)
    opts = ["--coord_list", "coords.star", "--premultiply_ctf"] + options

    def extract_from(mics, outdir, virtual):
        (project / outdir).mkdir(parents=True, exist_ok=True)
        r = run(relion_bin, project, ["relion_preprocess", "--i", mics, "--part_star", f"{outdir}/particles.star",
                                      "--part_dir", f"{outdir}/", "--extract"] + opts
                + (["--virtual"] if virtual else ["--no_virtual"]))
        assert r.returncode == 0, r.stdout + r.stderr
        return project / outdir / "particles.star"

    real_a = extract_from("mics_a.star", "Extract/real_a", False)
    real_b = extract_from("mics_b.star", "Extract/real_b", False)
    virt = extract_from("mics_a.star", "Extract/virt", True)
    assert "rlnVirtualCtf" in next((project / "Extract/virt").rglob("*.vstack")).read_text()

    # Bitwise what relion_preprocess wrote, edge particles included
    a = assert_same_particles(relion_bin, project, real_a, virt)
    b = materialise(relion_bin, project, real_b, "cmp_b")
    assert not np.array_equal(a, b)

    # CTF refinement moved the defocus: the virtual particles are recomputed with it
    labels, rows = read_particles(virt)
    iu, iv = labels.index("DefocusU"), labels.index("DefocusV")
    for r in rows:
        r[iu], r[iv] = f"{float(r[iu]) + 700:.6f}", f"{float(r[iv]) + 700:.6f}"
    optics = Path(virt).read_text().split("data_particles")[0]
    write_loop(project / "virt_b.tmp", [("particles", labels, rows)])
    (project / "virt_b.star").write_text(optics + (project / "virt_b.tmp").read_text())
    assert np.array_equal(materialise(relion_bin, project, project / "virt_b.star", "cmp_vb"), b)

    # and the old CTF still gives the old particles (not counting cache entries: a short run
    # may exit before its background builders finish, which drops their entries by design)
    assert np.array_equal(materialise(relion_bin, project, virt, "cmp_va"), a)


def with_aberrations(star, out, mag, zernike):
    """`star` with an anisotropic magnification and even Zernike coefficients in its optics group."""
    head, body = Path(star).read_text().split("data_particles")
    lines = head.splitlines()
    n = sum(1 for l in lines if l.startswith("_rln"))
    i = max(k for k, l in enumerate(lines) if l.startswith("_rln"))
    labels = ["MagMat00", "MagMat01", "MagMat10", "MagMat11", "EvenZernike"]
    lines[i + 1:i + 1] = [f"_rln{lab} #{n + 1 + k}" for k, lab in enumerate(labels)]
    lines = [l + " " + " ".join(f"{m:.6f}" for m in mag) + " [" + ",".join(f"{z:.6f}" for z in zernike) + "]"
             if l.split()[:1] == ["opticsGroup1"] else l for l in lines]
    Path(out).write_text("\n".join(lines) + "\ndata_particles" + body)
    return out


def test_premultiplied_virtual_particles_with_aberrations(relion_bin, project):
    """Anisotropic magnification and symmetric aberrations are part of the CTF a particle is
    premultiplied with: bitwise what relion_preprocess writes, also after they change."""
    base = extract(relion_bin, project, "Extract/base", ["--coord_list", "coords.star", "--extract_size", "64"],
                   virtual=False)
    a = with_aberrations(base, project / "ab_a.star", [1.01, 0.004, -0.003, 0.995], [0.3, -0.2, 2.5, 0.1, -0.4, 1.8])
    b = with_aberrations(base, project / "ab_b.star", [0.99, -0.002, 0.005, 1.008], [-0.5, 0.4, -3.0, 0.2, 0.6, -2.2])
    opts = ["--extract_size", "64", "--premultiply_ctf", "--premultiply_extract_size", "128", "--norm", "--bg_radius", "20"]

    def reextract(data, outdir, virtual):
        (project / outdir).mkdir(parents=True, exist_ok=True)
        r = run(relion_bin, project, ["relion_preprocess", "--i", "micrographs_ctf.star", "--reextract_data_star", str(data),
                                      "--part_star", f"{outdir}/particles.star", "--part_dir", f"{outdir}/", "--extract"]
                + opts + (["--virtual"] if virtual else ["--no_virtual"]))
        assert r.returncode == 0, r.stdout + r.stderr
        return project / outdir / "particles.star"

    real_a = reextract(a, "Extract/real_a", False)
    real_b = reextract(b, "Extract/real_b", False)
    virt = reextract(a, "Extract/virt", True)
    pa = assert_same_particles(relion_bin, project, real_a, virt)
    pb = materialise(relion_bin, project, real_b, "cmp_b")
    plain = materialise(relion_bin, project, reextract(base, "Extract/plain_ctf", False), "cmp_plain")
    assert not np.array_equal(pa, pb) and not np.array_equal(pa, plain)

    # CTF refinement changed them: the virtual particles follow
    optics_b = Path(real_b).read_text().split("data_particles")[0]
    (project / "virt_b.star").write_text(optics_b + "data_particles" + Path(virt).read_text().split("data_particles")[1])
    assert np.array_equal(materialise(relion_bin, project, project / "virt_b.star", "cmp_vb"), pb)


def optics_row(star):
    lines = [l.split() for l in Path(star).read_text().split("data_particles")[0].splitlines()]
    labels = [l[0][4:] for l in lines if l and l[0].startswith("_rln")]
    return dict(zip(labels, next(l for l in lines if l and l[0] == "opticsGroup1")))


@pytest.mark.parametrize("fit, mpi, fitted, as_mrcs", [
    (["--fit_defocus", "--fit_mode", "fpmff", "--kmin_defocus", "10"], False, [], False),
    (["--fit_defocus", "--fit_mode", "fpmff", "--kmin_defocus", "10"], False, [], True),
    (["--fit_defocus", "--fit_mode", "fpmff", "--kmin_defocus", "10", "--ctf_pad"], False, [], False),
    (["--fit_beamtilt", "--kmin_tilt", "10", "--fit_aberr"], False, ["BeamTiltX", "BeamTiltY", "EvenZernike"], False),
    (["--fit_aniso", "--kmin_mag", "10"], False, ["MagMat00", "MagMat01"], False),
    (["--fit_defocus", "--fit_mode", "fpmff", "--kmin_defocus", "10", "--fit_beamtilt", "--kmin_tilt", "10"], True,
     ["BeamTiltX"], False),
], ids=["defocus", "defocus_mrcs_names", "defocus_ctf_pad", "beamtilt_aberrations", "magnification",
        "defocus_beamtilt_mpi"])
def test_ctf_refinement_fits_virtual_particles_as_plain(relion_bin, project, fit, mpi, fitted, as_mrcs):
    """CTF refinement fits premultiplied virtual particles as the plain particles their
    micrographs give (on the premultiplied pixels the defocus fit is about twice as noisy):
    every fitted value is the same to the digit as for plain extraction (serially), and the
    output stays premultiplied. Descriptors named .mrcs, as relion_stacks_to_virtual leaves
    the stacks it converts, are told by their contents."""
    from fixtures import write_postprocess_star, write_volume_mrc
    plain_opts = ["--coord_list", "coords.star", "--extract_size", "64", "--norm", "--bg_radius", "20"]
    plain = extract(relion_bin, project, "Extract/plain", plain_opts, virtual=False)
    virt = extract(relion_bin, project, "Extract/virt",
                   plain_opts + ["--premultiply_ctf", "--premultiply_extract_size", "128"], virtual=True)
    if as_mrcs:
        for p in (project / "Extract/virt").rglob("*.vstack"):
            p.rename(p.with_suffix(".mrcs"))
        virt.write_text(virt.read_text().replace(".vstack", ".mrcs"))
        assert ".vstack" not in virt.read_text()

    z, y, x = np.mgrid[-32:32, -32:32, -32:32]
    rng = np.random.default_rng(7)
    vol = sum(np.exp(-((x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2) / 8.0)
              for c in rng.uniform(-12, 12, size=(30, 3)))
    write_volume_mrc(vol.astype(np.float32), project / "ref.mrc", angpix=1.5)
    write_volume_mrc(np.ones_like(vol, dtype=np.float32), project / "mask.mrc", angpix=1.5)
    write_postprocess_star(project / "pp.star", "ref.mrc", "ref.mrc", size=64, angpix=1.5)

    def refine(star, out, mpi=False):
        text = Path(star).read_text()
        labels, rows = read_particles(star)
        extra = ["AngleRot", "AngleTilt", "AnglePsi", "OriginXAngst", "OriginYAngst", "RandomSubset"]
        rows = [r + [f"{10 * k}", f"{7 * k}", f"{13 * k}", "0", "0", str(1 + k % 2)] for k, r in enumerate(rows)]
        write_loop(project / "tmp.star", [("particles", labels + extra, rows)])
        (project / f"{out}.star").write_text(text.split("data_particles")[0] + (project / "tmp.star").read_text())
        r = run(relion_bin, project, ["relion_ctf_refine_mpi" if mpi else "relion_ctf_refine", "--i", f"{out}.star",
                                      "--f", "pp.star", "--m1", "ref.mrc", "--m2", "ref.mrc", "--mask", "mask.mrc",
                                      "--o", f"{out}/", "--j", "1"] + fit,
                prefix=("mpirun", "-np", "3") if mpi else ())
        assert r.returncode == 0, r.stdout + r.stderr
        return project / f"{out}.star", project / out / "particles_ctf_refine.star", r.stdout

    in_plain, out_plain, _ = refine(plain, "ctf_plain")
    _, out_virt, log = refine(virt, "ctf_virt", mpi)
    assert "fitted as plain particles" in log

    # The fit changed something, and every fitted value is the same
    lp, rp = read_particles(out_plain)
    lv, rv = read_particles(out_virt)
    li, ri = read_particles(in_plain)
    same = [c for c in lp if c != "ImageName"]
    assert set(same) <= set(lv)
    op, ov, oi = optics_row(out_plain), optics_row(out_virt), optics_row(in_plain)
    assert rp != [[r[li.index(c)] if c in li else None for c in lp] for r in ri] or set(op) - set(oi)
    assert set(fitted) <= set(op) - set(oi)
    assert [[r[lp.index(c)] for c in same] for r in rp] == [[r[lv.index(c)] for c in same] for r in rv]
    assert {k: v for k, v in op.items() if k != "CtfDataAreCtfPremultiplied"} == \
           {k: v for k, v in ov.items() if k != "CtfDataAreCtfPremultiplied"}
    assert ov["CtfDataAreCtfPremultiplied"] == "1"


# ---------------------------------------------------------------------------
# relion_stacks_to_virtual: converting existing Extract jobs in place
# ---------------------------------------------------------------------------

def extract_job(relion_bin, project, job, options):
    """A real (stack) Extract job laid out as the pipeline does, note.txt included."""
    outdir = f"Extract/{job}"
    star = extract(relion_bin, project, outdir, options, virtual=False)
    args = " ".join(["--i", "micrographs_ctf.star", "--part_star", f"{outdir}/particles.star",
                     "--part_dir", f"{outdir}/", "--extract"] + options)
    (project / outdir / "note.txt").write_text(
        f" ++++ Executing new job on Sat Sep 26 2026\n ++++ with the following command(s): \n"
        f"`which relion_preprocess` {args}   --pipeline_control {outdir}/\n ++++ \n")
    return star


def downstream_subset(project, star, out):
    """Every other particle, as a Select job would leave them: names untouched."""
    text = Path(star).read_text()
    head, body = text.split("data_particles")
    lines = body.splitlines()
    first_row = next(i for i, l in enumerate(lines) if l.strip() and not l.strip().startswith(("_", "loop_", "#")))
    rows = [l for l in lines[first_row:] if l.strip()]
    (project / out).write_text(head + "data_particles" + "\n".join(lines[:first_row] + rows[::2]) + "\n")
    return project / out


def stack_files(project, job):
    return sorted((project / "Extract" / job).rglob("*.mrcs"))


def is_descriptor(path):
    with open(path, "rb") as f:
        return f.read(31) == b"# RELION virtual particle stack"


def convert(relion_bin, project, *extra):
    r = run(relion_bin, project, ["relion_stacks_to_virtual", "--j", "4"] + list(extra))
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout


def test_converting_a_project_keeps_every_particle(relion_bin, project):
    extract_job(relion_bin, project, "job010", ["--coord_list", "coords.star", "--extract_size", "64",
                "--scale", "48", "--norm", "--bg_radius", "18", "--invert_contrast", "--float16"])
    extract_job(relion_bin, project, "job011", ["--coord_list", "coords.star", "--extract_size", "56",
                "--norm", "--bg_radius", "20", "--no_ramp"])
    # Dust removal fills pixels with random values: must be left exactly as it is
    extract_job(relion_bin, project, "job013", ["--coord_list", "coords.star", "--extract_size", "56",
                "--norm", "--bg_radius", "20", "--white_dust", "5", "--black_dust", "5"])
    dusty = {p: p.read_bytes() for p in stack_files(project, "job013")}
    # Many real projects have the per-micrograph *_extract.star files cleaned
    # away; the particle lists then come from the job's particles.star
    for p in (project / "Extract/job011").rglob("*_extract.star"):
        p.unlink()
    selected = downstream_subset(project, project / "Extract/job010/particles.star", "selected.star")

    before = {j: materialise(relion_bin, project, project / f"Extract/{j}/particles.star", f"before_{j}")
              for j in ("job010", "job011")}
    before_sel = materialise(relion_bin, project, selected, "before_sel")
    stars = {p: p.read_bytes() for p in project.rglob("*.star")}
    sizes = {p: p.stat().st_size for j in ("job010", "job011") for p in stack_files(project, j)}

    # A dry run writes nothing
    out = convert(relion_bin, project)
    assert "dry run" in out and out.count(" identical") >= 2
    assert {p: p.stat().st_size for p in sizes} == sizes

    out = convert(relion_bin, project, "--convert")
    assert "replaced" in out
    for p in sizes:
        assert is_descriptor(p), p
        assert p.stat().st_size < sizes[p]

    # No STAR file changed, and every particle - through the Extract jobs'
    # own STAR files and through a downstream selection - is the same
    assert {p: p.read_bytes() for p in stars} == stars
    for j in ("job010", "job011"):
        assert np.array_equal(before[j], materialise(relion_bin, project,
                              project / f"Extract/{j}/particles.star", f"after_{j}"))
    assert np.array_equal(before_sel, materialise(relion_bin, project, selected, "after_sel"))

    # The dust-removal job was skipped and is byte for byte as it was
    assert "dust removal" in out
    assert {p: p.read_bytes() for p in dusty} == dusty

    # Extracted here (whole-pixel coordinates): no truncated-centre note
    assert "RELION_COORD_CENTRE" not in out, out

    # Converting again finds nothing left to do
    assert "already virtual" in convert(relion_bin, project, "--convert")


def edit_descriptor(path, change):
    path.write_text(change(path.read_text()))


def recorded_fftw(path):
    return re.search(r"^_rlnVirtualFftw +(\S+)", path.read_text(), re.M).group(1)


def without_records(text):
    """A descriptor as written before the FFTW library and the checksums were recorded."""
    head, body = text.split("data_particles")
    head = re.sub(r"_rlnVirtualFftw .*\n", "", head)
    body = re.sub(r"_rlnVirtualPixelChecksum.*\n", "", body)
    return head + "data_particles" + re.sub(r" +[0-9a-f]{16} *$", "", body, flags=re.M)


def test_conversion_records_fftw_and_checksums(relion_bin, project):
    """The FFTW library a stack was verified with and a hash of each particle are
    recorded, and --check_converted compares the hashes with the pixels now."""
    extract_job(relion_bin, project, "job030", ["--coord_list", "coords.star", "--extract_size", "64",
                "--scale", "48", "--norm", "--bg_radius", "18", "--invert_contrast", "--float16"])
    extract_job(relion_bin, project, "job031", ["--coord_list", "coords.star", "--extract_size", "56",
                "--norm", "--bg_radius", "20"])
    star = project / "Extract/job030/particles.star"
    before = materialise(relion_bin, project, star, "before_fftw")
    convert(relion_bin, project, "--convert")
    stacks = stack_files(project, "job030")
    fftw = recorded_fftw(stacks[0])
    assert "fftw" in fftw.lower()
    log = (project / "Extract/job030/virtual_conversion.log").read_text().splitlines()
    assert log[0].startswith("# 20") and log[0].endswith("FFTW library: " + fftw), log[0]

    files = {p: p.read_bytes() for p in (project / "Extract").rglob("*") if p.is_file()}
    out = convert(relion_bin, project, "--check_converted")
    n30, n31 = len(stacks), len(stack_files(project, "job031"))
    assert f"virtual stacks {n30}: {n30} unchanged" in out, out
    assert f"{n30} made with FFTW {fftw}" in out, out
    assert f"Total: {n30 + n31} of {n30 + n31} stacks with checksums unchanged." in out, out
    assert {p: p.read_bytes() for p in files} == files

    # One particle that no longer comes out as recorded
    def spoil_first(text):
        at = text.index("_rlnVirtualPixelChecksum")
        return text[:at] + re.sub(r"[0-9a-f]{16}", "0" * 16, text[at:], count=1)
    edit_descriptor(stacks[0], spoil_first)
    out = convert(relion_bin, project, "--job", "Extract/job030", "--check_converted")
    assert re.search(r"1 of \d+ particles have CHANGED", out), out
    assert f"{n30 - 1} unchanged, 1 CHANGED" in out, out

    # Descriptors from before this was recorded are read as ever, and said to have nothing to check
    for p in stacks:
        edit_descriptor(p, without_records)
        assert "Fftw" not in p.read_text() and "Checksum #" not in p.read_text()
    out = convert(relion_bin, project, "--job", "Extract/job030", "--check_converted")
    assert f"{n30} without checksums" in out and "CHANGED" not in out, out
    assert f"{n30} made with FFTW not recorded" in out, out
    assert np.array_equal(before, materialise(relion_bin, project, star, "after_fftw"))

    r = run(relion_bin, project, ["relion_stacks_to_virtual", "--convert", "--check_converted"])
    assert r.returncode != 0 and "not both" in r.stdout + r.stderr


def test_recording_checksums_in_stacks_converted_earlier(relion_bin, project):
    options = ["--coord_list", "coords.star", "--extract_size", "64", "--scale", "48", "--norm", "--bg_radius", "18"]
    extract_job(relion_bin, project, "job034", options)
    extract(relion_bin, project, "Extract/job035", options, virtual=True)
    convert(relion_bin, project, "--convert")
    stacks = stack_files(project, "job034")
    fftw = recorded_fftw(stacks[0])
    new = {p: p.read_text() for p in stacks}
    extracted = {p: p.read_text() for p in (project / "Extract/job035").rglob("*.vstack")}
    for p in stacks:
        edit_descriptor(p, without_records)
    log = project / "Extract/job034/virtual_conversion.log"
    log_before = log.read_text()

    # The descriptors a conversion writes today; ones that were never real stacks are not touched
    out = convert(relion_bin, project, "--record_checksums")
    assert f"converted stacks {len(stacks)}: recorded in {len(stacks)}, 0 had checksums" in out, out
    assert {p: p.read_text() for p in stacks} == new
    assert {p: p.read_text() for p in extracted} == extracted
    assert log.read_text().startswith(log_before)
    assert f"{fftw}; checksums recorded in {len(stacks)} stacks converted earlier" in log.read_text()
    assert f"{len(stacks)} unchanged" in convert(relion_bin, project, "--check_converted")

    # Nothing left to do; and nothing is written
    log_before = log.read_text()
    assert f"recorded in 0, {len(stacks)} had checksums" in convert(relion_bin, project, "--record_checksums")
    assert {p: p.read_text() for p in stacks} == new and log.read_text() == log_before

    # Made with another library, or a link: left as it is, and the others go on
    edit_descriptor(stacks[0], lambda t: without_records(t).replace(
        "_rlnVirtualFloat16", "_rlnVirtualFftw   fftw-3.3.8-other\n_rlnVirtualFloat16"))
    other = stacks[0].read_text()
    edit_descriptor(stacks[1], without_records)
    out = convert(relion_bin, project, "--record_checksums")
    assert "left as it is: made with the FFTW library fftw-3.3.8-other" in out, out
    assert "recorded in 1, 0 had checksums, 1 left as they are" in out, out
    assert stacks[0].read_text() == other and stacks[1].read_text() == new[stacks[1]]

    edit_descriptor(stacks[1], without_records)
    real = stacks[1].with_name("elsewhere.star")
    stacks[1].rename(real)
    stacks[1].symlink_to(real.name)
    out = convert(relion_bin, project, "--record_checksums")
    assert "left as it is: a symbolic link" in out and stacks[1].is_symlink(), out

    for extra, env in ((["--convert"], None), (["--sample", "1"], None), ([], {"RELION_FFTW_PLANS": "measure"})):
        r = run(relion_bin, project, ["relion_stacks_to_virtual", "--record_checksums"] + extra, env_extra=env)
        assert r.returncode != 0 and "--record_checksums" in r.stdout + r.stderr


def test_another_fftw_library_is_pointed_out_once(relion_bin, project):
    scaled = extract(relion_bin, project, "Extract/job032", ["--coord_list", "coords.star", "--extract_size", "64",
                     "--scale", "48", "--norm", "--bg_radius", "18"], virtual=True)
    plain = extract(relion_bin, project, "Extract/job033", ["--coord_list", "coords.star", "--extract_size", "56",
                    "--norm", "--bg_radius", "20"], virtual=True)
    note = "were made with the FFTW library"

    def read(star, env=None):
        r = run(relion_bin, project, ["relion_stack_create", "--i", str(star), "--o", "read"], env_extra=env)
        assert r.returncode == 0, r.stdout + r.stderr
        return r.stdout + r.stderr, read_mrc_stack(project / "read.mrcs")

    text, before = read(scaled)
    assert note not in text, text
    # Measured plans are another way of computing as well
    assert note in read(scaled, {"RELION_FFTW_PLANS": "measure", "RELION_FFTW_WISDOM": str(project / "wisdom")})[0]

    descriptors = sorted((project / "Extract").rglob("*.vstack"))
    assert len(list((project / "Extract/job032").rglob("*.vstack"))) > 1
    for p in descriptors:
        now = recorded_fftw(p)
        edit_descriptor(p, lambda t: t.replace(now, "fftw-3.3.8-other"))
    text, after = read(scaled)
    assert text.count(note) == 1 and "fftw-3.3.8-other" in text and now in text, text
    assert np.array_equal(before, after)
    assert note not in read(scaled, {"OMPI_COMM_WORLD_RANK": "1"})[0]   # the first process says it
    # No Fourier transform in this recipe: FFTW cannot change anything
    assert note not in read(plain)[0]


def test_converter_skips_linked_and_unwritable_jobs(relion_bin, project):
    options = ["--coord_list", "coords.star", "--extract_size", "56", "--norm", "--bg_radius", "20"]
    extract_job(relion_bin, project, "job010", options)
    # Another user's job, linked into this project
    extract_job(relion_bin, project, "job020", options)
    elsewhere = project / "elsewhere_job020"
    (project / "Extract/job020").rename(elsewhere)
    (project / "Extract/job020").symlink_to(elsewhere.resolve())
    linked = {p: p.read_bytes() for p in elsewhere.rglob("*.mrcs")}
    assert linked

    out = convert(relion_bin, project, "--convert")
    assert "symbolic link" in out and "--follow_links" in out, out
    assert {p: p.read_bytes() for p in linked} == linked
    assert all(is_descriptor(p) for p in stack_files(project, "job010"))

    out = convert(relion_bin, project, "--convert", "--follow_links")
    assert all(is_descriptor(p) for p in linked), out

    # A folder we may not write to: its stacks are kept, the run goes on
    # (root may write anywhere, so this part needs an ordinary user)
    if os.geteuid() == 0:
        return
    extract_job(relion_bin, project, "job030", options)
    stacks = stack_files(project, "job030")
    kept = {p: p.read_bytes() for p in stacks}
    folders = {p.parent for p in stacks}
    for d in folders:
        d.chmod(0o555)
    try:
        out = convert(relion_bin, project, "--convert", "--job", "Extract/job030")
    finally:
        for d in folders:
            d.chmod(0o755)
    assert "no permission to write" in out, out
    assert {p: p.read_bytes() for p in kept} == kept


def test_dry_run_on_a_sample_of_the_stacks(relion_bin, project):
    extract_job(relion_bin, project, "job010", ["--coord_list", "coords.star", "--extract_size", "56",
                "--norm", "--bg_radius", "20"])
    extract_job(relion_bin, project, "job011", ["--coord_list", "coords.star", "--extract_size", "56",
                "--norm", "--bg_radius", "20"])
    # One job lists its particles in particles.star only
    for p in (project / "Extract/job011").rglob("*_extract.star"):
        p.unlink()
    before = {p: p.read_bytes() for j in ("job010", "job011") for p in stack_files(project, j)}
    assert len(before) == 4

    out = convert(relion_bin, project, "--sample", "1")
    assert out.count("sample: 1 of about 2 stacks") == 1, out   # *_extract.star: only the sample's read
    assert out.count("sample: 1 of 2 stacks") == 1, out         # particles.star
    assert out.count("stacks 1 (") == 2, out
    assert "Total for the sample" in out and "Estimated for every stack (2 of 4 checked)" in out, out
    assert {p: p.read_bytes() for p in before} == before        # a dry run writes nothing

    # A sample at least as large as the job checks every stack
    out = convert(relion_bin, project, "--sample", "5")
    assert out.count("stacks 2 (") == 2 and "(4 of 4 checked)" in out, out

    # Only for a dry run
    r = run(relion_bin, project, ["relion_stacks_to_virtual", "--sample", "1", "--convert"])
    assert r.returncode != 0 and "--sample is for a dry run" in r.stdout + r.stderr
    assert {p: p.read_bytes() for p in before} == before


def test_converter_keeps_stacks_it_cannot_reproduce(relion_bin, project):
    extract_job(relion_bin, project, "job012", ["--coord_list", "coords.star", "--extract_size", "64",
                "--norm", "--bg_radius", "20"])
    stacks = stack_files(project, "job012")
    assert len(stacks) == 2

    # Damage one stack, as if it had been written by some other program
    with open(stacks[0], "r+b") as f:
        f.seek(1024 + 4 * 1000)
        f.write(np.float32(123.0).tobytes())

    out = convert(relion_bin, project, "--convert")
    assert "DIFFERENT" in out
    assert not is_descriptor(stacks[0])     # kept, untouched
    assert is_descriptor(stacks[1])         # the good one was converted


def test_unreadable_stacks_are_kept_and_the_run_goes_on(relion_bin, project):
    """A stack that cannot be read (a damaged file system) must not stop the
    conversion: it is reported, kept, and the other stacks and jobs go on."""
    extract_job(relion_bin, project, "job015", ["--coord_list", "coords.star", "--extract_size", "56",
                "--norm", "--bg_radius", "20"])
    extract_job(relion_bin, project, "job016", ["--coord_list", "coords.star", "--extract_size", "56",
                "--norm", "--bg_radius", "20"])
    a = stack_files(project, "job015")
    b = stack_files(project, "job016")
    a[0].write_bytes(a[0].read_bytes()[:100])            # header cannot be read
    b[1].write_bytes(b[1].read_bytes()[:1024 + 4000])    # header reads, data does not
    damaged = {p: p.read_bytes() for p in (a[0], b[1])}

    out = convert(relion_bin, project, "--convert")
    assert out.count("1 UNREADABLE (kept)") == 2, out
    assert "error in reading header" in out, out
    assert "stack(s) could not be read" in out and "--rebuild_unreadable" in out, out
    assert {p: p.read_bytes() for p in damaged} == damaged
    assert is_descriptor(a[1]) and is_descriptor(b[0])
    log = (project / "Extract/job015/virtual_conversion.log").read_text()
    assert f"{a[0].relative_to(project).as_posix()}\tkept\tcannot read the stack" in log, log


def test_rebuilding_unreadable_stacks(relion_bin, project):
    """--rebuild_unreadable replaces a stack that cannot be read by the
    descriptor its siblings show the job would have given it: here cut, as
    upstream relion_preprocess did, at truncated centres."""
    extract_job(relion_bin, project, "job017", ["--coord_list", "coords.star", "--extract_size", "56",
                "--norm", "--bg_radius", "20", "--invert_contrast", "--float16"])
    star = project / "Extract/job017/particles.star"
    before = materialise(relion_bin, project, star, "before_rebuild")
    stars = sorted((project / "Extract/job017").rglob("*_extract.star"))
    stacks = stack_files(project, "job017")
    for s in stars:
        shift_recorded_coordinates(s, [0.6] * 100)
    stacks[1].write_bytes(stacks[1].read_bytes()[:500])
    damaged = stacks[1].read_bytes()

    # A dry run says what it would do, and writes nothing
    out = convert(relion_bin, project, "--rebuild_unreadable")
    assert "1 unreadable, rebuilt unverified" in out, out
    assert "would be replaced by descriptors that could not be verified" in out, out
    assert stacks[1].read_bytes() == damaged and not is_descriptor(stacks[0])

    out = convert(relion_bin, project, "--rebuild_unreadable", "--convert")
    assert "rebuilt from the micrograph, unverified, at truncated centres" in out, out
    assert is_descriptor(stacks[0]) and is_descriptor(stacks[1])
    assert np.array_equal(before, materialise(relion_bin, project, star, "after_rebuild"))
    assert "\treplaced\tcannot read the stack" in (project / "Extract/job017/virtual_conversion.log").read_text()


def shift_recorded_coordinates(stack_star, fractions):
    """Rewrite the coordinates an *_extract.star records for its particles:
    fractions[k] is added to the pixel particle k was cut around (None: leave
    it). The stack itself is untouched."""
    text = stack_star.read_text().splitlines()
    labels = [l.split()[0][4:] for l in text if l.startswith("_rln")]   # one loop: data_images
    ix, iy = labels.index("CoordinateX"), labels.index("CoordinateY")
    out, k = [], 0
    for line in text:
        f = line.split()
        if len(f) == len(labels) and "@" in line:
            if k < len(fractions) and fractions[k] is not None:
                for i in (ix, iy):
                    f[i] = f"{np.floor(float(f[i]) + 0.5) + fractions[k]:.6f}"
            k += 1
            line = " ".join(f)
        out.append(line)
    stack_star.write_text("\n".join(out) + "\n")


def test_converter_reproduces_upstream_truncated_centres(relion_bin, project):
    """Upstream relion_preprocess cut boxes around truncated coordinates (this
    one rounds). Stacks cut that way must still be recognised and converted,
    each stack wholly one way or the other."""
    extract_job(relion_bin, project, "job014", ["--coord_list", "coords.star", "--extract_size", "56",
                "--norm", "--bg_radius", "20", "--invert_contrast", "--float16"])
    star = project / "Extract/job014/particles.star"
    before = materialise(relion_bin, project, star, "before_trunc")
    stars = sorted((project / "Extract/job014").rglob("*_extract.star"))
    stacks = stack_files(project, "job014")
    assert len(stars) == len(stacks) == 2

    # mic001: what upstream would have recorded for these boxes. Every other
    # particle sits .6 above the pixel it was cut around, so rounding misses it
    # by a pixel and only truncation (of every particle) reproduces the stack
    shift_recorded_coordinates(stars[0], [0.6, None, 0.6, None, 0.6, None])
    # mic002: one particle cut as upstream would (.6), another as this version
    # would (-.4: rounding finds it, truncation misses it). No single run of
    # relion_preprocess cuts a stack like that, so it must be kept
    shift_recorded_coordinates(stars[1], [0.6, -0.4])
    mixed = stacks[1].read_bytes()

    out = convert(relion_bin, project, "--convert")
    assert "1 stacks (6 particles) reproduced at truncated centres" in out, out
    assert "1 DIFFERENT" in out and "at truncated centres" in out, out
    # ... and the closing note names the job and what downstream programs need
    note = out[out.index("NOTE: upstream RELION"):]
    assert "Extract/job014" in note and "RELION_COORD_CENTRE=trunc" in note, out
    assert is_descriptor(stacks[0])
    assert stacks[1].read_bytes() == mixed
    assert np.array_equal(before, materialise(relion_bin, project, star, "after_trunc"))


# ---------------------------------------------------------------------------
# Helical segments (amyloid, tau, ...): normalised against a tube-shaped
# background oriented by each segment's psi
# ---------------------------------------------------------------------------

@pytest.fixture
def filaments(project):
    """Start-end coordinates of two filaments per micrograph, at awkward angles."""
    tubes = {
        "mic001": [((40, 60), (300, 210)), ((330, 40), (120, 280))],
        "mic002": [((50, 250), (310, 70)), ((180, 20), (185, 285))],
    }
    rows = []
    for name, ts in tubes.items():
        pts = [p for t in ts for p in t]
        write_loop(project / "Coords" / f"{name}_tubes.star", [("", ["CoordinateX", "CoordinateY"], pts)])
        rows.append([f"Micrographs/{name}.mrc", f"Coords/{name}_tubes.star"])
    write_loop(project / "tubes.star", [("coordinate_files", ["MicrographName", "MicrographCoordinates"], rows)])
    return project


HELICAL = ["--coord_list", "tubes.star", "--helix", "--from_startend", "--helical_outer_diameter", "60",
           "--helical_nr_asu", "1", "--helical_rise", "24", "--helical_cut_into_segments"]


@pytest.mark.parametrize("options", [
    ["--extract_size", "64", "--norm", "--bg_radius", "18"],
    # downscaled: relion_preprocess's tube radius becomes 0 (int / int), and
    # virtual particles have to reproduce exactly that
    ["--extract_size", "64", "--scale", "48", "--norm", "--bg_radius", "14", "--invert_contrast", "--float16"],
], ids=["fullsize", "downscaled_float16"])
def test_virtual_helical_segments_match_extracted(relion_bin, filaments, options):
    project = filaments
    real = extract(relion_bin, project, "Extract/hreal", HELICAL + options, virtual=False)
    virt = extract(relion_bin, project, "Extract/hvirtual", HELICAL + options, virtual=True)
    particles = assert_same_particles(relion_bin, project, real, virt)
    assert particles.shape[0] > 20          # the tubes really were cut into segments
    labels, _ = read_particles(virt)
    assert "AnglePsiPrior" in labels and "HelicalTubeID" in labels


def test_converting_helical_segments(relion_bin, filaments):
    project = filaments
    extract_job(relion_bin, project, "job020", HELICAL + ["--extract_size", "64", "--norm", "--bg_radius", "18"])
    star = project / "Extract/job020/particles.star"
    before = materialise(relion_bin, project, star, "before_helical")
    stacks = stack_files(project, "job020")

    out = convert(relion_bin, project, "--convert")
    # psi comes back from the _extract.star text, not from the value
    # relion_preprocess held in memory; where that matters, from the slope of
    # the tube's whole-pixel endpoints
    assert all(is_descriptor(p) for p in stacks), out
    assert np.array_equal(before, materialise(relion_bin, project, star, "after_helical"))


# ---------------------------------------------------------------------------
# --particle_report: which particles of the stacks not reproduced differ
# ---------------------------------------------------------------------------

def read_report(path):
    lines = Path(path).read_text().splitlines()
    head = lines[0].split("\t")
    return [dict(zip(head, l.split("\t"))) for l in lines[1:]]


def test_particle_report_names_the_particles_that_differ(relion_bin, project):
    extract_job(relion_bin, project, "job012", ["--coord_list", "coords.star", "--extract_size", "64",
                "--norm", "--bg_radius", "20"])
    stacks = stack_files(project, "job012")
    with open(stacks[0], "r+b") as f:     # one pixel of the first particle of mic001
        f.seek(1024 + 4 * 1000)
        f.write(np.float32(123.0).tobytes())

    out = convert(relion_bin, project, "--particle_report", "report.tsv")
    assert "1 DIFFERENT" in out, out
    assert "1 of 6 particles differ" in out, out
    assert "boxes over the micrograph's edge: 0 of those, 3 of the 5 that match" in out, out
    rows = read_report(project / "report.tsv")
    assert len(rows) == 6                 # every particle of the one stack not reproduced
    assert all(r["stack"].endswith("mic001.mrcs") and r["job"] == "Extract/job012" for r in rows)
    differ = [r for r in rows if int(r["differing_pixels"]) > 0]
    assert [r["particle"] for r in differ] == ["1"] and differ[0]["differing_pixels"] == "1", rows
    assert float(differ[0]["fit_rms"]) > 0
    # mic001's particles at (8, 9), (NX - 4, 150) and (180, NY - 6.2) hang over its edge
    assert [r["off_mic_edge"] for r in rows] == ["0", "0", "1", "1", "1", "0"]
    assert all(r["mask_edge_pixels"] == "-1" for r in rows)   # not helical


def test_pixel_report_places_each_differing_pixel(relion_bin, project):
    """Next to the particle report, report_pixels.tsv lists the differing
    pixels: where they are in the box, both values, the virtual value before
    rounding to float32, how many float32 values apart the two are, and where
    the unrounded value lies between the two float32 values around it."""
    extract_job(relion_bin, project, "job013", ["--coord_list", "coords.star", "--extract_size", "64",
                "--norm", "--bg_radius", "20"])
    stacks = stack_files(project, "job013")
    slice_bytes = 4 * 64 * 64
    with open(stacks[0], "r+b") as f:
        f.seek(1024 + 4 * 1000)               # particle 1: row 15, column 40
        f.write(np.float32(123.0).tobytes())
        f.seek(1024 + slice_bytes + 4 * 2000)  # particle 2: row 31, column 16, one float32 up
        v = np.frombuffer(f.read(4), dtype=np.float32)[0]
        f.seek(1024 + slice_bytes + 4 * 2000)
        f.write(np.nextafter(v, np.float32(np.inf), dtype=np.float32).tobytes())

    out = convert(relion_bin, project, "--particle_report", "report.tsv")
    assert "report_pixels.tsv" in out, out
    pixels = read_report(project / "report_pixels.tsv")
    assert [(p["particle"], p["x"], p["y"]) for p in pixels] == [("1", "8", "-17"), ("2", "-16", "-1")], pixels
    assert all(p["job"] == "Extract/job013" and p["stack"].endswith("mic001.mrcs") for p in pixels)
    assert all(p["axis_dist"] == "" for p in pixels)   # not helical
    one, two = pixels
    assert float(one["stack_value"]) == 123.0 and int(one["ulps"]) > 1000, one
    assert two["ulps"] == "1", two
    assert np.float32(float(two["stack_value"])) == np.nextafter(np.float32(float(two["virtual_value"])),
                                                                 np.float32(np.inf), dtype=np.float32), two
    for p in pixels:   # the unrounded value rounds to the virtual one and lies between its neighbours
        assert np.float32(float(p["exact_value"])) == np.float32(float(p["virtual_value"])), p
        assert 0 <= float(p["rounding_fraction"]) <= 1, p


SLOPED_TUBES = {
    "mic001": [((40, 40), (340, 140)), ((60, 250), (260, 50))],    # slopes 1/3 and -1
    "mic002": [((30, 100), (330, 250)), ((180, 20), (187, 283))],  # 1/2, and steep
}
DOWNSCALED_HELICAL = ["--extract_size", "64", "--scale", "48", "--norm", "--bg_radius", "14",
                      "--invert_contrast", "--float16"]


def sloped_tubes(project):
    for name, ts in SLOPED_TUBES.items():
        write_loop(project / "Coords" / f"{name}_tubes.star",
                   [("", ["CoordinateX", "CoordinateY"], [p for t in ts for p in t])])


def test_helical_psi_comes_back_from_the_tube_slope(relion_bin, filaments):
    """Downscaled, relion_preprocess's helical tube radius is 0 (int / int): the
    background is every pixel off the axis. Where the axis passes through
    pixel centres, whether those pixels are on it hinges on digits of psi the
    STAR file does not keep. The slope 1/3 and 1/2 tubes' segments are not
    reproduced with the recorded psi (the -1 tube's psi, 45, is exact in any
    format; the steep tube has no pixel centres on its axis). Their tubes had
    whole-pixel endpoints, and the angle of that slope is the psi
    relion_preprocess normalised with: every stack converts."""
    project = filaments
    sloped_tubes(project)
    extract_job(relion_bin, project, "job021", HELICAL + DOWNSCALED_HELICAL)
    star = project / "Extract/job021/particles.star"
    before = materialise(relion_bin, project, star, "before_sloped")
    stacks = stack_files(project, "job021")

    out = convert(relion_bin, project, "--convert")
    assert "2 identical" in out, out
    assert "2 stacks reproduced with the psi of 39 segments taken from their tubes' whole-pixel slopes" in out, out
    assert all(is_descriptor(p) for p in stacks), out
    assert np.array_equal(before, materialise(relion_bin, project, star, "after_sloped"))


def test_helical_psi_from_the_tube_traced_from_its_other_end(relion_bin, filaments):
    """A tube can be traced from either end, and psi and psi - 180 give the same
    helical background except for the pixels exactly on its axis: whether their
    distance comes out exactly 0 depends on the last bits of the sine and cosine.
    Upstream jobs hold segments whose STAR file records psi 180 degrees from the
    one they were normalised with. Here a tube at slope 2 is cut from its top
    end (psi -116.565..., 23 pixels of the downscaled box on its axis come out
    exactly 0 and are left out of the background) and its STAR files then
    record the other direction (63.434949, 8 significant digits): neither that psi nor its slope
    angle reproduces the segments; the slope angle of the reversed tube does."""
    project = filaments
    write_loop(project / "Coords" / "mic001_tubes.star",
               [("", ["CoordinateX", "CoordinateY"], [(200, 20), (100, 220), (40, 60), (300, 210)])])
    write_loop(project / "Coords" / "mic002_tubes.star",
               [("", ["CoordinateX", "CoordinateY"], [(50, 250), (310, 70)])])
    extract_job(relion_bin, project, "job023", HELICAL + DOWNSCALED_HELICAL)
    stars = list((project / "Extract/job023").rglob("*.star"))
    n = 0
    for star in stars:
        text = star.read_text()
        n += text.count(" -116.56505 ")
        star.write_text(text.replace(" -116.56505 ", "   63.434949 "))
    assert n > 0, [s.read_text()[:2000] for s in stars]
    star = project / "Extract/job023/particles.star"
    before = materialise(relion_bin, project, star, "before_reversed")
    stacks = stack_files(project, "job023")

    out = convert(relion_bin, project, "--job", "Extract/job023", "--convert")
    assert "2 identical" in out, out
    assert "traced from the other end" in out, out
    assert all(is_descriptor(p) for p in stacks), out
    assert np.array_equal(before, materialise(relion_bin, project, star, "after_reversed"))


def test_rebuilding_helical_stacks_takes_psi_as_the_job_did(relion_bin, filaments):
    """An unreadable helical stack cannot say which psi relion_preprocess
    normalised its segments with; the job's readable stacks can. Cut from
    tubes, psi came from their slopes; re-extracted, from the STAR file. A job
    none of whose readable stacks can tell is not rebuilt."""
    project = filaments
    sloped_tubes(project)
    extract_job(relion_bin, project, "job030", HELICAL + DOWNSCALED_HELICAL)
    star = project / "Extract/job030/particles.star"
    before = materialise(relion_bin, project, star, "before_slopes")
    # Re-extraction reads psi from the STAR file: there the recorded psi is the right one
    extract_job(relion_bin, project, "job031", ["--reextract_data_star", "Extract/job030/particles.star",
                "--helix", "--helical_outer_diameter", "60"] + DOWNSCALED_HELICAL)
    restar = project / "Extract/job031/particles.star"
    rebefore = materialise(relion_bin, project, restar, "before_recorded")
    cut, re = stack_files(project, "job030"), stack_files(project, "job031")
    cut[1].write_bytes(cut[1].read_bytes()[:500])
    re[1].write_bytes(re[1].read_bytes()[:500])

    out = convert(relion_bin, project, "--rebuild_unreadable", "--convert")
    assert "rebuilt from the micrograph, unverified, 20 segments with psi from whole-pixel tube slopes" in out, out
    rebuilt = out[out.index("Extract/job031/"):]
    assert "rebuilt from the micrograph, unverified\n" in rebuilt and "whole-pixel tube slopes" not in rebuilt, out
    assert all(is_descriptor(p) for p in cut + re), out
    assert np.array_equal(before, materialise(relion_bin, project, star, "after_slopes"))
    assert np.array_equal(rebefore, materialise(relion_bin, project, restar, "after_recorded"))

    # Every stack unreadable: nothing to tell by
    extract_job(relion_bin, project, "job032", HELICAL + DOWNSCALED_HELICAL)
    for p in stack_files(project, "job032"):
        p.write_bytes(p.read_bytes()[:500])
    out = convert(relion_bin, project, "--job", "Extract/job032", "--rebuild_unreadable", "--convert")
    assert out.count("not rebuilt: cannot tell whether relion_preprocess took psi from the tubes' slopes") == 2, out
    assert not any(is_descriptor(p) for p in stack_files(project, "job032"))


def test_particle_report_on_helical_segments(relion_bin, filaments):
    """A damaged segment stays different; the segments whose psi had to come
    from the slope of their tube are reproduced with it, and say so."""
    project = filaments
    sloped_tubes(project)
    extract_job(relion_bin, project, "job022", HELICAL + DOWNSCALED_HELICAL)
    stacks = stack_files(project, "job022")
    with open(stacks[0], "r+b") as f:     # mic001, float16: one pixel of the first segment (tube 1)
        f.seek(1024 + 2 * 1000)
        f.write(np.float16(77.0).tobytes())

    out = convert(relion_bin, project, "--particle_report", "report.tsv")
    assert "1 DIFFERENT" in out and "1 of 37 particles differ" in out, out
    rows = read_report(project / "report.tsv")
    assert len(rows) == 37
    assert all(int(r["mask_edge_pixels"]) >= 0 and r["tube"] in ("1", "2") and r["psi"] for r in rows), rows
    differ = [r for r in rows if int(r["differing_pixels"]) > 0]
    assert [(r["particle"], r["differing_pixels"]) for r in differ] == [("1", "1")], differ
    pixels = read_report(project / "report_pixels.tsv")   # 48 x 48 float16: row 20, column 40
    assert [(p["particle"], p["x"], p["y"], float(p["stack_value"])) for p in pixels] == [("1", "16", "-4", 77.0)], pixels
    assert pixels[0]["axis_dist"] != "", pixels   # helical: its distance from the tube axis
    # tube 1 (slope 1/3) with psi from the slope, tube 2 (psi 45) as recorded
    assert {r["psi_from_slope"] for r in rows if r["tube"] == "1" and r["particle"] != "1"} == {"1"}, rows
    assert {r["psi_from_slope"] for r in rows if r["tube"] == "2"} == {"0"}, rows


# ---------------------------------------------------------------------------
# Rectangular and rotated boxes
# ---------------------------------------------------------------------------

def finufft_available(relion_bin, project):
    (project / "x").mkdir(exist_ok=True)
    r = run(relion_bin, project, ["relion_preprocess", "--i", "micrographs_ctf.star", "--coord_list", "coords.star",
            "--part_star", "x/particles.star", "--part_dir", "x/", "--extract", "--extract_size_x", "64",
            "--extract_size_y", "32", "--interpolation", "nufft"])
    return "FINUFFT" not in (r.stdout + r.stderr)


RECT = ["--extract_size_x", "96", "--extract_size_y", "48", "--norm", "--bg_radius", "18", "--invert_contrast",
        "--float16"]


def test_rectangular_virtual_matches_extracted(relion_bin, project):
    opts = ["--coord_list", "coords.star"] + RECT
    real = extract(relion_bin, project, "Extract/rreal", opts, virtual=False)
    virt = extract(relion_bin, project, "Extract/rvirtual", opts, virtual=True)
    particles = assert_same_particles(relion_bin, project, real, virt)
    assert particles.shape == (11, 48, 96)

    # The optics table gives the two sizes, not a single rlnImageSize
    text = Path(real).read_text().split("data_particles")[0]
    assert "_rlnImageSizeX" in text and "_rlnImageSizeY" in text
    assert "_rlnImageSize " not in text


def test_rectangular_scale_keeps_the_aspect_ratio(relion_bin, project):
    opts = ["--coord_list", "coords.star", "--extract_size_x", "96", "--extract_size_y", "48", "--scale", "48",
            "--norm", "--bg_radius", "9", "--float16"]
    real = extract(relion_bin, project, "Extract/sreal", opts, virtual=False)
    virt = extract(relion_bin, project, "Extract/svirtual", opts, virtual=True)
    particles = assert_same_particles(relion_bin, project, real, virt)
    assert particles.shape == (11, 24, 48)
    text = Path(real).read_text().split("data_particles")[0]
    assert "_rlnImageSizeX" in text and "_rlnImageSizeY" in text


def test_rotating_a_box_with_aberrations_is_refused(relion_bin, filaments):
    project = filaments
    text = (project / "micrographs_ctf.star").read_text()
    text = text.replace("_rlnAmplitudeContrast #6\n", "_rlnAmplitudeContrast #6\n_rlnBeamTiltX #7\n_rlnBeamTiltY #8\n", 1)
    text = text.replace("1.5 300 2.7 0.1\n", "1.5 300 2.7 0.1 0.2 -0.1\n", 1)
    (project / "micrographs_aberr.star").write_text(text)
    (project / "Extract/ab").mkdir(parents=True)
    args = ["relion_preprocess", "--i", "micrographs_aberr.star", "--part_star", "Extract/ab/particles.star",
            "--part_dir", "Extract/ab/", "--extract"] + HELICAL + RECT + ["--rotate_to_horizontal", "--no_virtual"]
    r = run(relion_bin, project, args)
    assert r.returncode != 0 and "allow_unrotated_aberrations" in r.stdout + r.stderr
    r = run(relion_bin, project, args + ["--allow_unrotated_aberrations"])
    assert r.returncode == 0, r.stdout + r.stderr


@pytest.mark.parametrize("method", ["linear", "cubic", "nufft"])
def test_rotated_helical_virtual_matches_extracted(relion_bin, filaments, method):
    project = filaments
    if method == "nufft" and not finufft_available(relion_bin, project):
        pytest.skip("this build has no FINUFFT")
    opts = HELICAL + RECT + ["--rotate_to_horizontal", "--interpolation", method]
    real = extract(relion_bin, project, "Extract/rotreal", opts, virtual=False)
    virt = extract(relion_bin, project, "Extract/rotvirtual", opts, virtual=True)
    particles = assert_same_particles(relion_bin, project, real, virt)
    assert particles.shape[0] > 10 and particles.shape[1:] == (48, 96)

    labels, rows = read_particles(real)
    psi = labels.index("AnglePsiPrior")
    ext = labels.index("ParticleExtractionAngle")
    assert all(abs(float(r[psi])) < 1e-4 for r in rows)          # residual after rotating
    assert max(abs(float(r[ext])) for r in rows) > 10            # the tubes are not horizontal


def test_rotation_follows_the_tube(relion_bin, project):
    """A bright line along a tube becomes horizontal; the opposite sign would not."""
    from math import atan2, degrees, cos, sin
    y, x = np.mgrid[0:NY, 0:NX]
    (x0, y0), (x1, y1) = (60.0, 70.0), (300.0, 230.0)
    ang = atan2(y1 - y0, x1 - x0)
    dist = np.abs((x - x0) * sin(ang) - (y - y0) * cos(ang))
    mic = 10 * np.exp(-dist ** 2 / (2 * 4.0 ** 2)) + np.random.default_rng(3).normal(0, 0.05, (NY, NX))
    write_mrc(project / "Micrographs" / "mic001.mrc", mic)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    psi = -degrees(ang)
    write_loop(project / "mic1.star", [
        ("optics", ["OpticsGroupName", "OpticsGroup", "MicrographPixelSize", "Voltage",
                    "SphericalAberration", "AmplitudeContrast"], [["opticsGroup1", 1, 1.5, 300, 2.7, 0.1]]),
        ("micrographs", ["MicrographName", "OpticsGroup", "DefocusU", "DefocusV", "DefocusAngle"],
         [["Micrographs/mic001.mrc", 1, 12000, 11800, 30.0]]),
    ])

    def contrast(tag, psi_prior):
        write_loop(project / f"parts_{tag}.star", [
            ("optics", ["OpticsGroupName", "OpticsGroup", "MicrographOriginalPixelSize", "Voltage",
                        "SphericalAberration", "AmplitudeContrast", "ImagePixelSize", "ImageSize",
                        "ImageDimensionality"],
             [["opticsGroup1", 1, 1.5, 300, 2.7, 0.1, 1.5, 64, 2]]),
            ("particles", ["MicrographName", "OpticsGroup", "CoordinateX", "CoordinateY", "AnglePsiPrior",
                           "AngleTiltPrior", "HelicalTubeID", "DefocusU", "DefocusV", "DefocusAngle"],
             [["Micrographs/mic001.mrc", 1, cx, cy, f"{psi_prior:.6f}", 90, 1, 12000, 11800, 30.0]]),
        ])
        (project / f"Extract/{tag}").mkdir(parents=True)
        r = run(relion_bin, project, ["relion_preprocess", "--i", "mic1.star", "--reextract_data_star",
                f"parts_{tag}.star", "--part_star", f"Extract/{tag}/particles.star", "--part_dir", f"Extract/{tag}/",
                "--extract", "--extract_size_x", "128", "--extract_size_y", "64", "--helix",
                "--helical_outer_diameter", "20", "--rotate_to_horizontal", "--interpolation", "cubic",
                "--no_virtual"])
        assert r.returncode == 0, r.stdout + r.stderr
        img = materialise(relion_bin, project, project / f"Extract/{tag}/particles.star", f"cmp_{tag}")[0]
        return img.mean(axis=1).var() / (img.mean(axis=0).var() + 1e-12)

    assert contrast("good", psi) > 20 * contrast("flipped", -psi)


@pytest.mark.parametrize("option,message", [
    (["--extract_size", "64", "--rotate_to_horizontal"], "helix"),           # rotating needs helical priors
    (["--extract_size_x", "64"], "extract_size_y"),                          # both or neither
    (["--extract_size_x", "64", "--extract_size_y", "32", "--phase_flip"], "phase"),
    (["--extract_size_x", "64", "--extract_size_y", "32", "--window", "32"], "window"),
    (["--extract_size_x", "96", "--extract_size_y", "50", "--scale", "48"], "scale"),     # 50*48/96 = 25 rows, odd
], ids=["rotate_without_helix", "one_side_only", "phase_flip", "window", "scale_gives_odd_height"])
def test_unsupported_rectangular_options_are_refused(relion_bin, project, option, message):
    (project / "Extract/bad").mkdir(parents=True)
    r = run(relion_bin, project, ["relion_preprocess", "--i", "micrographs_ctf.star", "--coord_list", "coords.star",
            "--part_star", "Extract/bad/particles.star", "--part_dir", "Extract/bad/", "--extract"] + option)
    assert r.returncode != 0
    assert message in (r.stdout + r.stderr)
