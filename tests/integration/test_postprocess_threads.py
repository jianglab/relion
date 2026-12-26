#!/usr/bin/env python3
"""
relion_postprocess uses several threads (--j, by default all cores) for its Fourier transforms and loops.
The FSC curves, the resolution, the phase randomisation and the maps must not depend on their number.
"""

import os
import re
import subprocess

import numpy as np
import pytest

from fixtures import read_mrc, write_volume_mrc

SIZE = 128      # large enough for the threaded loops (2^20 Fourier components)


@pytest.fixture(scope="module")
def maps(tmp_path_factory):
    d = tmp_path_factory.mktemp("postprocess")
    rng = np.random.default_rng(1)
    g = np.arange(SIZE) - SIZE // 2
    z, y, x = np.meshgrid(g, g, g, indexing="ij")
    signal = np.zeros((SIZE,) * 3, np.float32)
    for cz, cy, cx in rng.uniform(-20, 20, (60, 3)):
        signal += np.exp(-((z - cz) ** 2 + (y - cy) ** 2 + (x - cx) ** 2) / 6).astype(np.float32)
    for half in (1, 2):
        write_volume_mrc(signal + rng.normal(0, 0.3, signal.shape).astype(np.float32),
                         str(d / f"run_half{half}_class001_unfil.mrc"), angpix=1.0)
    r = np.sqrt(z ** 2 + y ** 2 + x ** 2)
    edge = np.clip((40 - r) / 8, 0, 1)
    write_volume_mrc((0.5 - 0.5 * np.cos(np.pi * edge)).astype(np.float32), str(d / "mask.mrc"), angpix=1.0)
    return d


def _postprocess(relion_bin, d, out, *options, **env):
    cmd = [str(relion_bin / "relion_postprocess"), "--i", "run_half1_class001_unfil.mrc", "--i2", "run_half2_class001_unfil.mrc",
           "--mask", "mask.mrc", "--angpix", "1.0", "--adhoc_bfac", "-30", "--half_maps", "--o", f"{out}/postprocess", *options]
    (d / out).mkdir()
    r = subprocess.run(cmd, cwd=d, capture_output=True, text=True, timeout=300, env={**os.environ, **env})
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    star = [line for line in (d / out / "postprocess.star").read_text().splitlines() if not line.startswith("#")]
    numbers = [float(w) for line in star for w in line.split() if re.fullmatch(r"-?\d+(\.\d+)?(e[-+]?\d+)?", w)]
    return numbers, {f.name[len("postprocess"):]: read_mrc(f) for f in (d / out).glob("*.mrc")}


def test_postprocess_does_not_depend_on_the_threads(relion_bin, maps):
    numbers, volumes = _postprocess(relion_bin, maps, "one", "--j", "1")
    assert len(numbers) > SIZE
    assert {".mrc", "_masked.mrc", "_half1.mrc", "_half2.mrc"} <= volumes.keys()
    for out, options, env in (("four", ["--j", "4"], {}), ("auto", [], {}), ("off", [], {"RELION_FFTW_THREADS": "1"})):
        got, got_volumes = _postprocess(relion_bin, maps, out, *options, **env)
        assert np.allclose(got, numbers, rtol=1e-5, atol=1e-5), out
        assert got_volumes.keys() == volumes.keys()
        for name, volume in volumes.items():
            assert np.abs(got_volumes[name] - volume).max() < 1e-5 * np.abs(volume).max(), out + name
