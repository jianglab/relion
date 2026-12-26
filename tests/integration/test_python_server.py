#!/usr/bin/env python3
"""
RELION keeps one Python process with Topaz or Blush for all its calls (src/python_server.h, scripts/python_server.py).

Runs relion_autopick and relion_refine with the real server and small stand-ins for torch, topaz and relion_blush. The
results must be those of a separate process for every call (RELION_PYTHON_SERVER=0), also if the server does not start or
dies in the middle, and no Python process may stay behind.
"""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from fixtures import cuda_build, generate_test_dataset, read_mrc, write_mrc

NR_MICS = 5

TORCH = """
class cuda:
    is_initialized = staticmethod(lambda: False)
    empty_cache = staticmethod(lambda: None)
def get_num_threads(): return 1
def set_num_threads(n): pass
"""

# Picks that depend on the micrograph. Counts its calls within one process; needs its own copy of the model, as Topaz does
TOPAZ = """
import hashlib, os, sys, time
calls = 0
def main():
    global calls
    calls += 1
    a = sys.argv[1:]
    from topaz.model.factory import load_model
    model = load_model(a[a.index("-m") + 1])
    assert model == ["fresh"]
    model.append("used")
    print("picking with", a)
    mode = os.environ.get("FAKE_MODE", "")
    if mode == "crash" and calls == 3:
        os._exit(5)
    if mode == "slow":
        time.sleep(60)
    data = open(a[a.index("-o") + 2], "rb").read()[1024:]
    h = hashlib.md5(data).digest()
    if mode == "error":
        with open(os.environ["FAKE_LOG"], "a") as f:
            f.write("call\\n")
        if sum(1 for l in open(os.environ["FAKE_LOG"]) if l == "call\\n") in (2, 3):
            raise RuntimeError("bad micrograph")
    with open(a[a.index("-o") + 1], "w") as f:
        f.write("image_name\\tx_coord\\ty_coord\\tscore\\n")
        for i in range(0, 16, 2):
            f.write("mic\\t%d\\t%d\\t%.2f\\n" % (h[i], h[i + 1], h[i] / 50))
"""

# A smooth blob that depends on the data, in place of a reconstruction
BLUSH = """
import os, sys
import numpy as np
from fixtures import read_mrc, write_volume_mrc
import relion_blush.command_line as command_line
def main():
    assert command_line.install_and_load_model(name="v1.0", device="cpu") == "model v1.0"
    if os.environ.get("FAKE_MODE") == "crash" and os.environ.get("FAKE_SERVER"):
        os._exit(5)
    v = dict(l.split()[:2] for l in open(sys.argv[1]) if l.startswith("_rlnExt") or l.startswith("_rlnOriginal"))
    n = int(v["_rlnOriginalImageSize"])
    g = np.arange(n) - n // 2
    z, y, x = np.meshgrid(g, g, g, indexing="ij")
    w = float(np.abs(read_mrc(v["_rlnExtReconsWeight"])).sum())
    r2 = x ** 2 + (y - 2) ** 2 + (z / 1.5) ** 2
    write_volume_mrc((np.exp(-r2 / 30) * (1 + 0.1 * np.sin(np.log(w)))).astype(np.float32), v["_rlnExtReconsResult"])
    print("success")
"""

LAUNCHER = """#!/bin/sh
echo "start $1" >> "$FAKE_LOG"
if [ "$1" = --relion-server ]; then
  [ "$FAKE_MODE" = nostart ] && exit 1
  export FAKE_SERVER=1
  exec "{python}" "{server}" {name}
fi
exec "{python}" -c "import sys; from {module} import main; sys.exit(main())" "$@"
"""


@pytest.fixture
def fake(relion_bin, tmp_path):
    """Environment in which relion_python_topaz and relion_python_blush start the stand-ins"""
    lib = tmp_path / "lib"
    for name, text in {
        "torch/__init__.py": TORCH,
        "topaz/__init__.py": "", "topaz/main.py": TOPAZ, "topaz/predict.py": "",
        "topaz/commands/__init__.py": "", "topaz/commands/extract.py": "",
        "topaz/model/__init__.py": "", "topaz/model/factory.py": "def load_model(path): return ['fresh']\n",
        "relion_blush/__init__.py": BLUSH,
        "relion_blush/command_line.py": "def install_and_load_model(name, device='cpu', verbose=False): return 'model ' + name\n",
    }.items():
        (lib / name).parent.mkdir(parents=True, exist_ok=True)
        (lib / name).write_text(text)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, module in (("topaz", "topaz.main"), ("blush", "relion_blush")):
        exe = bin_dir / f"relion_python_{name}"
        exe.write_text(LAUNCHER.format(python=sys.executable, server=relion_bin / "relion_python_server.py", name=name, module=module))
        exe.chmod(0o755)
    env = dict(os.environ, FAKE_LOG=str(tmp_path / "starts.txt"), PATH=f"{bin_dir}:{relion_bin}:{os.environ['PATH']}",
               PYTHONPATH=f"{lib}:{os.path.dirname(os.path.abspath(__file__))}")
    env.pop("RELION_PYTHON_SERVER", None)
    return env


def _starts(env):
    """Number of servers and of separate processes since the last call"""
    log = Path(env["FAKE_LOG"])
    lines = log.read_text().splitlines() if log.exists() else []
    log.unlink(missing_ok=True)
    servers = lines.count("start --relion-server")
    return servers, sum(l.startswith("start ") for l in lines) - servers


def _servers_of(env):
    """Server processes of this test that still run"""
    found = []
    for p in Path("/proc").glob("[0-9]*"):
        try:
            if b"relion_python_server.py" in (p / "cmdline").read_bytes() and env["FAKE_LOG"].encode() in (p / "environ").read_bytes():
                found.append(p.name)
        except OSError:
            pass
    return found


@pytest.fixture
def mics(tmp_path):
    rng = np.random.default_rng(3)
    with open(tmp_path / "mics.star", "w") as f:
        f.write("data_optics\n\nloop_\n_rlnOpticsGroupName\n_rlnOpticsGroup\n_rlnMicrographPixelSize\n_rlnVoltage\n"
                "_rlnSphericalAberration\n_rlnAmplitudeContrast\nog1 1 2.0 300 2.7 0.1\n\n"
                "data_micrographs\n\nloop_\n_rlnMicrographName\n_rlnOpticsGroup\n")
        for i in range(NR_MICS):
            write_mrc(rng.normal(0, 1, (256, 256)).astype(np.float32), str(tmp_path / f"mic{i}.mrc"), angpix=2.0)
            f.write(f"mic{i}.mrc 1\n")
    return tmp_path


def _command(out, *options):
    return ["relion_autopick", "--i", "mics.star", "--odir", f"{out}/", "--pickname", "autopick", "--particle_diameter", "60",
            "--topaz_extract", "--topaz_model", "some.sav", *options]


def _pick(d, env, out, *options, **more):
    os.makedirs(d / out, exist_ok=True)
    r = subprocess.run(_command(out, *options), cwd=d, env=dict(env, **more), capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    assert not _servers_of(env)
    picks = {}
    for i in range(NR_MICS):
        f = d / out / f"mic{i}_autopick.star"
        picks[i] = [l for l in f.read_text().splitlines() if not l.startswith("#")] if f.exists() else None
    return picks, r.stderr


def test_topaz_one_start(fake, mics):
    separate, _ = _pick(mics, fake, "separate", RELION_PYTHON_SERVER="0")
    assert _starts(fake) == (0, NR_MICS)
    assert all(separate.values()) and len({str(p) for p in separate.values()}) == NR_MICS

    served, err = _pick(mics, fake, "served")
    assert _starts(fake) == (1, 0)
    assert served == separate
    assert "WARNING" not in err


@pytest.mark.parametrize("mode, starts", [("nostart", (1, NR_MICS)), ("crash", (1, NR_MICS - 2))])
def test_topaz_goes_on_without_server(fake, mics, mode, starts):
    separate, _ = _pick(mics, fake, "separate", RELION_PYTHON_SERVER="0")
    _starts(fake)
    picks, err = _pick(mics, fake, "out", FAKE_MODE=mode)
    assert picks == separate
    assert _starts(fake) == starts
    assert err.count("WARNING") == 1 and "RELION_PYTHON_SERVER=0" in err


def test_topaz_needs_a_shell(fake, mics):
    """Arguments that a shell would expand go to a shell"""
    picks, err = _pick(mics, fake, "out", "--topaz_args", "$NOTHING")
    assert _starts(fake) == (0, NR_MICS)
    assert all(picks.values()) and "WARNING" not in err


def test_topaz_error_of_a_micrograph(fake, mics):
    """Topaz itself fails for the second micrograph, in the server and on its own: reported, as without a server"""
    os.makedirs(mics / "out")
    r = subprocess.run(_command("out"), cwd=mics, env=dict(fake, FAKE_MODE="error"), capture_output=True, text=True, timeout=120)
    assert "there was an error in picking: mic1.mrc" in r.stderr
    assert "keeps Topaz loaded" not in r.stderr
    assert not _servers_of(fake)


@pytest.mark.parametrize("gpus, used", [("0", "000"), ("0:1", "010"), ("0:1:1", "011")])
def test_fewer_gpus_than_mpi_processes(fake, mics, relion_bin, gpus, used):
    """The list of GPUs is used again from its start, as in relion_refine_mpi (it crashed). Topaz gets the right one"""
    if not cuda_build(relion_bin):
        pytest.skip("needs a CUDA build")
    os.makedirs(mics / "out")
    cmd = _command("out", "--gpu", gpus)
    r = subprocess.run(["mpirun", "--oversubscribe", "-n", "3", "relion_autopick_mpi", *cmd[1:]], cwd=mics, env=fake,
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    for rank, gpu in enumerate(used):
        assert f"Using GPU device: {gpu} on MPI node: {rank}" in r.stdout
    logs = sorted((mics / "out").glob("rank*.log"))
    assert [l.read_text().split("'-d', '")[1][0] for l in logs] == list(used)


def test_fewer_gpus_than_mpi_processes_find_amyloid(fake, mics, relion_bin):
    """The same for relion_find_amyloid_mpi"""
    if not cuda_build(relion_bin):
        pytest.skip("needs a CUDA build")
    r = subprocess.run(["mpirun", "--oversubscribe", "-n", "3", "relion_find_amyloid_mpi", "--i", "mics.star", "--odir", "out/",
                        "--psi_step", "30", "--skip_tracing", "--gpu", "0"],
                       cwd=mics, env=fake, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    for rank in range(3):
        assert f"Using GPU device: 0 on MPI node: {rank}" in r.stdout
    assert len(list((mics / "out").rglob("*_fom.mrc"))) == NR_MICS


def test_server_ends_when_relion_is_killed(fake, mics):
    os.makedirs(mics / "out")
    p = subprocess.Popen(_command("out"), cwd=mics, env=dict(fake), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    while not _servers_of(fake):
        assert p.poll() is None, "relion_autopick ended before a server was seen"
        time.sleep(0.005)
    p.send_signal(signal.SIGKILL)
    p.wait()
    for _ in range(100):
        if not _servers_of(fake):
            return
        time.sleep(0.1)
    pytest.fail("the server is still running")


@pytest.fixture
def particles(tmp_path, relion_bin, relion_runner):
    return generate_test_dataset(str(tmp_path / "data"), relion_bin, relion_runner, num_particles=12, size=32)


def _classify(d, env, data, out, **more):
    (d / out).mkdir()
    r = subprocess.run(["relion_refine", "--i", data["star_file"], "--ref", data["initial_model"], "--o", f"{out}/run", "--iter", "3",
                        "--K", "1", "--ini_high", "10", "--particle_diameter", "28", "--ctf", "--healpix_order", "1", "--oversampling", "0",
                        "--offset_range", "1", "--offset_step", "1", "--pad", "1", "--norm", "--scale", "--random_seed", "1", "--j", "2",
                        "--flatten_solvent", "--zero_mask", "--blush"],
                       cwd=d, env=dict(env, **more), capture_output=True, text=True, timeout=200)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert not _servers_of(env)
    return read_mrc(str(d / out / "run_it003_class001.mrc")), r.stderr


def test_blush(fake, particles, tmp_path):
    separate, _ = _classify(tmp_path, fake, particles, "separate", RELION_PYTHON_SERVER="0")
    servers, n = _starts(fake)
    assert servers == 0 and n >= 3

    served, err = _classify(tmp_path, fake, particles, "served")
    assert _starts(fake) == (1, 0)
    assert "WARNING: the Python" not in err
    np.testing.assert_array_equal(served, separate)

    crashed, err = _classify(tmp_path, fake, particles, "crashed", FAKE_MODE="crash")
    assert _starts(fake) == (1, n)
    assert err.count("WARNING: the Python") == 1
    np.testing.assert_array_equal(crashed, separate)
