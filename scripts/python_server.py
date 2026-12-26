#!/usr/bin/env python
"""
Keeps Topaz or Blush loaded for one RELION process (src/python_server.h).

Loading PyTorch and the rest takes thousands of file operations, which is slow on a network file system. RELION used
to pay for that at every micrograph (Topaz) or reconstruction (Blush). This program loads them once, and then runs the
main() of Topaz or Blush, unchanged, for every request.

  relion_python_topaz --relion-server      (stdin is a socket; not for use by hand)

A request is "<bytes>\n" and that many bytes: the name of a log file (or nothing), a newline, and the arguments as in a
shell. The answer is "<exit status> <bytes>\n" and that many bytes: what was printed, if there is no log file. The server
ends when RELION closes the socket, thus also when RELION is killed.

Topaz runs inside this process, which keeps the GPU ready: a request takes a fraction of a second. relion_refine needs the
memory of the GPU for itself between two reconstructions, so Blush runs in a copy of this process (fork), made before
CUDA is used, that gives everything back when it ends.
"""

import gc
import os
import shlex
import signal
import sys
import tempfile
import traceback
import warnings


class Connection:
    def __init__(self):
        self.fd = os.dup(0)             # not inherited by programs that are started from here
        null = os.open(os.devnull, os.O_RDONLY)
        os.dup2(null, 0)
        os.close(null)

    def _read(self, n):
        data = b""
        while len(data) < n:
            part = os.read(self.fd, n - len(data))
            if not part:
                return None
            data += part
        return data

    def requests(self):
        """Pairs of a log file and a list of arguments, until RELION closes the socket"""
        while True:
            header = b""
            while not header.endswith(b"\n"):
                c = self._read(1)
                if c is None:
                    return
                header += c
            data = self._read(int(header))
            if data is None:
                return
            log, args = os.fsdecode(data).split("\n", 1)
            yield log, shlex.split(args)

    def answer(self, status, output=b""):
        data = b"%d %d\n" % (status, len(output)) + output
        while data:
            data = data[os.write(self.fd, data):]

    def close(self):
        os.close(self.fd)


def run(main, name, args):
    """main() as in a program of its own; returns the exit status"""
    sys.argv = [name] + args
    try:
        status = main()
    except SystemExit as e:
        status = e.code
    except BaseException:
        traceback.print_exc()
        return 1
    if status is None:
        return 0
    if isinstance(status, int):
        return status & 255
    print(status, file=sys.stderr)
    return 1


def serve_topaz(connection):
    import copy
    import torch
    from topaz.main import main
    import topaz.commands.extract
    import topaz.model.factory as factory
    import topaz.predict

    # Read the model once. Topaz changes the model that it gets (fill()), so every request has its own copy
    load, models = factory.load_model, {}

    def load_model(path):
        if path not in models:
            models[path] = load(path)
        return copy.deepcopy(models[path])

    factory.load_model = load_model
    gc.freeze()

    for log, args in connection.requests():
        keep = os.dup(1), os.dup(2)
        out = os.open(log or os.devnull, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o666)
        os.dup2(out, 1)
        os.dup2(out, 2)
        os.close(out)
        status = run(main, "topaz", args)
        if "matplotlib.pyplot" in sys.modules:
            sys.modules["matplotlib.pyplot"].close("all")
        sys.stdout.flush()
        sys.stderr.flush()
        for fd, old in enumerate(keep, 1):
            os.dup2(old, fd)
            os.close(old)
        gc.collect()
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()    # other MPI processes may use this GPU
        connection.answer(status)


def blush_model_name(args):
    for i, a in enumerate(args):
        if a in ("-m", "--model_name") and i + 1 < len(args):
            return args[i + 1]
    return "v1.0"


def serve_blush(connection):
    import torch

    # The threads of OpenMP do not survive a fork(): have none in this process
    threads = torch.get_num_threads()
    torch.set_num_threads(1)

    from relion_blush import main
    import relion_blush.command_line as command_line
    import multiprocessing.queues       # (these two are otherwise loaded by every copy)
    import multiprocessing.synchronize
    import numpy.fft

    load, models = command_line.install_and_load_model, {}

    def load_model(name, device="cpu", verbose=False):
        if name not in models:
            models[name] = load(name=name, device="cpu", verbose=verbose)
        return models[name]

    command_line.install_and_load_model = load_model
    gc.freeze()

    for log, args in connection.requests():
        try:
            load_model(blush_model_name(args))
        except Exception:
            pass                        # the copy tries again, and reports it
        with tempfile.TemporaryFile() as out:
            sys.stdout.flush()
            sys.stderr.flush()
            pid = os.fork()
            if pid == 0:
                connection.close()
                os.dup2(out.fileno(), 1)
                torch.set_num_threads(threads)
                sys.exit(run(main, "relion_python_blush", args))
            status = os.waitpid(pid, 0)[1]
            status = os.WEXITSTATUS(status) if os.WIFEXITED(status) else 128 + os.WTERMSIG(status)
            out.seek(0)
            connection.answer(status, out.read())


if __name__ == "__main__":
    os.closerange(3, min(os.sysconf("SC_OPEN_MAX"), 65536))    # files of RELION: do not keep them open
    del sys.path[0]                                             # the folder of this script
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    warnings.filterwarnings("ignore", message=".*multi-threaded, use of fork.*")
    {"topaz": serve_topaz, "blush": serve_blush}[sys.argv[1]](Connection())
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
