"""Loads the compiled C++ module of mppi-cpp / rpgd-cpp, and compiles it first if needed.

A module counts as up to date if it is newer than every C++ source, CMakeLists.txt and build.sh. If it is missing
or older (e.g. after a git pull), build.sh runs with the current Python (needs nanobind and cmake, see
requirements.txt, and a C++17 compiler). The cpu module is always built; the sycl module only if oneAPI's icpx is on
the PATH. Settings.MPPI_CPP_AUTO_BUILD = False turns this off (then only up-to-date modules are used).
"""
import glob
import importlib
import os
import shutil
import subprocess
import sys

from utilities.Settings import Settings

HERE = os.path.dirname(os.path.abspath(__file__))
PACKAGE = 'Control_Toolkit_ASF.Controllers.MPPICpp'
BACKENDS = ('cpu', 'sycl')


def _module_file(backend):
    files = glob.glob(os.path.join(HERE, f'mppi_{backend}_ext*.so')) + glob.glob(os.path.join(HERE, f'mppi_{backend}_ext*.pyd'))
    return max(files, key=os.path.getmtime) if files else None


def _newest_source_time():
    sources = [os.path.join(HERE, 'build.sh')]
    for pattern in ('*.cpp', '*.hpp', 'CMakeLists.txt', os.path.join('mppi_core', '*.hpp')):
        sources += glob.glob(os.path.join(HERE, 'cpp', pattern))
    return max(os.path.getmtime(f) for f in sources if os.path.exists(f))


def module_status(backend):
    """'missing', 'outdated' or 'ok'."""
    f = _module_file(backend)
    if f is None:
        return 'missing'
    return 'outdated' if os.path.getmtime(f) < _newest_source_time() else 'ok'


def can_build(backend):
    return backend == 'cpu' or shutil.which('icpx') is not None


def build(backend):
    """Runs build.sh for the backend with the current Python. One build at a time (lock file), so parallel runs
    do not compile over each other; a run that waited finds the module up to date afterwards."""
    lock_path = os.path.join(HERE, 'cpp', f'.build-{backend}.lock')
    lock = open(lock_path, 'w')
    try:
        try:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX)
        except ImportError:  # Windows: no lock
            pass
        if module_status(backend) == 'ok':
            return
        print(f'mppi-cpp: compiling the C++ module ({backend}), this takes up to a minute ...', flush=True)
        args = ['bash', os.path.join(HERE, 'build.sh'), backend]
        result = subprocess.run(args, env={**os.environ, 'PYTHON': sys.executable}, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f'mppi-cpp: compiling the {backend} module failed:\n{result.stdout[-3000:]}\n{result.stderr[-3000:]}\n'
                               f'Build it by hand: Control_Toolkit_ASF/Controllers/MPPICpp/build.sh {backend}')
        print(f'mppi-cpp: compiled {os.path.basename(_module_file(backend))}', flush=True)
    finally:
        lock.close()


def load_module(backend):
    """The compiled module of backend ('cpu' or 'sycl'), compiled first if missing or outdated (and possible).
    Raises ImportError if it cannot be built or loaded."""
    if backend not in BACKENDS:
        raise ValueError(f"MPPI_CPP_BACKEND must be 'cpu', 'sycl' or None, got {backend!r}")
    name = f'{PACKAGE}.mppi_{backend}_ext'
    if name not in sys.modules:  # a module that is already imported cannot be replaced in this process
        status = module_status(backend)
        if status != 'ok':
            if getattr(Settings, 'MPPI_CPP_AUTO_BUILD', True) and can_build(backend):
                try:
                    build(backend)
                except RuntimeError as e:
                    raise ImportError(str(e)) from e
            elif status == 'missing':
                raise ImportError(f'mppi_{backend}_ext is not built (Control_Toolkit_ASF/Controllers/MPPICpp/build.sh {backend})')
            else:
                # An outdated module may not match the Python side (e.g. new arguments): do not use it
                raise ImportError(f'mppi_{backend}_ext is older than the C++ sources, rebuild it '
                                  f'(Control_Toolkit_ASF/Controllers/MPPICpp/build.sh {backend})')
    return importlib.import_module(name)
