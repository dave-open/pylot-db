"""pylot_db must import without the calculation stack, and without DAVE.

ADR-7 and ADR-8.  A split maintained by convention alone does not survive: a
stray import in a rarely-taken branch silently re-couples the packages and
nobody notices until an end user's install breaks.

The test blocks the forbidden modules rather than relying on them being
absent, so it is meaningful in a development environment where they *are*
installed -- which is exactly where the accidental import gets written.
"""

import subprocess
import sys
import textwrap

import pytest

FORBIDDEN = ["capytaine", "pymeshup", "cadquery", "numba", "DAVE", "pylot_bem"]

_BLOCKER = """
import sys

BLOCKED = {modules!r}

class Blocker:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in BLOCKED:
            raise ImportError(f"{{name}} is blocked by the pylot_db import guard")
        return None

sys.meta_path.insert(0, Blocker())
"""


def _run(modules: list[str], body: str) -> subprocess.CompletedProcess:
    """Run `body` in a subprocess where `modules` cannot be imported."""
    script = _BLOCKER.format(modules=modules) + textwrap.dedent(body)
    return subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)


# Import *every* submodule, not just the package.  Covering only `pylot_db`
# would leave the guard blind to any module that __init__ does not happen to
# import -- and it would keep passing while doing so, which is worse than not
# having it.
_IMPORT_PYLOT_DB = """
    import importlib
    import pkgutil

    import pylot_db

    imported = ["pylot_db"]
    for info in pkgutil.walk_packages(pylot_db.__path__, prefix="pylot_db."):
        importlib.import_module(info.name)
        imported.append(info.name)

    if len(imported) < 2:
        raise AssertionError(
            f"only found {imported}; the walk found no submodules, so this "
            "test is not covering anything"
        )

    leaked = sorted(m for m in sys.modules if m.split(".")[0] in BLOCKED)
    if leaked:
        raise AssertionError(f"forbidden modules imported: {leaked}")
    print("OK", len(imported))
"""


def test_imports_without_calculation_stack_or_dave():
    result = _run(FORBIDDEN, _IMPORT_PYLOT_DB)
    assert result.returncode == 0, (
        "pylot_db failed to import with the calculation stack blocked.\n"
        f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )
    assert "OK" in result.stdout


@pytest.mark.parametrize("module", FORBIDDEN)
def test_each_forbidden_module_individually(module):
    """Name the offender when the combined test fails."""
    result = _run([module], _IMPORT_PYLOT_DB)
    assert result.returncode == 0, f"pylot_db imports {module!r}, which it must not.\nstderr:\n{result.stderr}"


def test_guard_itself_blocks():
    """The blocker must actually block.

    Without this, every test above would pass vacuously the day the mechanism
    breaks -- and it would look like a clean bill of health.  Probed against a
    stdlib module rather than against pylot_db's own imports, so it keeps
    working whatever pylot_db grows to depend on.
    """
    result = _run(["decimal"], "\n    import decimal\n    print('NOT BLOCKED')\n")
    assert result.returncode != 0, "the import guard did not block a blocked module"
    assert "NOT BLOCKED" not in result.stdout
    assert "blocked by the pylot_db import guard" in result.stderr
