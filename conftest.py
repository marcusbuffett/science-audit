"""Shared pytest setup. No test may reach the live database."""

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent

# One numeric thread per process: the suite parallelises across pytest-xdist
# workers. This must happen before numpy or cv2 is imported.
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "OPENCV_FOR_THREADS_NUM"):
    os.environ.setdefault(name, "1")

# scripts/audit_db.py falls back to .env.local, which holds production
# credentials. An environment value wins over that file, so block it here.
os.environ["DATABASE_URL"] = "postgresql://blocked-in-tests.invalid/none"


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "corpus(*paths): needs these private corpus files; globs and {param} names allowed. "
        "See scripts/fetch_test_corpus.sh.",
    )


def pytest_runtest_setup(item):
    params = item.callspec.params if hasattr(item, "callspec") else {}
    for mark in item.iter_markers("corpus"):
        for path in mark.args:
            path = path.format(**params)
            if not any(ROOT.glob(path)):
                pytest.skip(f"private corpus file not installed: {path}")


def _postgres_bin():
    if found := shutil.which("initdb"):
        return Path(found).parent
    versions = sorted(Path("/usr/lib/postgresql").glob("*/bin/initdb"))
    return versions[-1].parent if versions else None


@pytest.fixture(scope="session")
def _postgres_url():
    """A throwaway Postgres on a private Unix socket, with every migration applied."""
    bin_dir = _postgres_bin()
    if bin_dir is None:
        pytest.skip("needs a local Postgres server (initdb)")
    # Socket paths are limited to about 100 characters, so avoid pytest's tmp_path.
    with tempfile.TemporaryDirectory(prefix="audit-pg-") as tmp:
        data = f"{tmp}/data"
        subprocess.run(
            [
                bin_dir / "initdb",
                "-D",
                data,
                "-U",
                "test",
                "-A",
                "trust",
                "-E",
                "UTF8",
                "--no-sync",
            ],
            check=True,
            capture_output=True,
        )
        subprocess.run(
            [
                bin_dir / "pg_ctl",
                "-D",
                data,
                "-w",
                "-l",
                f"{tmp}/log",
                "-o",
                f"-c listen_addresses='' -k {tmp} -F",
                "start",
            ],
            check=True,
            capture_output=True,
        )
        try:
            url = f"postgresql://test@/postgres?host={tmp}"
            # psql sends one statement at a time, which CREATE INDEX CONCURRENTLY needs.
            migrations = [
                a
                for p in sorted((ROOT / "migrations").glob("*.sql"))
                for a in ("-f", p)
            ]
            subprocess.run(
                [
                    bin_dir / "psql",
                    "-X",
                    "-q",
                    "-v",
                    "ON_ERROR_STOP=1",
                    "-d",
                    url,
                    *migrations,
                ],
                check=True,
                capture_output=True,
            )
            yield url
        finally:
            subprocess.run(
                [bin_dir / "pg_ctl", "-D", data, "-m", "immediate", "stop"],
                check=True,
                capture_output=True,
            )


@pytest.fixture
def scratch_db(_postgres_url, monkeypatch):
    """Point DATABASE_URL at the throwaway server for one test."""
    monkeypatch.setenv("DATABASE_URL", _postgres_url)
