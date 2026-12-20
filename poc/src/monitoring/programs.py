"""The four monitoring programs: fixed versions, with the checksums their makers published.

They go to storage/monitoring/programs (gitignored). To update one, change its version, address and
checksum here and run scripts/install_monitoring.py again.
"""

import hashlib
import shutil
import tarfile
import zipfile
from dataclasses import dataclass
from pathlib import Path

import httpx

from . import settings

GITHUB = "https://github.com"


@dataclass(frozen=True)
class Program:
    name: str
    version: str
    url: str
    sha256: str
    exe: str  # inside the package

    @property
    def folder(self) -> Path:
        return settings.PROGRAMS_DIR / f"{self.name}-{self.version}"

    @property
    def path(self) -> Path:
        return self.folder / self.exe

    @property
    def installed(self) -> bool:
        return self.path.is_file()


PROMETHEUS = Program(
    "prometheus", "3.17.0",
    f"{GITHUB}/prometheus/prometheus/releases/download/v3.17.0/prometheus-3.17.0.windows-amd64.zip",
    "855e5b8faef5b332da9ee49dd18cb14eaa8e215cdccf0a7e54c3f24cec39f3d9",
    "prometheus-3.17.0.windows-amd64/prometheus.exe")
LOKI = Program(
    "loki", "3.7.11",
    f"{GITHUB}/grafana/loki/releases/download/v3.7.11/loki-windows-amd64.exe.zip",
    "25614f6ac51ffc596a699a77a37ebf6a814587565ea23eb2d4c49e3b7a71efbb",
    "loki-windows-amd64.exe")
ALLOY = Program(
    "alloy", "1.23.0",
    f"{GITHUB}/grafana/alloy/releases/download/v1.23.0/alloy-windows-amd64.exe.zip",
    "2d0b751b2dfbab8ad69559490865bdebb80ab87b93a3a4a4ed48ff51b6b072d3",
    "alloy-windows-amd64.exe")
GRAFANA = Program(
    "grafana", "13.4.0",
    "https://dl.grafana.com/grafana/release/13.4.0/grafana_13.4.0_47910217634_windows_amd64.tar.gz",
    "f08399b77b1725de5bdd127d819c642ce8c90bd00ace72f7a7215916ce610029",
    "bin/grafana.exe")
PROGRAMS = (PROMETHEUS, LOKI, ALLOY, GRAFANA)


def install(program: Program) -> None:
    """Download, compare the checksum, unpack. Nothing is kept of a package that doesn't match."""
    if program.installed:
        print(f"{program.name} {program.version}: already installed")
        return
    downloads = settings.MONITORING_DIR / "downloads"
    downloads.mkdir(parents=True, exist_ok=True)
    package = downloads / program.url.rsplit("/", 1)[1]
    if not (package.is_file() and _sha256(package) == program.sha256):
        _download(program, package)
    if _sha256(package) != program.sha256:
        package.unlink()
        raise RuntimeError(f"{program.name}: the download doesn't match its published checksum")
    unpacking = program.folder.with_suffix(".unpacking")
    shutil.rmtree(unpacking, ignore_errors=True)
    unpacking.mkdir(parents=True)
    _unpack(package, unpacking)
    if not (unpacking / program.exe).is_file():
        # Some packages have one folder around everything.
        inner = [p for p in unpacking.iterdir() if (p / program.exe).is_file()]
        if not inner:
            raise RuntimeError(f"{program.name}: {program.exe} is not in the package")
        inner[0].rename(program.folder)
        shutil.rmtree(unpacking)
    else:
        unpacking.rename(program.folder)
    package.unlink()
    print(f"{program.name} {program.version}: installed in {program.folder}")


def _download(program: Program, target: Path) -> None:
    with httpx.stream("GET", program.url, follow_redirects=True, timeout=60) as r:
        r.raise_for_status()
        total, done, shown = int(r.headers.get("content-length", 0)), 0, -1
        with target.open("wb") as file:
            for piece in r.iter_bytes(1024 * 1024):
                file.write(piece)
                done += len(piece)
                percent = 100 * done // total if total else 0
                if percent // 5 != shown:
                    shown = percent // 5
                    print(f"{program.name} [{'#' * shown:-<20}] {percent}% of {total / 1e6:.0f} MB", flush=True)


def _unpack(package: Path, folder: Path) -> None:
    if package.suffix == ".zip":
        with zipfile.ZipFile(package) as z:
            z.extractall(folder)
    else:
        with tarfile.open(package) as t:
            t.extractall(folder, filter="data")


def _sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()
