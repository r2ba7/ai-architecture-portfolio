"""Download Prometheus, Loki, Alloy and Grafana into storage/monitoring (about 700 MB unpacked).

Fixed versions, each compared with its published checksum. Already installed ones are skipped.

Run:  uv run python scripts/install_monitoring.py
"""

from monitoring.programs import PROGRAMS, install


def main() -> None:
    for number, program in enumerate(PROGRAMS, start=1):
        print(f"{number}/{len(PROGRAMS)}  {program.name}")
        install(program)


if __name__ == "__main__":
    main()
