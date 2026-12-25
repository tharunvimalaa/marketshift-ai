"""Download public datasets listed in a profile. Usage: download_data.py [--profile local] [--which all|zenodo|tardis|lobstream|binance|tardis_extra]"""
import argparse
import sys

from marketshift.config import load_config
from marketshift.ingestion.download import run

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--profile", default="local")
p.add_argument("--which", default="all", choices=["all", "zenodo", "tardis", "lobstream", "binance", "tardis_extra"])
p.add_argument("--dry-run", action="store_true")
p.add_argument("--day", help="only this Tardis day, YYYY-MM-DD")
a = p.parse_args()
sys.exit(1 if run(load_config(a.profile), a.which, a.dry_run, a.day) else 0)
