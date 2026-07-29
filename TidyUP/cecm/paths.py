import os
import sys


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OTPL_DIR = os.path.join(PROJECT_ROOT, "otpl")
CONFIG_DIR = os.path.join(PROJECT_ROOT, "configs")
DOMAIN_DIR = os.path.join(PROJECT_ROOT, "domains")
BUNDLED_PLANNER = os.path.join(PROJECT_ROOT, "popf")


def ensure_vendored_otpl_on_path() -> None:
    if OTPL_DIR not in sys.path:
        sys.path.insert(0, OTPL_DIR)
