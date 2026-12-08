"""Run from a source checkout:  py run.py"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from autoquiz.main import main  # noqa: E402

main()
