"""Authors' train.py with its output folder moved. Usage: pretrain.py <folder> <arguments of train.py>"""

import runpy
import sys

from adapted_sequential_diffusion import config

config.MODELS_DIR, config.SAMPLES_DIR = sys.argv[1] + "/models", sys.argv[1] + "/samples"
sys.argv = ["train.py", *sys.argv[2:]]
runpy.run_path("code/scripts/diffusion/train.py", run_name="__main__")
