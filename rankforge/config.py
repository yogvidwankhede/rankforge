"""The experiment configuration. Set RANKFORGE_CONFIG to run a different experiment."""
import json
import os
from pathlib import Path

DEFAULT = Path(__file__).resolve().parent.parent / "configs" / "default.json"
PATH = Path(os.environ.get("RANKFORGE_CONFIG", DEFAULT))
CONFIG = json.loads(PATH.read_text())
SEED = CONFIG["seed"]
DATA = Path(CONFIG["data_dir"])
RESULTS = Path(CONFIG["results_dir"])
