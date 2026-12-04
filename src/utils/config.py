from pathlib import Path
import yaml

def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg

def experiment_dir(cfg):
    path = Path(cfg["experiment"]["output_dir"]) / cfg["experiment"]["name"]
    path.mkdir(parents=True, exist_ok=True)
    return path
