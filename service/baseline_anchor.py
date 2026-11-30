"""Run one registered cell through the unmodified baseline runner and original extensions."""
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "baselines/service"))
import service
from protocol import configs as r3_configs


def anchor_only(artifact, experiment, scale):
    cells, policies = r3_configs(artifact, experiment, scale)
    assert experiment == "E10" and scale == 1_000_000
    return [next(cell for cell in cells if cell["name"] == "u16_m16")], policies


if __name__ == "__main__":
    service.configs = anchor_only
    service.main()
