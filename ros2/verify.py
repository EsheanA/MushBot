"""End-to-end parity check. Compare the node result with the original Python plan."""
import json
import sys
from pathlib import Path

import numpy as np

from harvest import load_scene
from simulation.cycle import plan, tray_layout


def verify(scene, output, count):
    caps, candidates = load_scene(scene)
    clouds = {key: cap['xyz'] for key,cap in caps.items()}
    slots, _ = tray_layout(clouds, min(len(clouds), count))
    expected = plan(clouds, candidates, slots)
    actual = json.loads(output.read_text())
    if len(expected) != len(actual):
        raise ValueError("Different number of picks")
    for p, row in zip(expected,actual):
        if (p.name,p.eligible,p.available_caps) != (row['target'],row['eligible'],row['eligible_caps']):
            raise ValueError(f"Expected {p.name}, {p.eligible} eligible on {p.available_caps} caps. Got {row}")
        np.testing.assert_allclose(row['score'],p.score,rtol=0,atol=1e-8)
        np.testing.assert_allclose(row['world_release'],p.destination,rtol=0,atol=1e-7)
    print('ROS 2 and Python plans agree:', [p.name for p in expected])


if __name__ == '__main__':
    verify(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
