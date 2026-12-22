"""Compare the C++ planner's entire pick sequence against Python on the same data."""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from harvest import load_scene
from planning.poses import grasp_poses
from planning.ranking import rank_grasps


def check(exe, clouds, candidates):
    lines = [str(len(clouds))]
    for k, points in clouds.items():
        lines.append(f"{k} {points.size} {len(candidates[k])}")
        lines.append(" ".join(map(str, points.ravel().tolist())))
        for q in candidates[k]:
            row = [*np.ravel(q['world_contact']), *np.ravel(q['world_pre']),
                   q['radius_mm'], q['radius_px'], q['edge_px'], q['rms_mm'], q['tilt_deg']]
            lines.append(" ".join(map(str, row)))
    raw = subprocess.check_output([exe], input="\n".join(lines)+"\n", text=True)
    active = clouds.copy()
    result = []
    for line in raw.splitlines():
        key, idx, score, eligible, available = line.split()
        ranked = rank_grasps(active, candidates)
        expected, k, letter, _ = ranked[0]
        assert (int(key), int(idx)) == (k, ord(letter)-65)
        assert (int(eligible), int(available)) == (len(ranked), len({p[1] for p in ranked}))
        np.testing.assert_allclose(float(score), expected, atol=1e-9, rtol=0)
        result.append(f"{k}{letter}")
        del active[k]
    assert not rank_grasps(active, candidates)
    print("Matched through exhaustion:", result)


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as temp:
        exe = Path(temp)/'planner'
        subprocess.run(['c++','-std=c++17','-O2','-Wall','-Wextra','-Werror',
                        '-I',ROOT/'ros2/mushbot_ros/src',ROOT/'ros2/test/replay.cpp',
                        '-o',exe],check=True)
        # The upper cap obstructs the higher-scoring lower cap until it is removed.
        clouds = {1:np.array([[0.,0.,60.]]), 2:np.array([[0.,0.,20.]])}
        qs = {}
        for key, points in clouds.items():
            pre, contact = grasp_poses(points[0], [0,0,1])
            qs[key] = [dict(world_pre=pre, world_contact=contact, rms_mm=.3/key,
                            tilt_deg=0., radius_mm=5., edge_px=30., radius_px=15.)]
        check(exe,clouds,qs)
        check(exe,clouds,{1:[],2:qs[2]})
        folders = [Path(p) for p in sys.argv[1:]] or sorted((ROOT/'runs/connected/predictions').glob('*/'))
        if not folders:
            raise SystemExit("Pass a folder containing filtered cap NPZ files")
        for folder in folders:
            caps, qs = load_scene(folder)
            check(exe,{k:cap['xyz'] for k,cap in caps.items()},qs)
