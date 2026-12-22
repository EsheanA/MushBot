#!/usr/bin/env python3
"""Replay filtered YOLO predictions and compute suction candidates once per scene."""
from array import array
from pathlib import Path
from uuid import uuid4

import numpy as np
import rclpy
from rclpy.qos import DurabilityPolicy, QoSProfile

from harvest import load_scene
from mushbot_ros.msg import Cap, Grasp, Scene


def encode(folder):
    caps, candidates = load_scene(folder)
    scene = Scene(scene_id=uuid4().hex)
    for key, data in caps.items():
        cap = Cap(id=key)
        cap.xyz_mm = array('d',data['xyz'].ravel().tolist())
        for q in candidates[key]:
            g = Grasp()
            g.contact = np.asarray(q['world_contact']).ravel().tolist()
            g.pre = np.asarray(q['world_pre']).ravel().tolist()
            g.radius_mm = float(q['radius_mm'])
            g.radius_px = q['radius_px']
            g.edge_px = q['edge_px']
            g.rms_mm = q['rms_mm']
            g.tilt_deg = q['tilt_deg']
            cap.grasps.append(g)
        scene.caps.append(cap)
    return scene


def main():
    rclpy.init()
    node = rclpy.create_node('perception_replay')
    folder = Path(node.declare_parameter('scene', '/scene').value)
    qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    pub = node.create_publisher(Scene, '/mushbot/scene', qos)
    scene = encode(folder)
    pub.publish(scene)
    node.get_logger().info(f'Published {len(scene.caps)} filtered caps')
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
