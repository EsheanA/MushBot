#!/usr/bin/env python3
"""Ask the C++ service for one pick, execute it, acknowledge deposition and repeat."""
import json
import time
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.qos import DurabilityPolicy, QoSProfile
from scipy.spatial.transform import Rotation
from std_msgs.msg import String

from mushbot_ros.msg import Scene
from mushbot_ros.srv import NextPick
from simulation.attachment import attach, move_attached
from simulation.cycle import Pick, motion, release_pose, tray_layout


def next_pick(node, client, scene_id, deposited):
    request = NextPick.Request(scene_id=scene_id, deposited=deposited)
    deadline = time.monotonic() + 40
    while rclpy.ok() and time.monotonic() < deadline:
        if not client.wait_for_service(timeout_sec=1.):
            continue
        future = client.call_async(request)
        rclpy.spin_until_future_complete(node, future, timeout_sec=10.)
        if not future.done():
            raise TimeoutError("The planner did not reply")
        reply = future.result()
        if reply.error:
            raise RuntimeError(reply.error)
        if reply.ready:
            return reply
        # The transient scene can arrive at the simulator before the planner.
        time.sleep(.2)
    raise TimeoutError("Planner never received the same scene")


def pose_message(node, matrix):
    msg = PoseStamped()
    msg.header.stamp = node.get_clock().now().to_msg()
    msg.header.frame_id = 'world'
    pos, rot = msg.pose.position, msg.pose.orientation
    pos.x, pos.y, pos.z = (matrix[:3, 3] / 1000.).tolist()
    rot.x, rot.y, rot.z, rot.w = Rotation.from_matrix(matrix[:3,:3]).as_quat().tolist()
    return msg


def run(node, scene, count, realtime):
    client = node.create_client(NextPick, '/mushbot/next_pick')
    poses = node.create_publisher(PoseStamped, '/mushbot/gripper_pose', 10)
    phases = node.create_publisher(String, '/mushbot/phase', 10)
    caps = {cap.id: cap for cap in scene.caps}
    clouds = {k:np.asarray(cap.xyz_mm).reshape(-1, 3) for k,cap in caps.items()}
    slots, _ = tray_layout(clouds, min(len(clouds), count))
    travel_z = max(pts[:,2].max() for pts in clouds.values()) + 85
    log, deposited = [], []
    previous = None
    for slot in slots:
        reply = next_pick(node, client, scene.scene_id, deposited)
        if not reply.found:
            break
        key, idx = reply.cap_id, reply.candidate_index
        if key in deposited:
            raise RuntimeError('Planner repeated a deposited cap')
        g = caps[key].grasps[idx]
        contact = np.asarray(g.contact).reshape(4,4)
        q = dict(world_contact=contact, world_pre=np.asarray(g.pre).reshape(4,4))
        destination = release_pose(clouds[key], q, slot)
        pick = Pick(key, chr(65+idx), reply.score, q, reply.eligible,
                    reply.available_caps, destination)
        node.get_logger().info(f'{pick.name}   {reply.score:.2f}/100   {reply.eligible} eligible')
        local = attach(clouds[key], contact)
        last = None
        for phase, _, pose, held in motion(pick, previous, travel_z, 24):
            if held:
                clouds[key] = move_attached(local, pose)
            if phase != last:
                phases.publish(String(data=f'{pick.name} {phase}'))
                last = phase
            poses.publish(pose_message(node, pose))
            if realtime:
                rclpy.spin_once(node, timeout_sec=0.)
                time.sleep(1/24)
            previous = pose
        np.testing.assert_allclose(clouds[key], move_attached(local, destination), atol=1e-7)
        deposited.append(key)
        log.append(dict(target=pick.name, score=reply.score, eligible=reply.eligible,
                        eligible_caps=reply.available_caps, world_release=destination.tolist()))
    return log


def main():
    rclpy.init()
    node = rclpy.create_node('harvest_simulator')
    try:
        count = node.declare_parameter('picks',3).value
        realtime = node.declare_parameter('realtime',True).value
        out = Path(node.declare_parameter('output','/output/ros-picks.json').value)
        if count < 1:
            raise ValueError('picks must be positive')
        inbox = []
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        sub = node.create_subscription(Scene, '/mushbot/scene', lambda msg: inbox.append(msg), qos)
        deadline = time.monotonic() + 60
        while not inbox and rclpy.ok() and time.monotonic()<deadline:
            rclpy.spin_once(node, timeout_sec=.5)
        if not inbox:
            raise TimeoutError("No scene received from perception")
        node.destroy_subscription(sub)
        log = run(node, inbox[0], count, realtime)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(log, indent=2, allow_nan=False))
        node.get_logger().info(f'Simulated {len(log)} deposits')
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
