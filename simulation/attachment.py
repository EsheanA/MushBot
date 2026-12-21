from planning.poses import inverse_transform, transform_points


def attach(world_points, world_from_gripper):
    """Call once at contact. Keep these gripper-local coordinates fixed."""
    return transform_points(inverse_transform(world_from_gripper), world_points)


def move_attached(local_points, world_from_gripper):
    """Use the original local points with the current gripper pose each frame."""
    return transform_points(world_from_gripper, local_points)
