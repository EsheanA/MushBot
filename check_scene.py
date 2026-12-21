"""Run from the MushroomRobot root. Each saved file describes one instance."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from perception.components import largest_component
from perception.cloud import deproject, estimate_normal
from perception.outlier import remove_outliers
from planning.poses import grasp_poses, transform, transform_points
from simulation.attachment import attach, move_attached


def instances(path, args):
    if args.labels:
        with Image.open(path) as image:
            w, h = image.size
        labels = path.parent.parent / "labels" / (path.stem + ".txt")
        for line in labels.read_text().splitlines():
            if not line.strip():
                continue
            category, *coords = line.split()
            vertices = np.array(coords, float).reshape(-1, 2) * [w, h]
            layer = Image.new("L", (w, h))
            ImageDraw.Draw(layer).polygon(np.rint(vertices).astype(int).flatten().tolist(), fill=1)
            yield np.asarray(layer, bool), int(category), np.nan
        return

    from ultralytics import YOLO
    result = YOLO(args.weights).predict(str(path), device=args.device,
                                       retina_masks=True, verbose=False)[0]
    if result.masks is not None:
        for mask, box in zip(result.masks.data, result.boxes, strict=True):
            yield mask.cpu().numpy() > 0.5, int(box.cls.item()), float(box.conf.item())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--labels", action="store_true", help="Use annotations instead of inference")
    parser.add_argument("--weights", default="runs/segment/baseline_30/weights/best.pt")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--camera", nargs=5, type=float, metavar=("FX","FY","CX","CY","MM_PER_UNIT"))
    parser.add_argument("--height", type=float, default=300., help="Simulated camera height in mm")
    parser.add_argument("--out", type=Path, default=Path("runs/connected"))
    args = parser.parse_args()
    path = args.image or next(Path("data/m18k/valid/images").glob("1620_1680296295*.jpg"))
    rgb = np.asarray(Image.open(path).convert("RGB"))
    depth = np.load(path.parent.parent / "depth" / (path.stem + ".npy"))
    h, w = depth.shape
    camera = args.camera or [650., 650., w/2, h/2, 0.1]
    source = "labels" if args.labels else "predictions"
    folder = args.out / source / path.stem
    folder.mkdir(parents=True, exist_ok=True)
    print(source, path.name)
    print("Camera parameters", camera, "(illustrative defaults)" if not args.camera else "")
    print("Simulated overhead camera height", args.height)
    world_camera = transform(np.diag([1., -1., -1.]), [0, 0, args.height])
    saved = 0
    for i, (mask, category, confidence) in enumerate(instances(path, args)):
        raw, colors, pixels = deproject(rgb, depth, mask, *camera)
        if len(raw) < 100:
            print(i, "Skipped small mask", len(raw))
            continue
        points, keep = remove_outliers(raw)
        # Use the same row selection for geometry, colour and pixel coordinates.
        connected = largest_component(pixels[keep])
        keep[keep] = connected
        points = raw[keep]
        if len(points) < 100:
            print(i, "Skipped small connected patch", len(points))
            continue
        # A temporary sample on the visible surface, pending grasp planning.
        index = np.argmin(np.linalg.norm(points - points.mean(axis=0), axis=1))
        try:
            normal, eigenvalues = estimate_normal(points, index)
        except ValueError as error:
            print(i, "Skipped", error)
            continue
        pre, contact = grasp_poses(points[index], normal)
        world_pre = world_camera @ pre
        world_contact = world_camera @ contact
        world_points = transform_points(world_camera, points)
        local = attach(world_points, world_contact)
        lifted = move_attached(local, world_pre)
        np.testing.assert_allclose(move_attached(local, world_contact), world_points, atol=1e-8)
        np.testing.assert_allclose(lifted[index], world_pre[:3, 3], atol=1e-8)
        np.savez_compressed(folder / f"cap_{i:03d}.npz", xyz=world_points,
            rgb=colors[keep], uv=pixels[keep], contact_index=index,
            normal=world_camera[:3, :3] @ normal, eigenvalues=eigenvalues,
            world_pre=world_pre, world_contact=world_contact, world_camera=world_camera,
            local_points=local, camera=camera, category=category, confidence=confidence)
        print(i, len(raw), "->", len(points), "contact", world_points[index].round(2),
              "normal", (-world_contact[:3, 2]).round(3))
        saved += 1
    print("Saved", saved, "caps in", folder)
    if not saved:
        raise SystemExit("No usable masks. Check the input and model.")


if __name__ == "__main__":
    main()
