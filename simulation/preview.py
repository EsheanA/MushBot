"""Small orthographic point-cloud renderer for the single-pick demo."""
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from planning.poses import transform_points


def cup_mesh():
    # Rotationally symmetric sample points in the tool's local coordinate frame.
    # Each section gives start/end distance behind the lip, radii, and RGB.
    steel, rubber, mint = (172,195,209), (69,90,107), (57,225,189)
    sections = [(0,1,5,5,mint), (1,4,5,3,rubber), (4,5,3,4.5,steel),
                (5,8,4.5,2.6,rubber), (8,10,3,3,mint), (10,22,2.4,2.4,steel),
                (22,24,4,4,rubber), (24,28,4,4,steel), (28,30,4,4,rubber),
                (30,30,4,0,steel)]
    points, colors = [], []
    for lo, hi, r0, r1, rgb in sections:
        angle, u = np.meshgrid(np.linspace(0, 2*np.pi, 180), np.linspace(0, 1, 100))
        radius = r0 + (r1-r0)*u
        points.append(np.stack([radius*np.cos(angle), radius*np.sin(angle),
                                -(lo + (hi-lo)*u)], axis=-1).reshape(-1, 3))
        shade = .78 + .22*np.cos(angle+2.4)
        colors.append(shade.reshape(-1, 1)*rgb)
    return np.vstack(points), np.vstack(colors).astype('uint8')


def render(frames, clouds, colors, key, label, grasp, out):
    W, H = 800, 540
    right = np.array([.8, -.6, 0.])
    up = np.array([.36, .48, .8])
    camera = np.column_stack([right, -up, np.cross(right, up)])
    centre = np.asarray(grasp['p']) + 27*np.asarray(grasp['n'])
    scale = 4.05

    def draw(buffer, xyz, rgb, size):
        # Keep the closest sample at each screen pixel.
        depth, image = buffer
        x, y, z = ((xyz - centre) @ camera * scale).T
        x = np.rint(x + W/2).astype(int)
        y = np.rint(y + H/2).astype(int)
        visible = (x >= size) & (x < W-size) & (y >= size) & (y < H-size)
        x, y, z, rgb = x[visible], y[visible], z[visible], rgb[visible]
        for dx in range(-size, size+1):
            for dy in range(-size, size+1):
                row, col = y+dy, x+dx
                np.maximum.at(depth, (row, col), z)
                keep = z == depth[row, col]
                image[row[keep], col[keep]] = rgb[keep]

    bg = np.full((H, W), -np.inf), np.full((H, W, 3), [13,24,33], dtype='uint8')
    for k in clouds:
        if k != key:
            draw(bg, clouds[k], (colors[k]*.55).astype('uint8'), 1)
    tool, tool_rgb = cup_mesh()
    title = ImageFont.load_default(size=22)
    text = ImageFont.load_default(size=16)
    images = []
    for stage, pose, moved in frames:
        buf = tuple(a.copy() for a in bg)
        draw(buf, moved, colors[key], 1)
        draw(buf, transform_points(pose, tool), tool_rgb, 1)
        im = Image.fromarray(buf[1])
        pen = ImageDraw.Draw(im)
        pen.rectangle((0,0,W,46), fill='#0a1219')
        pen.text((18,11), label+'   /   '+stage, font=title, fill='#65eed3')
        pen.text((W-18,15),'KINEMATIC PREVIEW',anchor='ra',font=text, fill='#c3d3df')
        pen.rectangle((0,H-35,W,H), fill='#0a1219')
        pen.text((18,H-27), 'RGB-D point cloud   /   Assumed calibration',font=text,fill='#c3d3df')
        lift = np.linalg.norm(moved[0] - clouds[key][0])
        pen.text((W-18,H-27), f'Cap travel   {lift:.1f} mm',anchor='ra',font=text,fill='#65eed3')
        images.append(im)
    out.parent.mkdir(parents=True, exist_ok=True)
    times = [60]*len(images)
    times[0], times[-1] = 600, 1300
    images[0].save(out, save_all=True, append_images=images[1:], duration=times, loop=0)
