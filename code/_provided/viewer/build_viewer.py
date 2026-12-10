"""Build the small, offline Assignment 3 point-cloud viewer.

No JavaScript package or web server is needed. Output HTML contains the viewer,
predicted point clouds and optional supplied poses. No reference depth is read.
"""
from __future__ import annotations

import argparse
import base64
import json
import mimetypes
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PLY_TYPES = {
    "char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1",
    "short": "i2", "int16": "i2", "ushort": "u2", "uint16": "u2",
    "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
    "float": "f4", "float32": "f4", "double": "f8", "float64": "f8",
}
VK_CREDIT = {"text": "Virtual KITTI 2 — NAVER; Cabon, Murray & Humenberger (2020). CC BY-NC-SA 3.0.",
             "url": "https://europe.naverlabs.com/proxy-virtual-worlds-vkitti-2/"}
KITTI_CREDIT = {"text": "KITTI — Geiger, Lenz, Urtasun and collaborators. CC BY-NC-SA 3.0.",
               "url": "https://www.cvlibs.net/datasets/kitti/eval_odometry.php"}


def read_ply(path):
    """Read common vertex-first PLY files; the browser supports wider PLY ordering."""
    with Path(path).open("rb") as stream:
        if stream.readline().strip() != b"ply":
            raise ValueError(f"Not a PLY file: {path}")
        fmt, count, properties, element = None, None, [], None
        for _ in range(10000):
            line = stream.readline()
            if not line:
                raise ValueError("Truncated PLY header")
            parts = line.decode("ascii").strip().split()
            if not parts:
                continue
            if parts[0] == "end_header":
                break
            if parts[0] == "format":
                fmt = parts[1]
            elif parts[0] == "element":
                if element is None and parts[1] != "vertex":
                    raise ValueError("The Python builder requires a vertex-first PLY file")
                element = parts[1]
                if element == "vertex":
                    count = int(parts[2])
            elif parts[0] == "property" and element == "vertex":
                if parts[1] == "list":
                    raise ValueError("The Python builder does not support lists in vertex records")
                if parts[1] not in PLY_TYPES:
                    raise ValueError(f"Unsupported PLY type: {parts[1]}")
                properties.append((parts[2], PLY_TYPES[parts[1]]))
        else:
            raise ValueError("PLY header is too long")
        if count is None or not 0 < count <= 10_000_000:
            raise ValueError("PLY must contain between 1 and 10,000,000 vertices")
        names = [name for name, _ in properties]
        if any(name not in names for name in ("x", "y", "z")):
            raise ValueError("PLY must contain x, y and z")
        if fmt == "ascii":
            rows = []
            for _ in range(count):
                line = stream.readline()
                if not line:
                    raise ValueError("Truncated ASCII PLY")
                row = [float(x) for x in line.split()]
                if len(row) != len(properties):
                    raise ValueError("Incorrect ASCII PLY vertex width")
                rows.append(row)
            values = np.asarray(rows, np.float64)
            columns = {name: values[:, i] for i, name in enumerate(names)}
        elif fmt in ("binary_little_endian", "binary_big_endian"):
            endian = "<" if fmt == "binary_little_endian" else ">"
            dtype = np.dtype([(name, endian + kind) for name, kind in properties])
            raw = stream.read(dtype.itemsize * count)
            if len(raw) != dtype.itemsize * count:
                raise ValueError("Truncated binary PLY")
            values = np.frombuffer(raw, dtype=dtype)
            columns = {name: values[name] for name in names}
        else:
            raise ValueError("Unsupported PLY format")
    points = np.column_stack([columns[name] for name in ("x", "y", "z")])
    aliases = [("red", "r", "diffuse_red"), ("green", "g", "diffuse_green"), ("blue", "b", "diffuse_blue")]
    color_names = [next((name for name in options if name in names), None) for options in aliases]
    if all(color_names):
        colors = np.column_stack([columns[name] for name in color_names])
        float_colors = all(dict(properties)[name].startswith("f") for name in color_names)
        if float_colors and np.isfinite(colors).all() and colors.max(initial=0) <= 1 and colors.min(initial=0) >= 0:
            colors = colors * 255
    else:
        colors = np.tile([171, 210, 204], (len(points), 1))
    return points, colors


def load_cloud(path, max_points):
    path = Path(path)
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as cloud:
            points = np.asarray(cloud["points"])
            colors = np.asarray(cloud["colors"])
        if np.issubdtype(colors.dtype, np.floating) and np.isfinite(colors).all() and colors.max(initial=0) <= 1:
            colors = colors * 255
    elif path.suffix.lower() == ".ply":
        points, colors = read_ply(path)
    else:
        raise ValueError("Cloud must be a .ply or .npz file")
    if points.ndim != 2 or points.shape[1] != 3 or colors.shape != points.shape:
        raise ValueError(f"Expected N×3 points and RGB colors in {path}")
    finite = np.isfinite(points).all(axis=1) & (np.abs(points) <= np.finfo(np.float32).max).all(axis=1)
    points = np.asarray(points[finite], dtype="<f4")
    colors = np.clip(np.nan_to_num(colors[finite]), 0, 255).astype("u1")
    full_count = len(points)
    if not full_count:
        raise ValueError(f"No finite points in {path}")
    if full_count > max_points:
        selected = np.linspace(0, full_count - 1, max_points, dtype=np.int64)
        points, colors = points[selected], colors[selected]
    record = np.empty(len(points), dtype=[("xyz", "<f4", (3,)), ("rgb", "u1", (3,))])
    record["xyz"], record["rgb"] = points, colors
    header = (f"ply\nformat binary_little_endian 1.0\nelement vertex {len(points)}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    payload = header.encode("ascii") + record.tobytes()
    return {"ply_b64": base64.b64encode(payload).decode("ascii"),
            "count": len(points), "full_count": full_count}


def load_path(path):
    if path is None:
        return {"poses": [], "source_frames": []}
    path = Path(path)
    if path.suffix.lower() == ".json":
        value = json.loads(path.read_text())
        if value.get("coordinate_system", "camera_x_right_y_down_z_forward") != "camera_x_right_y_down_z_forward":
            raise ValueError("The camera path uses an unsupported coordinate system")
        poses = np.asarray(value["poses"], np.float64)
    else:
        poses = np.load(path, allow_pickle=False)
        value = {}
    if poses.ndim != 3 or poses.shape[1:] != (4, 4) or not np.isfinite(poses).all():
        raise ValueError("Camera poses must have shape N×4×4 with finite values")
    if not np.allclose(poses[:, 3], [0, 0, 0, 1], atol=1e-5):
        raise ValueError("Invalid homogeneous pose row")
    rotations = poses[:, :3, :3]
    if not np.allclose(np.swapaxes(rotations, 1, 2) @ rotations, np.eye(3), atol=.01) or not np.allclose(np.linalg.det(rotations), 1, atol=.01):
        raise ValueError("Camera poses must contain proper rotations")
    value["poses"] = poses.tolist()
    value.setdefault("source_frames", list(range(len(poses))))
    if len(value["source_frames"]) != len(poses):
        raise ValueError("source_frames length does not match poses")
    value["coordinate_system"] = "camera_x_right_y_down_z_forward"
    return value


def load_subpixel(value, resolve, max_points):
    """Embed an optional measured comparison without modifying the baseline map."""
    if not value or not value.get("map_ply"):
        return None
    result = {**load_cloud(resolve(value["map_ply"]), max_points),
              "method": value.get("method", "Same points and original voxel groups"),
              "metrics": value.get("metrics", {}),
              "map_metrics": value.get("map_metrics", value.get("metrics", {}).get("map_metrics", {})),
              "examples": value.get("examples", []), "figures": []}
    for item in value.get("figures", []):
        path = resolve(item["path"])
        mime = mimetypes.guess_type(path.name)[0]
        if mime not in ("image/png", "image/jpeg", "image/webp"):
            raise ValueError(f"Comparison figure must be PNG, JPEG or WebP: {path}")
        result["figures"].append({"title": item.get("title", path.stem.replace("_", " ")),
                                  "caption": item.get("caption", ""),
                                  "image": f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")})
    return result


def load_improvement(value, resolve, max_points):
    """Embed a separately evaluated improvement; its retained count may differ."""
    if not value or not value.get("map_ply"):
        return None
    result = load_subpixel(value, resolve, max_points)
    result["method"] = value.get("method", "Improved stereo reconstruction")
    result["label"] = value.get("label", "Improved stereo")
    result["title"] = value.get("title", "Real reconstruction improvement")
    result["columns"] = value.get("columns", ["Quadratic SSD", result["label"]])
    if len(result["columns"]) != 2:
        raise ValueError("An improvement comparison needs two column labels")
    return result


def write_html(payload, output_path):
    text = (HERE / "template.html").read_text(encoding="utf-8")
    text = text.replace("__CSS__", (HERE / "viewer.css").read_text(encoding="utf-8"))
    text = text.replace("__JS__", (HERE / "viewer.js").read_text(encoding="utf-8"))
    serialized = json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    text = text.replace("__DATA__", serialized)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text, encoding="utf-8")
    print(f"Viewer: {output} ({output.stat().st_size:,} bytes)")
    return output


def build_empty(output_path):
    return write_html({"scenes": [], "max_points": 1_000_000}, output_path)


def build_single(cloud_path, output_path, poses_path=None, max_points=400000,
                 name=None, initial_frame=0, source_start=None, source_step=1,
                 credit=None):
    if max_points < 1:
        raise ValueError("max_points must be positive")
    scene = {"name": name or Path(cloud_path).stem, **load_cloud(cloud_path, max_points),
             **load_path(poses_path), "initial_frame": initial_frame}
    if source_start is not None:
        scene["source_frames"] = [source_start + i * source_step for i in range(len(scene["poses"]))]
    credits = [VK_CREDIT] if credit == "vkitti" else [KITTI_CREDIT] if credit == "kitti" else []
    return write_html({"scenes": [scene], "max_points": max_points, "credits": credits}, output_path)


def build_viewer(manifest_path, output_path, max_points=400000):
    """Compatibility entry point for code/run.py's results manifest."""
    if max_points < 1:
        raise ValueError("max_points must be positive")
    manifest_path = Path(manifest_path).resolve()
    manifest = json.loads(manifest_path.read_text())
    base = manifest_path.parent
    resolve = lambda value: Path(value) if Path(value).is_absolute() else base / value
    scenes, credits = [], []
    for sequence in manifest.get("sequences", []):
        cloud_path = resolve(sequence["cloud"])
        ply_path = resolve(sequence["map_ply"]) if sequence.get("map_ply") else cloud_path.with_name("map.ply")
        cloud_path = ply_path if ply_path.is_file() else cloud_path
        pose_path = resolve(sequence["poses_json"]) if sequence.get("poses_json") else resolve(sequence["poses"]) if sequence.get("poses") else None
        label = {"vkitti": "Virtual KITTI", "kitti": "KITTI"}.get(sequence.get("id"), sequence.get("title", "Map"))
        if sequence.get("duration_s") is not None:
            label += f" · {sequence['duration_s']:.1f} s"
        scene = {"name": label,
                 **load_cloud(cloud_path, max_points), **load_path(pose_path),
                 "initial_frame": int(sequence.get("initial_frame", 0))}
        if sequence.get("baseline_label"):
            scene["baseline_label"] = sequence["baseline_label"]
        comparison = load_subpixel(sequence.get("subpixel"), resolve, max_points)
        if comparison is not None:
            if comparison["count"] != scene["count"] or comparison["full_count"] != scene["full_count"]:
                raise ValueError(f"The subpixel comparison must preserve map point counts: {label}")
            scene["subpixel"] = comparison
            scene["default_method"] = "subpixel"
        improvement = load_improvement(sequence.get("improvement"), resolve, max_points)
        if improvement is not None:
            scene["improvement"] = improvement
            scene["default_method"] = "improved"
        zncc = load_improvement(sequence.get("zncc"), resolve, max_points)
        if zncc is not None:
            scene["zncc"] = zncc
            scene["default_method"] = "zncc"
        frames = sequence.get("frames", [])
        if len(frames) >= len(scene["poses"]):
            scene["source_frames"] = [frame.get("source_frame", frame.get("index", i)) for i, frame in enumerate(frames[:len(scene["poses"])])]
        scenes.append(scene)
        credit = VK_CREDIT if sequence.get("id") == "vkitti" else KITTI_CREDIT if sequence.get("id") == "kitti" else None
        if credit and credit not in credits:
            credits.append(credit)
    if not scenes:
        raise ValueError("The manifest contains no predicted maps")
    initial = next((i for i, scene in enumerate(scenes) if scene.get("improvement")), 0)
    if manifest.get("initial_sequence"):
        initial = next((i for i, sequence in enumerate(manifest.get("sequences", []))
                        if sequence.get("id") == manifest["initial_sequence"]), initial)
    return write_html({"scenes": scenes, "max_points": max_points, "credits": credits,
                       "initial_scene": initial}, output_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", nargs="?", type=Path)
    parser.add_argument("--empty", action="store_true")
    parser.add_argument("--cloud", type=Path)
    parser.add_argument("--poses", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-points", type=int, default=400000)
    parser.add_argument("--name")
    parser.add_argument("--initial-frame", type=int, default=0)
    parser.add_argument("--source-start", type=int)
    parser.add_argument("--source-step", type=int, default=1)
    parser.add_argument("--credit", choices=("vkitti", "kitti"))
    args = parser.parse_args()
    if sum((args.empty, args.cloud is not None, args.manifest is not None)) != 1:
        parser.error("Choose exactly one of --empty, --cloud, or a manifest")
    if args.empty:
        build_empty(args.output)
    elif args.cloud:
        build_single(args.cloud, args.output, args.poses, args.max_points, args.name,
                     args.initial_frame, args.source_start, args.source_step, args.credit)
    else:
        build_viewer(args.manifest, args.output, args.max_points)


if __name__ == "__main__":
    main()
