import json
import math
import pathlib
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw, ImageFont


DEFAULT_URDF_PATH = pathlib.Path(__file__).resolve().parent / "urdf" / "piper_description.urdf"
ARM_JOINT_NAMES = tuple(f"joint{i}" for i in range(1, 7))
EE_LINK_NAME = "gripper_base"


def _rpy_matrix(rpy: np.ndarray) -> np.ndarray:
    roll, pitch, yaw = rpy
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=np.float64)
    return rz @ ry @ rx


def _axis_angle_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64)
    norm = np.linalg.norm(axis)
    if norm < 1e-12:
        return np.eye(3)
    x, y, z = axis / norm
    c = math.cos(angle)
    s = math.sin(angle)
    C = 1.0 - c
    return np.array(
        [
            [x * x * C + c, x * y * C - z * s, x * z * C + y * s],
            [y * x * C + z * s, y * y * C + c, y * z * C - x * s],
            [z * x * C - y * s, z * y * C + x * s, z * z * C + c],
        ],
        dtype=np.float64,
    )


def _make_transform(xyz: np.ndarray, rpy: np.ndarray) -> np.ndarray:
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = _rpy_matrix(rpy)
    transform[:3, 3] = xyz
    return transform


def _parse_vec(text: str | None, default: tuple[float, float, float]) -> np.ndarray:
    if not text:
        return np.asarray(default, dtype=np.float64)
    return np.asarray([float(part) for part in text.split()], dtype=np.float64)


class PiperFK:
    def __init__(self, urdf_path: str | pathlib.Path = DEFAULT_URDF_PATH, ee_link_name: str = EE_LINK_NAME):
        self.urdf_path = pathlib.Path(urdf_path)
        self.ee_link_name = ee_link_name
        self.joints = self._load_chain()

    def _load_chain(self) -> list[dict]:
        root = ET.parse(self.urdf_path).getroot()
        child_to_joint = {}
        for joint in root.findall("joint"):
            parent = joint.find("parent")
            child = joint.find("child")
            if parent is None or child is None:
                continue
            origin = joint.find("origin")
            axis = joint.find("axis")
            child_to_joint[child.attrib["link"]] = {
                "name": joint.attrib["name"],
                "type": joint.attrib.get("type", "fixed"),
                "parent": parent.attrib["link"],
                "child": child.attrib["link"],
                "xyz": _parse_vec(origin.attrib.get("xyz") if origin is not None else None, (0.0, 0.0, 0.0)),
                "rpy": _parse_vec(origin.attrib.get("rpy") if origin is not None else None, (0.0, 0.0, 0.0)),
                "axis": _parse_vec(axis.attrib.get("xyz") if axis is not None else None, (0.0, 0.0, 1.0)),
            }

        chain = []
        link = self.ee_link_name
        while link in child_to_joint:
            joint = child_to_joint[link]
            chain.append(joint)
            link = joint["parent"]
        chain.reverse()

        joint_names = {joint["name"] for joint in chain}
        missing = [name for name in ARM_JOINT_NAMES if name not in joint_names]
        if missing:
            raise ValueError(f"URDF chain to {self.ee_link_name} is missing arm joints: {missing}")
        return chain

    @staticmethod
    def raw_to_radians(raw_joints: np.ndarray) -> np.ndarray:
        """Convert roban/piper logged arm joints from millidegrees to radians."""
        return np.deg2rad(np.asarray(raw_joints, dtype=np.float64)[:6] / 1000.0)

    def fk(self, raw_or_rad_joints: np.ndarray, *, input_unit: str = "raw") -> np.ndarray:
        if input_unit == "raw":
            q = self.raw_to_radians(raw_or_rad_joints)
        elif input_unit == "rad":
            q = np.asarray(raw_or_rad_joints, dtype=np.float64)[:6]
        else:
            raise ValueError(f"Unsupported input_unit: {input_unit}")

        q_by_name = dict(zip(ARM_JOINT_NAMES, q))
        transform = np.eye(4, dtype=np.float64)
        for joint in self.joints:
            transform = transform @ _make_transform(joint["xyz"], joint["rpy"])
            if joint["type"] in {"revolute", "continuous"}:
                angle = q_by_name.get(joint["name"], 0.0)
                joint_rotation = np.eye(4, dtype=np.float64)
                joint_rotation[:3, :3] = _axis_angle_matrix(joint["axis"], angle)
                transform = transform @ joint_rotation
        return transform

    def positions(self, actions: np.ndarray, *, input_unit: str = "raw") -> np.ndarray:
        actions = np.asarray(actions)
        positions = np.full((len(actions), 3), np.nan, dtype=np.float64)
        for index, action in enumerate(actions):
            if np.any(~np.isfinite(action[:6])):
                continue
            positions[index] = self.fk(action[:6], input_unit=input_unit)[:3, 3]
        return positions


def actions_to_ee_positions(actions: np.ndarray, urdf_path: str | pathlib.Path = DEFAULT_URDF_PATH) -> np.ndarray:
    return PiperFK(urdf_path).positions(actions, input_unit="raw")


def _project_points(points: np.ndarray) -> np.ndarray:
    yaw = math.radians(-45.0)
    pitch = math.radians(24.0)
    rz = np.array(
        [[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]],
        dtype=np.float64,
    )
    rx = np.array(
        [[1, 0, 0], [0, math.cos(pitch), -math.sin(pitch)], [0, math.sin(pitch), math.cos(pitch)]],
        dtype=np.float64,
    )
    return points @ (rx @ rz).T


def _draw_polyline(draw: ImageDraw.ImageDraw, points: list[tuple[int, int] | None], fill: tuple[int, int, int]) -> None:
    segment = []
    for point in points + [None]:
        if point is None:
            if len(segment) >= 2:
                draw.line(segment, fill=fill, width=3)
            segment = []
        else:
            segment.append(point)


def plot_ee_trajectory_3d(
    pred_positions: np.ndarray,
    gt_positions: np.ndarray,
    save_path: str | pathlib.Path,
    title: str = "End-Effector 3D Trajectory",
) -> None:
    pred_positions = np.asarray(pred_positions, dtype=np.float64)
    gt_positions = np.asarray(gt_positions, dtype=np.float64)
    all_points = np.concatenate([pred_positions, gt_positions], axis=0)
    finite_mask = np.all(np.isfinite(all_points), axis=1)
    if not np.any(finite_mask):
        raise ValueError("No finite end-effector positions to plot.")

    projected = _project_points(all_points)
    finite_projected = projected[finite_mask]
    min_xy = np.min(finite_projected[:, :2], axis=0)
    max_xy = np.max(finite_projected[:, :2], axis=0)
    span_xy = np.maximum(max_xy - min_xy, 1e-6)

    width, height, margin = 1000, 760, 80
    scale = min((width - 2 * margin) / span_xy[0], (height - 2 * margin) / span_xy[1])

    def to_canvas(points: np.ndarray) -> list[tuple[int, int] | None]:
        projected_points = _project_points(points)
        canvas_points = []
        for point in projected_points:
            if np.any(~np.isfinite(point)):
                canvas_points.append(None)
                continue
            x = margin + (point[0] - min_xy[0]) * scale
            y = height - margin - (point[1] - min_xy[1]) * scale
            canvas_points.append((int(x), int(y)))
        return canvas_points

    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()

    draw.rectangle((margin, margin, width - margin, height - margin), outline=(210, 210, 210), width=1)
    for i in range(1, 4):
        x = margin + i * (width - 2 * margin) // 4
        y = margin + i * (height - 2 * margin) // 4
        draw.line([(x, margin), (x, height - margin)], fill=(235, 235, 235), width=1)
        draw.line([(margin, y), (width - margin, y)], fill=(235, 235, 235), width=1)

    _draw_polyline(draw, to_canvas(gt_positions), (255, 127, 14))
    _draw_polyline(draw, to_canvas(pred_positions), (31, 119, 180))

    title_w = draw.textlength(title, font=font)
    draw.text(((width - title_w) // 2, 28), title, fill=(20, 20, 20), font=font)
    draw.text((margin, height - 48), "Projection of XYZ end-effector path", fill=(80, 80, 80), font=font)
    draw.line([(width - 250, 42), (width - 190, 42)], fill=(31, 119, 180), width=3)
    draw.text((width - 178, 35), "Prediction", fill=(35, 35, 35), font=font)
    draw.line([(width - 250, 68), (width - 190, 68)], fill=(255, 127, 14), width=3)
    draw.text((width - 178, 61), "Ground truth", fill=(35, 35, 35), font=font)

    save_path = pathlib.Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(save_path)



def _json_positions(points: np.ndarray) -> str:
    cleaned = []
    for point in np.asarray(points, dtype=np.float64):
        if np.any(~np.isfinite(point)):
            cleaned.append(None)
        else:
            cleaned.append([float(point[0]), float(point[1]), float(point[2])])
    return json.dumps(cleaned)



def save_interactive_ee_trajectory_html(
    pred_positions: np.ndarray,
    gt_positions: np.ndarray,
    save_path: str | pathlib.Path,
    title: str = "End-Effector 3D Trajectory",
) -> None:
    pred_positions = np.asarray(pred_positions, dtype=np.float64)
    gt_positions = np.asarray(gt_positions, dtype=np.float64)
    all_points = np.concatenate([pred_positions, gt_positions], axis=0)
    finite_mask = np.all(np.isfinite(all_points), axis=1)
    if not np.any(finite_mask):
        raise ValueError("No finite end-effector positions to plot.")

    finite_points = all_points[finite_mask]
    center = np.mean(finite_points, axis=0)
    span = float(np.max(np.ptp(finite_points, axis=0)))
    if not np.isfinite(span) or span < 1e-9:
        span = 1.0

    template = """<!doctype html>
<html>
<head>
<meta charset=\"utf-8\">
<title>__TITLE__</title>
<style>
  body { margin: 0; background: #f7f7f7; color: #222; font-family: Arial, sans-serif; }
  .wrap { width: 1180px; max-width: calc(100vw - 32px); margin: 22px auto; }
  h2 { margin: 0 0 12px; font-size: 22px; font-weight: 600; }
  .toolbar { display: flex; align-items: center; gap: 12px; margin: 0 0 10px; }
  button, select { height: 32px; border: 1px solid #aaa; background: white; border-radius: 4px; padding: 0 10px; font-size: 14px; }
  input[type=range] { flex: 1; min-width: 240px; }
  .readout { min-width: 150px; font-size: 14px; color: #333; }
  canvas { width: 100%; height: 760px; background: #fff; border: 1px solid #bbb; display: block; }
  .hint { margin-top: 8px; font-size: 13px; color: #666; }
</style>
</head>
<body>
<div class=\"wrap\">
  <h2>__TITLE__</h2>
  <div class=\"toolbar\">
    <button id=\"playPause\">Pause</button>
    <input id=\"timeline\" type=\"range\" min=\"0\" max=\"0\" value=\"0\" step=\"1\">
    <span id=\"readout\" class=\"readout\">timestep 0 / 0</span>
    <select id=\"speed\">
      <option value=\"15\">15 fps</option>
      <option value=\"30\" selected>30 fps</option>
      <option value=\"60\">60 fps</option>
      <option value=\"120\">120 fps</option>
    </select>
  </div>
  <canvas id=\"plot\" width=\"1180\" height=\"760\"></canvas>
  <div class=\"hint\">The trajectory is drawn timestep by timestep. Drag to rotate, mouse wheel to zoom, double click to reset view.</div>
</div>
<script>
const pred = __PRED__;
const gt = __GT__;
const center = __CENTER__;
const baseSpan = __SPAN__;
const totalFrames = Math.max(pred.length, gt.length);
const canvas = document.getElementById('plot');
const ctx = canvas.getContext('2d');
const playPause = document.getElementById('playPause');
const timeline = document.getElementById('timeline');
const readout = document.getElementById('readout');
const speed = document.getElementById('speed');
let yaw = -0.78;
let pitch = 0.42;
let zoom = 1.0;
let dragging = false;
let lastX = 0;
let lastY = 0;
let currentStep = 0;
let playing = true;
let lastAdvance = 0;

timeline.max = Math.max(0, totalFrames - 1);

function rotate(p) {
  const x0 = p[0] - center[0], y0 = p[1] - center[1], z0 = p[2] - center[2];
  const cy = Math.cos(yaw), sy = Math.sin(yaw);
  const cp = Math.cos(pitch), sp = Math.sin(pitch);
  const x1 = cy * x0 - sy * y0;
  const y1 = sy * x0 + cy * y0;
  const z1 = z0;
  const y2 = cp * y1 - sp * z1;
  const z2 = sp * y1 + cp * z1;
  return [x1, y2, z2];
}

function project(p) {
  const r = rotate(p);
  const scale = Math.min(canvas.width, canvas.height) * 0.62 * zoom / baseSpan;
  return [canvas.width / 2 + r[0] * scale, canvas.height / 2 - r[1] * scale, r[2]];
}

function visiblePrefix(points) {
  return points.slice(0, Math.min(currentStep + 1, points.length));
}

function drawSegmentedLine(points, color, dashed=false) {
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = 2.5;
  if (dashed) ctx.setLineDash([10, 7]);
  ctx.beginPath();
  let active = false;
  for (const p of points) {
    if (p === null) { active = false; continue; }
    const q = project(p);
    if (!active) { ctx.moveTo(q[0], q[1]); active = true; }
    else { ctx.lineTo(q[0], q[1]); }
  }
  ctx.stroke();
  ctx.restore();
}

function latestFinite(points) {
  const upto = Math.min(currentStep, points.length - 1);
  for (let i = upto; i >= 0; i--) {
    if (points[i] !== null) return points[i];
  }
  return null;
}

function drawMarker(point, color) {
  if (point === null) return;
  const q = project(point);
  ctx.save();
  ctx.fillStyle = color;
  ctx.strokeStyle = 'white';
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.arc(q[0], q[1], 5, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();
  ctx.restore();
}

function drawAxes() {
  const axisLen = baseSpan * 0.34;
  const origin = center;
  const axes = [
    [[origin[0], origin[1], origin[2]], [origin[0] + axisLen, origin[1], origin[2]], '#d62728', 'X'],
    [[origin[0], origin[1], origin[2]], [origin[0], origin[1] + axisLen, origin[2]], '#2ca02c', 'Y'],
    [[origin[0], origin[1], origin[2]], [origin[0], origin[1], origin[2] + axisLen], '#9467bd', 'Z'],
  ];
  ctx.lineWidth = 2;
  ctx.font = '14px Arial';
  for (const [a, b, color, label] of axes) {
    const pa = project(a), pb = project(b);
    ctx.strokeStyle = color;
    ctx.beginPath(); ctx.moveTo(pa[0], pa[1]); ctx.lineTo(pb[0], pb[1]); ctx.stroke();
    ctx.fillStyle = color; ctx.fillText(label, pb[0] + 5, pb[1] - 5);
  }
}

function drawGrid() {
  ctx.save();
  ctx.strokeStyle = '#e8e8e8';
  ctx.lineWidth = 1;
  const n = 8;
  const half = baseSpan * 0.55;
  for (let i = -n; i <= n; i++) {
    const a = project([center[0] - half, center[1] + i * half / n, center[2]]);
    const b = project([center[0] + half, center[1] + i * half / n, center[2]]);
    const c = project([center[0] + i * half / n, center[1] - half, center[2]]);
    const d = project([center[0] + i * half / n, center[1] + half, center[2]]);
    ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(c[0], c[1]); ctx.lineTo(d[0], d[1]); ctx.stroke();
  }
  ctx.restore();
}

function drawLegend() {
  const x = canvas.width - 245, y = 34;
  ctx.font = '15px Arial';
  ctx.strokeStyle = '#1f77b4'; ctx.lineWidth = 3; ctx.setLineDash([10, 7]);
  ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(x + 54, y); ctx.stroke(); ctx.setLineDash([]);
  ctx.fillStyle = '#222'; ctx.fillText('Prediction', x + 66, y + 5);
  ctx.strokeStyle = '#ff7f0e';
  ctx.beginPath(); ctx.moveTo(x, y + 28); ctx.lineTo(x + 54, y + 28); ctx.stroke();
  ctx.fillText('Ground truth', x + 66, y + 33);
  ctx.fillStyle = '#666';
  ctx.fillText(`t=${currentStep}`, x, y + 64);
}

function updateControls() {
  timeline.value = currentStep;
  readout.textContent = `timestep ${currentStep} / ${Math.max(0, totalFrames - 1)}`;
  playPause.textContent = playing ? 'Pause' : 'Play';
}

function render() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  drawGrid();
  drawAxes();
  drawSegmentedLine(visiblePrefix(gt), '#ff7f0e', false);
  drawSegmentedLine(visiblePrefix(pred), '#1f77b4', true);
  drawMarker(latestFinite(gt), '#ff7f0e');
  drawMarker(latestFinite(pred), '#1f77b4');
  drawLegend();
  updateControls();
}

function animate(ts) {
  const fps = Number(speed.value);
  if (playing && totalFrames > 0 && ts - lastAdvance >= 1000 / fps) {
    currentStep += 1;
    if (currentStep >= totalFrames) currentStep = 0;
    lastAdvance = ts;
    render();
  }
  requestAnimationFrame(animate);
}

playPause.addEventListener('click', () => { playing = !playing; updateControls(); });
timeline.addEventListener('input', e => { currentStep = Number(e.target.value); playing = false; render(); });
canvas.addEventListener('mousedown', e => { dragging = true; lastX = e.clientX; lastY = e.clientY; });
window.addEventListener('mouseup', () => { dragging = false; });
window.addEventListener('mousemove', e => {
  if (!dragging) return;
  yaw += (e.clientX - lastX) * 0.008;
  pitch += (e.clientY - lastY) * 0.008;
  pitch = Math.max(-1.45, Math.min(1.45, pitch));
  lastX = e.clientX; lastY = e.clientY;
  render();
});
canvas.addEventListener('wheel', e => {
  e.preventDefault();
  zoom *= Math.exp(-e.deltaY * 0.001);
  zoom = Math.max(0.2, Math.min(8.0, zoom));
  render();
}, { passive: false });
canvas.addEventListener('dblclick', () => { yaw = -0.78; pitch = 0.42; zoom = 1.0; render(); });
render();
requestAnimationFrame(animate);
</script>
</body>
</html>
"""
    html = (
        template.replace("__TITLE__", title)
        .replace("__PRED__", _json_positions(pred_positions))
        .replace("__GT__", _json_positions(gt_positions))
        .replace("__CENTER__", json.dumps([float(v) for v in center]))
        .replace("__SPAN__", repr(span))
    )
    save_path = pathlib.Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(html)
