# G1 YOLO Vision

Real-time YOLO computer vision for the **Unitree G1 humanoid robot**.  
Stream the robot's Intel RealSense D435i camera to a GPU workstation and run 8 different Ultralytics YOLOv8 visualization modes — detection, segmentation, pose estimation, object tracking, heatmaps, counting, speed estimation, and a combined multi-view grid.

Designed to work alongside the [unitree-g1-autonomous](https://github.com/your-org/unitree-g1-autonomous) Gemini-powered autonomous navigation project.

---

## Architecture

```
┌───────────────────────┐         TCP/9999         ┌───────────────────────────┐
│   Unitree G1 Robot    │ ────── MJPEG stream ───▶ │   GPU Workstation         │
│   (aarch64 / ARM64)   │                          │   (x86_64, NVIDIA GPU)    │
│                       │                          │                           │
│  cam_stream_server.py │                          │  yolo_launcher.py         │
│  - RealSense D435i    │                          │  - YOLOv8 inference       │
│  - pyrealsense2       │                          │  - 8 visualization modes  │
│  - OpenCV fallback    │                          │  - OpenCV display         │
└───────────────────────┘                          └───────────────────────────┘
```

The robot runs a lightweight MJPEG TCP streamer (`cam_stream_server.py`). The workstation connects, receives frames, runs YOLO inference on a GPU, and displays annotated results in real time.

---

## Visualization Modes

| # | Mode | Description |
|---|------|-------------|
| 1 | **detect** | Bounding-box object detection (YOLOv8n) |
| 2 | **segment** | Instance segmentation with pixel masks (YOLOv8n-seg) |
| 3 | **pose** | Human skeleton / pose estimation (YOLOv8n-pose) |
| 4 | **track** | Object tracking with persistent IDs across frames (ByteTrack) |
| 5 | **heatmap** | Accumulated detection heatmap overlay |
| 6 | **count** | Object counting — counts per class crossing a region |
| 7 | **speed** | Speed estimation of moving objects |
| 8 | **multi** | 2×2 grid: detection + segmentation + pose + raw feed |

---

## Prerequisites

### Hardware
- **Robot**: Unitree G1 with Intel RealSense D435i camera
- **Workstation**: Linux PC with NVIDIA GPU (tested on RTX 5070, works with any CUDA GPU)
- **Network**: Both on the same LAN (robot default IP: `192.168.30.70`)

### Software
- Python 3.10+
- Robot: `pyrealsense2`, `opencv-python`, `numpy`
- Workstation: `ultralytics`, `opencv-python`, `numpy`, `torch` (CUDA)

---

## Installation

### 1. Workstation Setup (GPU machine)

```bash
# Clone this repo
git clone https://github.com/your-org/g1-yolo-vision.git
cd g1-yolo-vision

# Create conda environment
conda create -n g1-yolo python=3.11 -y
conda activate g1-yolo

# Install dependencies
pip install -r requirements-workstation.txt

# Verify ultralytics installed
python -c "from ultralytics import YOLO; print('OK')"

# YOLO models download automatically on first run (yolov8n.pt, yolov8n-seg.pt, yolov8n-pose.pt)
```

### 2. Robot Setup (Unitree G1)

SSH into the robot and set up the streamer:

```bash
ssh unitree@192.168.30.70
# password: 123

# Create project directory
mkdir -p ~/VLA/g1-yolo-vision/robot

# Copy the streamer (from workstation)
# Run this on the WORKSTATION:
scp robot/cam_stream_server.py unitree@192.168.30.70:~/VLA/g1-yolo-vision/robot/

# On the ROBOT — install dependencies
pip install opencv-python numpy pyrealsense2
```

> **Note**: If `pyrealsense2` doesn't install via pip on aarch64, the streamer automatically falls back to OpenCV `VideoCapture`. You may need to specify `--camera <index>` in that case.

---

## Usage

### Step 1: Start the Camera Streamer on the Robot

```bash
# SSH into robot
ssh unitree@192.168.30.70

# Start streamer (auto-detects RealSense)
python ~/VLA/g1-yolo-vision/robot/cam_stream_server.py

# Or with options:
python cam_stream_server.py --port 9999 --width 640 --height 480 --fps 15

# Force a specific OpenCV camera index (skip RealSense auto-detect):
python cam_stream_server.py --camera 2
```

The streamer will print `Serving on port 9999` and wait for a viewer to connect.

### Step 2: Launch a Viewer on the Workstation

**Interactive menu:**
```bash
conda activate g1-yolo
cd workstation
python yolo_launcher.py
```

Shows a menu:
```
╔══════════════════════════════════════════╗
║      G1 YOLO Viewer — Select Mode        ║
╠══════════════════════════════════════════╣
║  1. detect     — Bounding-box detection  ║
║  2. segment    — Instance segmentation   ║
║  3. pose       — Skeleton / pose         ║
║  4. track      — Object tracking (IDs)   ║
║  5. heatmap    — Detection heatmap       ║
║  6. count      — Object counting         ║
║  7. speed      — Speed estimation        ║
║  8. multi      — 2×2 grid                ║
║  q. Quit                                 ║
╚══════════════════════════════════════════╝
```

**Direct launch (skip menu):**
```bash
python yolo_launcher.py --mode detect
python yolo_launcher.py --mode track
python yolo_launcher.py --mode heatmap
python yolo_launcher.py --mode multi
```

**Custom robot IP/port:**
```bash
python yolo_launcher.py --host 192.168.30.70 --port 9999 --mode detect
```

**Adjust confidence threshold:**
```bash
python yolo_launcher.py --mode detect --conf 0.5
```

Press **q** or **Esc** to quit any viewer window.

### Alternative Viewers

For simpler single-purpose viewers:

```bash
# Single detection window
python yolo_viewer.py --host 192.168.30.70

# 2×2 multi-view grid with optional depth estimation
python yolo_multi_viewer.py --host 192.168.30.70
python yolo_multi_viewer.py --no-depth   # skip MiDaS depth model (saves VRAM)
```

---

## Integration with unitree-g1-autonomous

This project is designed to run **alongside** the [unitree-g1-autonomous](https://github.com/your-org/unitree-g1-autonomous) Gemini-powered navigation system. While the robot autonomously navigates using Gemini vision, you can monitor what it sees with YOLO analysis on your workstation.

### Combined Workflow

```bash
# ── Terminal 1 (Robot): Start camera streamer ──
ssh unitree@192.168.30.70
python ~/VLA/g1-yolo-vision/robot/cam_stream_server.py

# ── Terminal 2 (Robot): Start autonomous navigation ──
ssh unitree@192.168.30.70
cd ~/VLA/unitree-g1-autonomous
UNITREE_NET_IFACE=eth0 python g1_startup.py          # stand up
UNITREE_NET_IFACE=eth0 python autonomous_mode.py --task anomaly_detect

# ── Terminal 3 (Workstation): YOLO monitoring ──
conda activate g1-yolo
cd ~/VLA/g1-yolo-vision/workstation
python yolo_launcher.py --mode track
```

### Available Autonomous Tasks

These tasks are defined in unitree-g1-autonomous's `config.py` and use Gemini vision for navigation:

| Task | Description |
|------|-------------|
| `anomaly_detect` | Patrol and walk toward unusual/out-of-place objects |
| `orange_chair` | Navigate to an orange chair and stop |
| `explore` | Open-space exploration |
| `corridor` | Walk down a hallway |
| `obstacle_gap` | Walk through a gap between obstacles |
| `obstacle_avoid` | Navigate around an obstacle |
| `follow_blue_shirt` | Follow a person wearing a blue shirt |
| `goal_reach` | Walk toward a visible target object |

### Camera Sharing Note

Both `cam_stream_server.py` and `autonomous_mode.py` need camera access. Two approaches:

1. **Separate cameras** (recommended): If the robot has multiple cameras, use different indices for each.
2. **Stream-based**: Modify `camera_module.py` in unitree-g1-autonomous to read from the MJPEG stream instead of opening the camera directly. This lets both tools share one camera.

---

## File Structure

```
g1-yolo-vision/
├── README.md                          # This file
├── requirements-workstation.txt       # Workstation pip dependencies
├── requirements-robot.txt             # Robot pip dependencies
├── robot/
│   └── cam_stream_server.py           # MJPEG TCP streamer (runs on G1)
├── workstation/
│   ├── yolo_launcher.py               # Main launcher with 8 modes
│   ├── yolo_viewer.py                 # Simple single-detection viewer
│   └── yolo_multi_viewer.py           # 2×2 multi-view grid
└── docs/
    └── images/                        # Screenshots (optional)
```

---

## Troubleshooting

### "Cannot connect to robot streamer"
- Verify the robot is reachable: `ping 192.168.30.70`
- Verify `cam_stream_server.py` is running on the robot: `ssh unitree@192.168.30.70 "pgrep -a cam_stream"`
- Check firewall isn't blocking port 9999

### Camera not found on robot
- List video devices: `ls /dev/video*`
- All devices may be Intel RealSense sub-devices. Try different indices: `--camera 0`, `--camera 2`, `--camera 4`
- Best approach: let pyrealsense2 auto-detect (omit `--camera` flag)
- Check RealSense: `python -c "import pyrealsense2; print('OK')"`

### Viewer shows "Connection lost" immediately
- Camera device may have re-enumerated. Restart `cam_stream_server.py` on the robot
- Check robot-side output for capture errors

### Low FPS on workstation
- Use a lighter model: all viewers use `yolov8n` (nano) by default
- For `yolo_multi_viewer.py`, use `--no-depth` to skip the MiDaS depth model
- Reduce resolution on robot: `cam_stream_server.py --width 320 --height 240`
- Check GPU is being used: `nvidia-smi`

### Robot IP is different
- All scripts default to `192.168.30.70`. Override with `--host <IP>`
- For the camera streamer, it binds to `0.0.0.0` so any interface works

---

## Network Protocol

The TCP stream uses a simple framing protocol:

```
[4 bytes: big-endian uint32 payload length][N bytes: JPEG image data]
[4 bytes: big-endian uint32 payload length][N bytes: JPEG image data]
...
```

This makes it easy to write custom viewers in any language. Connect to the robot's port 9999, read 4 bytes for the length, then read that many bytes for the JPEG frame.

---

## License

MIT
