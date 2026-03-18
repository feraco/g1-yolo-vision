#!/usr/bin/env python3
"""
Multi-View YOLO Viewer — runs on the workstation.
Connects to the G1 robot's cam_stream_server and displays a 2x2 grid:

  ┌─────────────────┬─────────────────┐
  │  Detection       │  Segmentation   │
  │  (bounding boxes)│  (pixel masks)  │
  ├─────────────────┼─────────────────┤
  │  Pose Estimation │  Depth / Raw    │
  │  (skeleton)      │  (MiDaS mono)   │
  └─────────────────┴─────────────────┘

Usage:
    python yolo_multi_viewer.py [--host 192.168.30.70] [--port 9999]

Press 'q' or Esc to quit.
"""
import argparse
import socket
import struct
import sys
import time
import numpy as np
import cv2
from ultralytics import YOLO


def recv_exact(sock: socket.socket, n: int) -> bytes:
    chunks = []
    remaining = n
    while remaining > 0:
        chunk = sock.recv(min(remaining, 65536))
        if not chunk:
            raise ConnectionError("Connection closed")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def load_depth_model():
    """Try to load MiDaS small depth estimator via torch hub."""
    try:
        import torch
        model = torch.hub.load("intel-isl/MiDaS", "MiDaS_small", trust_repo=True)
        model.eval()
        if torch.cuda.is_available():
            model = model.cuda()
        transforms = torch.hub.load("intel-isl/MiDaS", "transforms", trust_repo=True)
        transform = transforms.small_transform
        return model, transform
    except Exception as e:
        print(f"[depth] MiDaS not available ({e}), depth panel will show raw feed")
        return None, None


def run_depth(frame, model, transform):
    """Run MiDaS depth estimation and return a colorized depth map."""
    import torch
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    input_batch = transform(img_rgb)
    if torch.cuda.is_available():
        input_batch = input_batch.cuda()
    with torch.no_grad():
        prediction = model(input_batch)
    prediction = torch.nn.functional.interpolate(
        prediction.unsqueeze(1),
        size=frame.shape[:2],
        mode="bicubic",
        align_corners=False,
    ).squeeze().cpu().numpy()
    # Normalize to 0-255
    depth_min, depth_max = prediction.min(), prediction.max()
    if depth_max - depth_min > 0:
        depth_norm = ((prediction - depth_min) / (depth_max - depth_min) * 255).astype(np.uint8)
    else:
        depth_norm = np.zeros_like(prediction, dtype=np.uint8)
    return cv2.applyColorMap(depth_norm, cv2.COLORMAP_INFERNO)


def add_label(img, text, bg_color=(0, 0, 0)):
    """Draw a label banner at top-left of image."""
    h, w = img.shape[:2]
    cv2.rectangle(img, (0, 0), (len(text) * 11 + 10, 28), bg_color, -1)
    cv2.putText(img, text, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="192.168.30.70")
    ap.add_argument("--port", type=int, default=9999)
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--no-depth", action="store_true",
                    help="Skip depth model (saves GPU memory)")
    args = ap.parse_args()

    # --- Load models ---
    print("[viewer] Loading YOLOv8 detection model...")
    det_model = YOLO("yolov8n.pt")
    print("[viewer] Loading YOLOv8 segmentation model...")
    seg_model = YOLO("yolov8n-seg.pt")
    print("[viewer] Loading YOLOv8 pose model...")
    pose_model = YOLO("yolov8n-pose.pt")

    depth_model, depth_transform = (None, None)
    if not args.no_depth:
        print("[viewer] Loading MiDaS depth model...")
        depth_model, depth_transform = load_depth_model()

    # --- Connect to robot streamer ---
    print(f"[viewer] Connecting to {args.host}:{args.port}...")
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(10)
    try:
        sock.connect((args.host, args.port))
    except (ConnectionRefusedError, TimeoutError) as e:
        print(f"[ERROR] Cannot connect: {e}")
        print("  Start cam_stream_server.py on the robot first.")
        sys.exit(1)
    sock.settimeout(5)
    print("[viewer] Connected! Showing 4-panel view. Press 'q' to quit.")

    cv2.namedWindow("G1 Multi-View YOLO", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("G1 Multi-View YOLO", 1280, 960)

    fps_t = time.monotonic()
    fps_count = 0
    fps_display = 0.0

    try:
        while True:
            # --- Receive frame ---
            header = recv_exact(sock, 4)
            length = struct.unpack(">I", header)[0]
            if length > 5_000_000:
                break
            jpg_data = recv_exact(sock, length)
            frame = cv2.imdecode(
                np.frombuffer(jpg_data, dtype=np.uint8), cv2.IMREAD_COLOR
            )
            if frame is None:
                continue

            h, w = frame.shape[:2]

            # --- Panel 1: Detection ---
            det_results = det_model(frame, conf=args.conf, verbose=False)
            panel_det = det_results[0].plot()
            add_label(panel_det, "Detection")

            # --- Panel 2: Segmentation ---
            seg_results = seg_model(frame, conf=args.conf, verbose=False)
            panel_seg = seg_results[0].plot()
            add_label(panel_seg, "Segmentation")

            # --- Panel 3: Pose Estimation ---
            pose_results = pose_model(frame, conf=args.conf, verbose=False)
            panel_pose = pose_results[0].plot()
            add_label(panel_pose, "Pose Estimation")

            # --- Panel 4: Depth or Raw ---
            if depth_model is not None:
                panel_depth = run_depth(frame, depth_model, depth_transform)
                add_label(panel_depth, "Depth (MiDaS)")
            else:
                panel_depth = frame.copy()
                add_label(panel_depth, "Raw Feed")

            # --- Compose 2x2 grid ---
            top_row = np.hstack([panel_det, panel_seg])
            bot_row = np.hstack([panel_pose, panel_depth])
            grid = np.vstack([top_row, bot_row])

            # FPS counter
            fps_count += 1
            if time.monotonic() - fps_t >= 1.0:
                fps_display = fps_count / (time.monotonic() - fps_t)
                fps_count = 0
                fps_t = time.monotonic()
            cv2.putText(grid, f"FPS: {fps_display:.1f}", (grid.shape[1] - 150, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            cv2.imshow("G1 Multi-View YOLO", grid)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                break

    except (ConnectionError, TimeoutError):
        print("[viewer] Connection lost.")
    except KeyboardInterrupt:
        pass
    finally:
        sock.close()
        cv2.destroyAllWindows()
        print("[viewer] Done.")


if __name__ == "__main__":
    main()
