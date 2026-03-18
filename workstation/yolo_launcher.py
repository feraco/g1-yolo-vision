#!/usr/bin/env python3
"""
YOLO Viewer Launcher — pick a visualization mode from a menu or CLI flag.
Connects to the G1 robot's cam_stream_server and opens one window.

Modes:
  1. detect     — Bounding-box detection
  2. segment    — Instance segmentation masks
  3. pose       — Skeleton / pose estimation
  4. track      — Object tracking with persistent IDs
  5. heatmap    — Detection heatmap overlay
  6. count      — Object counting per class
  7. speed      — Speed estimation of moving objects
  8. multi      — 2×2 grid (detect + segment + pose + raw)

Usage:
    python yolo_launcher.py                         # interactive menu
    python yolo_launcher.py --mode track            # direct launch
    python yolo_launcher.py --mode heatmap --host 192.168.30.70

Press 'q' or Esc to quit any window.
"""
import argparse
import socket
import struct
import sys
import time
import numpy as np
import cv2
from ultralytics import YOLO
from ultralytics.solutions import Heatmap, ObjectCounter, SpeedEstimator

# ── Networking ──────────────────────────────────────────────────────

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


def connect(host: str, port: int) -> socket.socket:
    print(f"[launcher] Connecting to {host}:{port} ...")
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(10)
    try:
        sock.connect((host, port))
    except (ConnectionRefusedError, TimeoutError, OSError) as e:
        print(f"[ERROR] Cannot connect: {e}")
        print("  Make sure cam_stream_server.py is running on the robot.")
        sys.exit(1)
    sock.settimeout(5)
    print("[launcher] Connected!")
    return sock


def next_frame(sock: socket.socket):
    header = recv_exact(sock, 4)
    length = struct.unpack(">I", header)[0]
    if length > 5_000_000:
        raise ConnectionError("Oversized frame")
    jpg = recv_exact(sock, length)
    frame = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
    return frame


# ── Helpers ─────────────────────────────────────────────────────────

def add_label(img, text):
    cv2.rectangle(img, (0, 0), (len(text) * 11 + 10, 28), (0, 0, 0), -1)
    cv2.putText(img, text, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (255, 255, 255), 2)


def fps_overlay(img, fps):
    cv2.putText(img, f"FPS: {fps:.1f}", (img.shape[1] - 150, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)


def should_quit():
    key = cv2.waitKey(1) & 0xFF
    return key == ord("q") or key == 27


# ── Mode runners ────────────────────────────────────────────────────

def run_detect(sock, conf):
    model = YOLO("yolov8n.pt")
    title = "G1 — Detection"
    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    while True:
        frame = next_frame(sock)
        if frame is None:
            continue
        res = model(frame, conf=conf, verbose=False)
        out = res[0].plot()
        add_label(out, "Detection")
        cv2.imshow(title, out)
        if should_quit():
            break


def run_segment(sock, conf):
    model = YOLO("yolov8n-seg.pt")
    title = "G1 — Segmentation"
    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    while True:
        frame = next_frame(sock)
        if frame is None:
            continue
        res = model(frame, conf=conf, verbose=False)
        out = res[0].plot()
        add_label(out, "Segmentation")
        cv2.imshow(title, out)
        if should_quit():
            break


def run_pose(sock, conf):
    model = YOLO("yolov8n-pose.pt")
    title = "G1 — Pose Estimation"
    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    while True:
        frame = next_frame(sock)
        if frame is None:
            continue
        res = model(frame, conf=conf, verbose=False)
        out = res[0].plot()
        add_label(out, "Pose Estimation")
        cv2.imshow(title, out)
        if should_quit():
            break


def run_track(sock, conf):
    model = YOLO("yolov8n.pt")
    title = "G1 — Object Tracking"
    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    while True:
        frame = next_frame(sock)
        if frame is None:
            continue
        res = model.track(frame, conf=conf, persist=True, verbose=False)
        out = res[0].plot()
        add_label(out, "Tracking (ByteTrack)")
        cv2.imshow(title, out)
        if should_quit():
            break


def run_heatmap(sock, conf):
    model = YOLO("yolov8n.pt")
    heatmap = Heatmap(model=model, colormap=cv2.COLORMAP_JET)
    title = "G1 — Heatmap"
    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    while True:
        frame = next_frame(sock)
        if frame is None:
            continue
        out = heatmap.generate_heatmap(frame)
        add_label(out, "Detection Heatmap")
        cv2.imshow(title, out)
        if should_quit():
            break


def run_count(sock, conf):
    model = YOLO("yolov8n.pt")
    # Count line across middle of frame (will adjust after first frame)
    h, w = 480, 640
    region = [(0, h // 2), (w, h // 2)]
    counter = ObjectCounter(model=model, region=region, show=False)
    title = "G1 — Object Counting"
    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    first = True
    while True:
        frame = next_frame(sock)
        if frame is None:
            continue
        if first:
            h, w = frame.shape[:2]
            region = [(0, h // 2), (w, h // 2)]
            counter = ObjectCounter(model=model, region=region, show=False)
            first = False
        out = counter.count(frame)
        add_label(out, "Object Counter")
        cv2.imshow(title, out)
        if should_quit():
            break


def run_speed(sock, conf):
    model = YOLO("yolov8n.pt")
    h, w = 480, 640
    region = [(0, h // 2 - 50), (w, h // 2 - 50),
              (w, h // 2 + 50), (0, h // 2 + 50)]
    estimator = SpeedEstimator(model=model, region=region, show=False)
    title = "G1 — Speed Estimation"
    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    first = True
    while True:
        frame = next_frame(sock)
        if frame is None:
            continue
        if first:
            h, w = frame.shape[:2]
            region = [(0, h // 2 - 50), (w, h // 2 - 50),
                      (w, h // 2 + 50), (0, h // 2 + 50)]
            estimator = SpeedEstimator(model=model, region=region, show=False)
            first = False
        out = estimator.estimate_speed(frame)
        add_label(out, "Speed Estimation")
        cv2.imshow(title, out)
        if should_quit():
            break


def run_multi(sock, conf):
    det = YOLO("yolov8n.pt")
    seg = YOLO("yolov8n-seg.pt")
    pose = YOLO("yolov8n-pose.pt")
    title = "G1 — Multi-View"
    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(title, 1280, 960)
    ft = time.monotonic()
    fc, fps = 0, 0.0
    while True:
        frame = next_frame(sock)
        if frame is None:
            continue
        p1 = det(frame, conf=conf, verbose=False)[0].plot()
        add_label(p1, "Detection")
        p2 = seg(frame, conf=conf, verbose=False)[0].plot()
        add_label(p2, "Segmentation")
        p3 = pose(frame, conf=conf, verbose=False)[0].plot()
        add_label(p3, "Pose")
        p4 = frame.copy()
        add_label(p4, "Raw Feed")
        grid = np.vstack([np.hstack([p1, p2]), np.hstack([p3, p4])])
        fc += 1
        if time.monotonic() - ft >= 1.0:
            fps = fc / (time.monotonic() - ft)
            fc = 0
            ft = time.monotonic()
        fps_overlay(grid, fps)
        cv2.imshow(title, grid)
        if should_quit():
            break


# ── Menu / CLI ──────────────────────────────────────────────────────

MODES = {
    "1": ("detect",  "Bounding-box detection",           run_detect),
    "2": ("segment", "Instance segmentation masks",      run_segment),
    "3": ("pose",    "Skeleton / pose estimation",       run_pose),
    "4": ("track",   "Object tracking (persistent IDs)", run_track),
    "5": ("heatmap", "Detection heatmap overlay",        run_heatmap),
    "6": ("count",   "Object counting per class",        run_count),
    "7": ("speed",   "Speed estimation",                 run_speed),
    "8": ("multi",   "2x2 grid (detect+seg+pose+raw)",  run_multi),
}

# Lookup by name too
NAME_TO_KEY = {v[0]: k for k, v in MODES.items()}


def show_menu():
    print("\n╔══════════════════════════════════════════╗")
    print("║      G1 YOLO Viewer — Select Mode        ║")
    print("╠══════════════════════════════════════════╣")
    for k, (name, desc, _) in MODES.items():
        print(f"║  {k}. {name:<10s} — {desc:<27s}║")
    print("║  q. Quit                                 ║")
    print("╚══════════════════════════════════════════╝")
    return input("Enter choice: ").strip()


def main():
    ap = argparse.ArgumentParser(description="G1 YOLO Viewer Launcher")
    ap.add_argument("--mode", choices=[v[0] for v in MODES.values()],
                    help="Launch directly into this mode (skip menu)")
    ap.add_argument("--host", default="192.168.30.70")
    ap.add_argument("--port", type=int, default=9999)
    ap.add_argument("--conf", type=float, default=0.35)
    args = ap.parse_args()

    # Resolve mode
    if args.mode:
        key = NAME_TO_KEY[args.mode]
    else:
        choice = show_menu()
        if choice.lower() == "q":
            return
        if choice in MODES:
            key = choice
        elif choice in NAME_TO_KEY:
            key = NAME_TO_KEY[choice]
        else:
            print(f"Invalid choice: {choice}")
            return

    name, desc, runner = MODES[key]
    print(f"\n[launcher] Starting: {name} — {desc}")

    sock = connect(args.host, args.port)
    try:
        runner(sock, args.conf)
    except (ConnectionError, TimeoutError):
        print("[launcher] Connection lost.")
    except KeyboardInterrupt:
        pass
    finally:
        sock.close()
        cv2.destroyAllWindows()
        print("[launcher] Done.")


if __name__ == "__main__":
    main()
