#!/usr/bin/env python3
"""
Lightweight MJPEG TCP streamer — runs on the G1 robot.
Uses pyrealsense2 for reliable Intel RealSense D435i capture,
falls back to OpenCV if pyrealsense2 isn't available.

Usage (on robot):
    python cam_stream_server.py [--port 9999] [--width 640] [--height 480] [--fps 15]
    python cam_stream_server.py --camera 2   # force OpenCV index (skip RealSense)
"""
import argparse
import socket
import struct
import time
import cv2
import numpy as np


class RealSenseCapture:
    """Capture RGB frames from Intel RealSense via pyrealsense2."""

    def __init__(self, width=640, height=480, fps=15):
        import pyrealsense2 as rs
        self.rs = rs
        # Hardware-reset the RealSense first (fixes stale USB state)
        ctx = rs.context()
        for dev in ctx.query_devices():
            print(f"[cam] Resetting {dev.get_info(rs.camera_info.name)}...")
            dev.hardware_reset()
        import time; time.sleep(3)
        self.pipeline = rs.pipeline()
        config = rs.config()
        config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        self.pipeline.start(config)
        for _ in range(10):
            self.pipeline.wait_for_frames(timeout_ms=5000)
        print(f"[cam] RealSense pipeline started ({width}x{height} @ {fps}fps)")

    def read(self):
        frames = self.pipeline.wait_for_frames(timeout_ms=2000)
        color_frame = frames.get_color_frame()
        if not color_frame:
            return False, None
        return True, np.asanyarray(color_frame.get_data())

    def release(self):
        self.pipeline.stop()


class OpenCVCapture:
    """Capture frames via OpenCV VideoCapture."""

    def __init__(self, index, width=640, height=480, fps=15):
        self.cap = cv2.VideoCapture(index)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open /dev/video{index}")
        for _ in range(5):
            self.cap.read()
        print(f"[cam] OpenCV capture on /dev/video{index} ({width}x{height} @ {fps}fps)")

    def read(self):
        return self.cap.read()

    def release(self):
        self.cap.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=-1,
                    help="OpenCV camera index (-1 = auto RealSense)")
    ap.add_argument("--port", type=int, default=9999)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps", type=int, default=15)
    args = ap.parse_args()

    cap = None
    if args.camera < 0:
        try:
            cap = RealSenseCapture(args.width, args.height, args.fps)
        except Exception as e:
            print(f"[cam] RealSense failed ({e}), trying OpenCV fallback...")
    if cap is None:
        idx = args.camera if args.camera >= 0 else 0
        cap = OpenCVCapture(idx, args.width, args.height, args.fps)

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("0.0.0.0", args.port))
    srv.listen(1)
    print(f"[cam_stream] Serving on port {args.port}")

    while True:
        print("[cam_stream] Waiting for viewer to connect...")
        conn, addr = srv.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        print(f"[cam_stream] Viewer connected from {addr}")
        try:
            interval = 1.0 / args.fps
            while True:
                t0 = time.monotonic()
                ret, frame = cap.read()
                if not ret:
                    continue
                ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if not ok:
                    continue
                data = buf.tobytes()
                # Send: 4-byte length prefix + JPEG payload
                conn.sendall(struct.pack(">I", len(data)) + data)
                elapsed = time.monotonic() - t0
                if elapsed < interval:
                    time.sleep(interval - elapsed)
        except (BrokenPipeError, ConnectionResetError, OSError):
            print(f"[cam_stream] Viewer disconnected, waiting for new connection...")
        except KeyboardInterrupt:
            break
        finally:
            conn.close()

    cap.release()
    srv.close()


if __name__ == "__main__":
    main()
