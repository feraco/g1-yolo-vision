#!/usr/bin/env python3
"""
YOLO Live Viewer — runs on the workstation.
Connects to the G1 robot's cam_stream_server, receives frames,
runs YOLOv8 detection, and displays an annotated live window.

Usage (on workstation):
    python yolo_viewer.py [--host 192.168.30.70] [--port 9999] [--model yolov8n.pt]

Press 'q' to quit.
"""
import argparse
import socket
import struct
import sys
import numpy as np
import cv2
from ultralytics import YOLO


def recv_exact(sock: socket.socket, n: int) -> bytes:
    """Receive exactly n bytes from socket."""
    chunks = []
    remaining = n
    while remaining > 0:
        chunk = sock.recv(min(remaining, 65536))
        if not chunk:
            raise ConnectionError("Connection closed")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="192.168.30.70",
                    help="Robot IP running cam_stream_server")
    ap.add_argument("--port", type=int, default=9999)
    ap.add_argument("--model", default="yolov8n.pt",
                    help="YOLO model (downloads automatically if needed)")
    ap.add_argument("--conf", type=float, default=0.35,
                    help="Detection confidence threshold")
    args = ap.parse_args()

    print(f"[yolo_viewer] Loading YOLO model '{args.model}'...")
    model = YOLO(args.model)

    print(f"[yolo_viewer] Connecting to {args.host}:{args.port}...")
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(10)
    try:
        sock.connect((args.host, args.port))
    except (ConnectionRefusedError, TimeoutError) as e:
        print(f"[ERROR] Cannot connect to robot streamer: {e}")
        print("  Make sure cam_stream_server.py is running on the robot first.")
        sys.exit(1)
    sock.settimeout(5)
    print("[yolo_viewer] Connected! Streaming with YOLO detection. Press 'q' to quit.")

    cv2.namedWindow("G1 Camera — YOLO", cv2.WINDOW_NORMAL)

    try:
        while True:
            # Read 4-byte length header
            header = recv_exact(sock, 4)
            length = struct.unpack(">I", header)[0]
            if length > 5_000_000:  # sanity check: >5MB is bogus
                print("[WARN] Oversized frame, reconnecting...")
                break
            # Read JPEG payload
            jpg_data = recv_exact(sock, length)
            # Decode
            frame = cv2.imdecode(
                np.frombuffer(jpg_data, dtype=np.uint8), cv2.IMREAD_COLOR
            )
            if frame is None:
                continue

            # Run YOLO
            results = model(frame, conf=args.conf, verbose=False)
            annotated = results[0].plot()

            # Show
            cv2.imshow("G1 Camera — YOLO", annotated)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                break
    except (ConnectionError, TimeoutError):
        print("[yolo_viewer] Connection lost.")
    except KeyboardInterrupt:
        pass
    finally:
        sock.close()
        cv2.destroyAllWindows()
        print("[yolo_viewer] Done.")


if __name__ == "__main__":
    main()
