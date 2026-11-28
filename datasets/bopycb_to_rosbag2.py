#!/usr/bin/env python3
"""Convert a BOP Benchmark YCB-Video (ycbv) sequence into a ROS 2 MCAP rosbag2.

Writes the following topics:
  - /camera/color/image_raw       (sensor_msgs/msg/Image, rgb8)
  - /camera/depth/image_rect_raw  (sensor_msgs/msg/Image, 16UC1, millimeters)
  - /camera/camera_info           (sensor_msgs/msg/CameraInfo)
  - /tf                           (tf2_msgs/msg/TFMessage: world -> camera_color_optical_frame)
  - /eval/ground_truth_poses      (async_perception_msgs/msg/SegmentedObject3D when installed,
                                   or geometry_msgs/msg/PoseArray fallback on Days 1-2)
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from builtin_interfaces.msg import Time as RosTime
from geometry_msgs.msg import Point, Pose, PoseArray, Quaternion, TransformStamped, Vector3
from rclpy.serialization import serialize_message
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Header
from tf2_msgs.msg import TFMessage

import rosbag2_py


# Official BOP YCB-Video object ID -> YCB object class name mapping.
YCBV_OBJECT_NAMES: dict[int, str] = {
    1: "002_master_chef_can",
    2: "003_cracker_box",
    3: "004_sugar_box",
    4: "005_tomato_soup_can",
    5: "006_mustard_bottle",
    6: "007_tuna_fish_can",
    7: "008_pudding_box",
    8: "009_gelatin_box",
    9: "010_potted_meat_can",
    10: "011_banana",
    11: "019_pitcher_base",
    12: "021_bleach_cleanser",
    13: "024_bowl",
    14: "025_mug",
    15: "035_power_drill",
    16: "036_wood_block",
    17: "037_scissors",
    18: "040_large_marker",
    19: "051_large_clamp",
    20: "052_extra_large_clamp",
    21: "061_foam_brick",
}


def make_topic_metadata(topic_id: int, name: str, msg_type: str) -> rosbag2_py.TopicMetadata:
    """Create rosbag2_py.TopicMetadata compatibly across ROS 2 Humble and Jazzy."""
    kwargs: dict[str, Any] = {
        "name": name,
        "type": msg_type,
        "serialization_format": "cdr",
    }
    try:
        sig = inspect.signature(rosbag2_py.TopicMetadata)
        if "id" in sig.parameters:
            kwargs["id"] = topic_id
    except (TypeError, ValueError):
        pass

    try:
        return rosbag2_py.TopicMetadata(**kwargs)
    except TypeError:
        # Fallback for pybind11 signatures without inspectable parameter names
        try:
            return rosbag2_py.TopicMetadata(
                id=topic_id,
                name=name,
                type=msg_type,
                serialization_format="cdr",
            )
        except TypeError:
            return rosbag2_py.TopicMetadata(
                name=name,
                type=msg_type,
                serialization_format="cdr",
            )


def ns_to_ros_time(stamp_ns: int) -> RosTime:
    sec, nanosec = divmod(int(stamp_ns), 1_000_000_000)
    return RosTime(sec=int(sec), nanosec=int(nanosec))


def find_frame_file(folder: Path, frame_idx: int, extensions: tuple[str, ...]) -> Path | None:
    for width in (6, 4, 1):
        stem = f"{frame_idx:0{width}d}" if width > 1 else str(frame_idx)
        for ext in extensions:
            candidate = folder / f"{stem}{ext}"
            if candidate.is_file():
                return candidate
    return None


def rotation_matrix_to_quaternion(rot_mat: np.ndarray) -> Quaternion:
    # Project onto SO(3) via SVD to guard against minor JSON floating-point drift.
    u, _, vt = np.linalg.svd(rot_mat)
    r_ortho = u @ vt
    if np.linalg.det(r_ortho) < 0:
        u[:, -1] *= -1.0
        r_ortho = u @ vt
    qx, qy, qz, qw = Rotation.from_matrix(r_ortho).as_quat()
    return Quaternion(x=float(qx), y=float(qy), z=float(qz), w=float(qw))


def build_rgb_msg(rgb_bgr: np.ndarray, header: Header) -> Image:
    rgb = np.ascontiguousarray(cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB))
    height, width, channels = rgb.shape
    if channels != 3:
        raise ValueError(f"Expected 3-channel RGB image, got shape {rgb.shape}")
    msg = Image()
    msg.header = header
    msg.height = int(height)
    msg.width = int(width)
    msg.encoding = "rgb8"
    msg.is_bigendian = 0
    msg.step = int(width * 3)
    msg.data = rgb.tobytes()
    return msg


def build_depth_msg(depth_raw: np.ndarray, depth_scale: float, header: Header) -> Image:
    if depth_raw.ndim != 2:
        raise ValueError(f"Expected single-channel depth image, got shape {depth_raw.shape}")
    # Convert BOP raw depth units into exact millimeters (16UC1).
    depth_mm = np.clip(
        np.rint(depth_raw.astype(np.float64) * float(depth_scale)),
        0.0,
        65535.0,
    ).astype(np.uint16)
    depth_mm = np.ascontiguousarray(depth_mm)
    height, width = depth_mm.shape
    msg = Image()
    msg.header = header
    msg.height = int(height)
    msg.width = int(width)
    msg.encoding = "16UC1"
    msg.is_bigendian = 0
    msg.step = int(width * 2)
    msg.data = depth_mm.tobytes()
    return msg


def build_camera_info_msg(
    cam_k: list[float], width: int, height: int, header: Header
) -> CameraInfo:
    if len(cam_k) != 9:
        raise ValueError(f"Expected 9-element cam_K, got {len(cam_k)}")
    fx, _, cx, _, fy, cy, _, _, _ = [float(v) for v in cam_k]
    msg = CameraInfo()
    msg.header = header
    msg.width = int(width)
    msg.height = int(height)
    msg.distortion_model = "plumb_bob"
    msg.d = [0.0, 0.0, 0.0, 0.0, 0.0]
    msg.k = [float(v) for v in cam_k]
    msg.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    msg.p = [fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0]
    return msg


def build_tf_msg(
    r_w_c: np.ndarray,
    t_w_c_m: np.ndarray,
    stamp: RosTime,
    world_frame: str,
    camera_frame: str,
) -> TFMessage:
    tf = TransformStamped()
    tf.header.stamp = stamp
    tf.header.frame_id = world_frame
    tf.child_frame_id = camera_frame
    tf.transform.translation.x = float(t_w_c_m[0])
    tf.transform.translation.y = float(t_w_c_m[1])
    tf.transform.translation.z = float(t_w_c_m[2])
    tf.transform.rotation = rotation_matrix_to_quaternion(r_w_c)
    return TFMessage(transforms=[tf])


def resolve_gt_mode(requested_mode: str) -> tuple[str, Any]:
    """Resolve /eval/ground_truth_poses message type (SegmentedObject3D vs PoseArray)."""
    segmented_cls = None
    try:
        from async_perception_msgs.msg import SegmentedObject3D  # type: ignore

        segmented_cls = SegmentedObject3D
    except ImportError:
        segmented_cls = None

    if requested_mode == "segmented_object3d":
        if segmented_cls is None:
            raise RuntimeError(
                "Requested --gt-msg-type=segmented_object3d, but async_perception_msgs "
                "is not installed/sourced in this ROS 2 environment."
            )
        return "segmented_object3d", segmented_cls

    if requested_mode == "pose_array":
        return "pose_array", PoseArray

    # auto mode
    if segmented_cls is not None:
        return "segmented_object3d", segmented_cls

    print(
        "INFO: async_perception_msgs is not installed yet; writing "
        "geometry_msgs/msg/PoseArray on /eval/ground_truth_poses "
        "(re-run with --gt-msg-type auto once async_perception_msgs is built).",
        file=sys.stderr,
    )
    return "pose_array", PoseArray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert a BOP YCB-Video sequence directory into a ROS 2 .mcap rosbag2."
    )
    parser.add_argument(
        "--scene-dir",
        type=Path,
        required=True,
        help="Path to BOP scene directory containing rgb/, depth/, scene_camera.json, scene_gt.json.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output rosbag2 directory path (an .mcap file will be written inside).",
    )
    parser.add_argument(
        "--models-info",
        type=Path,
        default=None,
        help="Optional path to BOP models_info.json for 3D bounding-box centers and extents.",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=30.0,
        help="Synthetic playback frame rate in Hz (default: 30.0).",
    )
    parser.add_argument(
        "--start-time-sec",
        type=float,
        default=1710000000.0,
        help="Epoch start timestamp in seconds (must be > 0 for tf2; default: 1710000000.0).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional cap on the number of frames converted.",
    )
    parser.add_argument(
        "--world-frame",
        type=str,
        default="world",
        help="Parent world frame ID (default: world).",
    )
    parser.add_argument(
        "--camera-frame",
        type=str,
        default="camera_color_optical_frame",
        help="Camera optical frame ID (default: camera_color_optical_frame).",
    )
    parser.add_argument(
        "--gt-msg-type",
        choices=("auto", "pose_array", "segmented_object3d"),
        default="auto",
        help="Message type for /eval/ground_truth_poses (default: auto).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite output bag directory if it already exists.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if args.fps <= 0.0:
        raise ValueError("--fps must be > 0")
    if args.start_time_sec <= 0.0:
        raise ValueError("--start-time-sec must be > 0 so tf2 never treats stamp 0 as latest")

    scene_dir: Path = args.scene_dir.resolve()
    cam_json = scene_dir / "scene_camera.json"
    gt_json = scene_dir / "scene_gt.json"
    rgb_dir = scene_dir / "rgb"
    depth_dir = scene_dir / "depth"

    for req_path in (cam_json, gt_json, rgb_dir, depth_dir):
        if not req_path.exists():
            raise FileNotFoundError(f"Missing required BOP scene path: {req_path}")

    with open(cam_json, "r", encoding="utf-8") as f:
        scene_camera: dict[str, Any] = json.load(f)
    with open(gt_json, "r", encoding="utf-8") as f:
        scene_gt: dict[str, Any] = json.load(f)

    models_info: dict[str, Any] = {}
    if args.models_info is not None and args.models_info.is_file():
        with open(args.models_info, "r", encoding="utf-8") as f:
            models_info = json.load(f)

    # Intersect and sort frame IDs numerically.
    common_keys = sorted(
        set(scene_camera.keys()) & set(scene_gt.keys()),
        key=lambda k: int(k),
    )
    if args.max_frames is not None:
        common_keys = common_keys[: args.max_frames]
    if not common_keys:
        raise RuntimeError(f"No overlapping frame keys between {cam_json} and {gt_json}")

    gt_mode, gt_cls = resolve_gt_mode(args.gt_msg_type)
    gt_topic_type = (
        "async_perception_msgs/msg/SegmentedObject3D"
        if gt_mode == "segmented_object3d"
        else "geometry_msgs/msg/PoseArray"
    )

    out_dir: Path = args.output
    if out_dir.exists():
        if args.overwrite:
            shutil.rmtree(out_dir)
        else:
            raise FileExistsError(
                f"Output directory '{out_dir}' already exists. Pass --overwrite to replace it."
            )
    out_dir.parent.mkdir(parents=True, exist_ok=True)

    writer = rosbag2_py.SequentialWriter()
    storage_options = rosbag2_py.StorageOptions(uri=str(out_dir), storage_id="mcap")
    converter_options = rosbag2_py.ConverterOptions(
        input_serialization_format="cdr",
        output_serialization_format="cdr",
    )
    writer.open(storage_options, converter_options)

    topics = [
        ("/camera/color/image_raw", "sensor_msgs/msg/Image"),
        ("/camera/depth/image_rect_raw", "sensor_msgs/msg/Image"),
        ("/camera/camera_info", "sensor_msgs/msg/CameraInfo"),
        ("/tf", "tf2_msgs/msg/TFMessage"),
        ("/eval/ground_truth_poses", gt_topic_type),
    ]
    for topic_id, (topic_name, topic_type) in enumerate(topics):
        writer.create_topic(make_topic_metadata(topic_id, topic_name, topic_type))

    dt_ns = int(round(1_000_000_000.0 / args.fps))
    start_ns = int(round(args.start_time_sec * 1_000_000_000.0))

    frames_written = 0
    gt_messages_written = 0

    for seq_idx, frame_key in enumerate(common_keys):
        frame_idx = int(frame_key)
        rgb_path = find_frame_file(rgb_dir, frame_idx, (".png", ".jpg", ".jpeg"))
        depth_path = find_frame_file(depth_dir, frame_idx, (".png",))
        if rgb_path is None or depth_path is None:
            print(
                f"WARN: Skipping frame {frame_key} (rgb={rgb_path}, depth={depth_path})",
                file=sys.stderr,
            )
            continue

        rgb_bgr = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
        depth_raw = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
        if rgb_bgr is None or depth_raw is None:
            raise RuntimeError(f"Failed to decode images for frame {frame_key}")

        cam_entry = scene_camera[frame_key]
        cam_k = cam_entry["cam_K"]
        depth_scale = float(cam_entry.get("depth_scale", 1.0))

        # Invert world -> camera extrinsics (mm -> m) to get T_{world <- cam}.
        r_c_w = np.asarray(cam_entry["cam_R_w2c"], dtype=np.float64).reshape(3, 3)
        t_c_w_m = np.asarray(cam_entry["cam_t_w2c"], dtype=np.float64).reshape(3) / 1000.0
        r_w_c = r_c_w.T
        t_w_c_m = -(r_w_c @ t_c_w_m)

        stamp_ns = start_ns + seq_idx * dt_ns
        ros_stamp = ns_to_ros_time(stamp_ns)
        cam_header = Header(stamp=ros_stamp, frame_id=args.camera_frame)
        world_header = Header(stamp=ros_stamp, frame_id=args.world_frame)

        height, width = rgb_bgr.shape[:2]
        rgb_msg = build_rgb_msg(rgb_bgr, cam_header)
        depth_msg = build_depth_msg(depth_raw, depth_scale, cam_header)
        info_msg = build_camera_info_msg(cam_k, width, height, cam_header)
        tf_msg = build_tf_msg(r_w_c, t_w_c_m, ros_stamp, args.world_frame, args.camera_frame)

        writer.write("/tf", serialize_message(tf_msg), stamp_ns)
        writer.write("/camera/camera_info", serialize_message(info_msg), stamp_ns)
        writer.write("/camera/color/image_raw", serialize_message(rgb_msg), stamp_ns)
        writer.write("/camera/depth/image_rect_raw", serialize_message(depth_msg), stamp_ns)

        gt_entries = scene_gt[frame_key]
        if gt_mode == "pose_array":
            pose_array = PoseArray()
            pose_array.header = world_header
            for obj in gt_entries:
                obj_id = int(obj["obj_id"])
                r_c_o = np.asarray(obj["cam_R_m2c"], dtype=np.float64).reshape(3, 3)
                t_c_o_m = np.asarray(obj["cam_t_m2c"], dtype=np.float64).reshape(3) / 1000.0
                r_w_o = r_w_c @ r_c_o
                t_w_o_m = r_w_c @ t_c_o_m + t_w_c_m

                center_w = t_w_o_m
                info = models_info.get(str(obj_id))
                if info is not None:
                    center_o = np.array(
                        [
                            info["min_x"] + 0.5 * info["size_x"],
                            info["min_y"] + 0.5 * info["size_y"],
                            info["min_z"] + 0.5 * info["size_z"],
                        ],
                        dtype=np.float64,
                    ) / 1000.0
                    center_w = r_w_o @ center_o + t_w_o_m

                pose = Pose()
                pose.position = Point(
                    x=float(center_w[0]),
                    y=float(center_w[1]),
                    z=float(center_w[2]),
                )
                pose.orientation = rotation_matrix_to_quaternion(r_w_o)
                pose_array.poses.append(pose)

            writer.write(
                "/eval/ground_truth_poses",
                serialize_message(pose_array),
                stamp_ns,
            )
            gt_messages_written += 1
        else:
            for obj in gt_entries:
                obj_id = int(obj["obj_id"])
                r_c_o = np.asarray(obj["cam_R_m2c"], dtype=np.float64).reshape(3, 3)
                t_c_o_m = np.asarray(obj["cam_t_m2c"], dtype=np.float64).reshape(3) / 1000.0
                r_w_o = r_w_c @ r_c_o
                t_w_o_m = r_w_c @ t_c_o_m + t_w_c_m

                center_w = t_w_o_m
                extent_m = np.zeros(3, dtype=np.float64)
                info = models_info.get(str(obj_id))
                if info is not None:
                    center_o = np.array(
                        [
                            info["min_x"] + 0.5 * info["size_x"],
                            info["min_y"] + 0.5 * info["size_y"],
                            info["min_z"] + 0.5 * info["size_z"],
                        ],
                        dtype=np.float64,
                    ) / 1000.0
                    center_w = r_w_o @ center_o + t_w_o_m
                    extent_m = np.array(
                        [info["size_x"], info["size_y"], info["size_z"]],
                        dtype=np.float64,
                    ) / 1000.0

                msg = gt_cls()
                msg.header = world_header
                msg.source_sensor_stamp = ros_stamp
                msg.class_label = YCBV_OBJECT_NAMES.get(obj_id, f"obj_{obj_id:03d}")
                msg.detection_score = 1.0
                msg.centroid_world = Point(
                    x=float(center_w[0]),
                    y=float(center_w[1]),
                    z=float(center_w[2]),
                )
                msg.bounding_box_pose_world = Pose(
                    position=Point(
                        x=float(center_w[0]),
                        y=float(center_w[1]),
                        z=float(center_w[2]),
                    ),
                    orientation=rotation_matrix_to_quaternion(r_w_o),
                )
                msg.bounding_box_extent = Vector3(
                    x=float(extent_m[0]),
                    y=float(extent_m[1]),
                    z=float(extent_m[2]),
                )
                msg.inlier_point_count = 0
                writer.write(
                    "/eval/ground_truth_poses",
                    serialize_message(msg),
                    stamp_ns,
                )
                gt_messages_written += 1

        frames_written += 1

    # Explicitly release writer to flush MCAP footer/metadata.
    del writer

    print("=== MCAP rosbag2 Created ===")
    print(f"Output bag      : {out_dir}")
    print(f"Frames written  : {frames_written} ({frames_written / args.fps:.2f}s @ {args.fps:.1f} Hz)")
    print(f"GT topic type   : {gt_topic_type} ({gt_messages_written} messages)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
