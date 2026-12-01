std_msgs/Header header                        # frame_id = "world", stamp = t_published (or t_gt)
builtin_interfaces/Time source_sensor_stamp   # Exact t_0 of the RGB-D frame used for projection
string class_label                            # e.g., "006_mustard_bottle" or "mustard bottle"
float32 detection_score                       # Model confidence [0.0 - 1.0]
geometry_msgs/Point centroid_world            # 3D centroid of filtered point cloud in world frame (m)
geometry_msgs/Pose bounding_box_pose_world    # Oriented 3D bounding box center & orientation in world frame
geometry_msgs/Vector3 bounding_box_extent     # 3D box dimensions (x, y, z in meters)
uint32 inlier_point_count                     # Number of 3D points surviving erosion + outlier removal
