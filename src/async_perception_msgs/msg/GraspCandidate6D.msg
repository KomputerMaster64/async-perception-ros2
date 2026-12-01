std_msgs/Header header                        # frame_id = "world", stamp = t_published
builtin_interfaces/Time source_sensor_stamp   # Exact t_0 of the RGB-D frame used for 3D projection
string target_label                           # Target object prompt label
geometry_msgs/Pose grasp_pose_world           # 6-DoF antipodal gripper pose in world frame
geometry_msgs/Point object_centroid_world     # 3D centroid of segmented target in world frame
float32 grasp_width_m                         # Required parallel-jaw opening width along minor PCA axis (m)
float32 confidence                            # Time-decayed confidence score [0.0 - 1.0]
float32 end_to_end_latency_ms                 # (t_published - t_0) in milliseconds
bool is_latency_compensated                   # True = RingBuffer(t_0) + tf2(t_0); False = Naive(t_now)
