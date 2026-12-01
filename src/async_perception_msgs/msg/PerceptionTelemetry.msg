std_msgs/Header header
uint8 STATE_ACTIVE=0
uint8 STATE_DEGRADED_STALE=1
uint8 STATE_CIRCUIT_OPEN=2
uint8 system_state
float32 last_wan_rtt_ms                       # Latest HTTP round-trip time (ms)
float32 current_mask_age_ms                   # Age of the active segmentation mask (t_now - t_0)
float32 local_callback_exec_ms                # Execution time of the local 3D projection + grasp math (ms)
uint32 ring_buffer_depth                      # Current number of synchronized RGB-D frames buffered
uint32 consecutive_wan_failures               # Circuit-breaker failure counter
