int32 from_drone_id
int32 to_drone_id
int32 chunk_drone_id

uint32[] voxel_adrs
uint8[] voxel_occ_
# 0 = no min_observed_dist update; 1 = sender voxel has 0 < min_observed_dist < obs_dist_chunk_sync_thresh
uint8[] voxel_obs_dist
uint32 idx

# Simulate swarm communication
uint32 latest_idx
float64 pos_x
float64 pos_y
float64 pos_z