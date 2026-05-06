#ifndef _MAP_ROS_H
#define _MAP_ROS_H

#include <Eigen/Eigen>

#include <message_filters/subscriber.h>
#include <message_filters/sync_policies/approximate_time.h>
#include <message_filters/sync_policies/exact_time.h>
#include <message_filters/time_synchronizer.h>
#include <pcl_conversions/pcl_conversions.h>

#include <ros/ros.h>

#include <cv_bridge/cv_bridge.h>
#include <geometry_msgs/PoseStamped.h>
#include <nav_msgs/Odometry.h>
#include <sensor_msgs/Image.h>

#include <memory>
#include <random>

using std::shared_ptr;
using std::normal_distribution;
using std::default_random_engine;

namespace fast_planner {
class SDFMap;

class MapROS {
public:
  MapROS();
  ~MapROS();
  void setMap(SDFMap* map);
  void init();

private:
  void depthPoseCallback(
      const sensor_msgs::ImageConstPtr& img, const geometry_msgs::PoseStampedConstPtr& pose);
  void cloudPoseCallback(
      const sensor_msgs::PointCloud2ConstPtr& msg, const nav_msgs::OdometryConstPtr& odom);
  void updateESDFCallback(const ros::TimerEvent& /*event*/);
  void visCallback(const ros::TimerEvent& /*event*/);

  void publishMapAll();
  void publishMapLocal();
  void publishESDF();
  void publishUpdateRange();
  void publishUnknown();
  void publishDepth();
  void publishMinObservedDistMap();

  void processDepthImage();
  void processFusionCloud();

  SDFMap* map_;
  typedef message_filters::sync_policies::ApproximateTime<sensor_msgs::Image,
      geometry_msgs::PoseStamped>
      SyncPolicyImagePose;
  typedef shared_ptr<message_filters::Synchronizer<SyncPolicyImagePose>> SynchronizerImagePose;
  typedef message_filters::sync_policies::ApproximateTime<sensor_msgs::PointCloud2,
      nav_msgs::Odometry>
      SyncPolicyCloudOdom;
  typedef shared_ptr<message_filters::Synchronizer<SyncPolicyCloudOdom>> SynchronizerCloudOdom;

  ros::NodeHandle node_;
  shared_ptr<message_filters::Subscriber<sensor_msgs::Image>> depth_sub_;
  shared_ptr<message_filters::Subscriber<sensor_msgs::PointCloud2>> cloud_sub_;
  shared_ptr<message_filters::Subscriber<geometry_msgs::PoseStamped>> pose_sub_;
  shared_ptr<message_filters::Subscriber<nav_msgs::Odometry>> cloud_odom_sub_;
  SynchronizerImagePose sync_image_pose_;
  SynchronizerCloudOdom sync_cloud_odom_;

  ros::Publisher map_local_pub_, map_local_inflate_pub_, esdf_pub_, map_all_pub_, unknown_pub_,
      update_range_pub_, depth_pub_, min_observed_dist_pub_;
  ros::Timer esdf_timer_, vis_timer_;
  ros::Subscriber basecoor_sub_;

  // params, depth projection
  double cx_, cy_, fx_, fy_;
  double depth_filter_maxdist_, depth_filter_mindist_;
  int depth_filter_margin_;
  double k_depth_scaling_factor_;
  int skip_pixel_;
  string frame_id_;
  // msg publication
  double esdf_slice_height_;
  bool show_esdf_time_, show_occ_time_;
  bool show_all_map_;
  /** Publish full occupied cloud /sdf_map/occupancy_all (same as publishMapAll); independent of show_all_map_. */
  bool publish_occupancy_all_;
  bool publish_local_map_, publish_local_inflate_map_, publish_update_range_, publish_depth_cloud_;
  bool publish_min_observed_dist_, publish_unknown_map_, publish_esdf_map_;
  /** Color ramp upper bound (m); lower bound is sdf_map/obs_dist_chunk_sync_thresh (min_observed close threshold). */
  double min_observed_vis_color_d_max_;
  /** Skip occupied samples with world-frame z below this (filters floor / ground). Use large negative to disable. */
  double min_observed_vis_min_world_z_;
  double global_map_pub_period_;
  /** Unknown map: skip this many bottom / top grid layers in z (within sdf_map box) for floor & ceiling. */
  int unknown_map_ground_skip_layers_, unknown_map_ceil_skip_layers_;

  // LiDAR–camera projection (no image; same geometry as STAR cameralidar fusion)
  Eigen::Quaterniond lidar2world_rotation_;
  Eigen::Vector3d lidar2world_translation_;
  Eigen::Quaterniond lidar2cam_rotation_;
  Eigen::Vector3d lidar2cam_trans_;
  double cl_fx_, cl_fy_, cl_cx_, cl_cy_;
  Eigen::Matrix3d K_;
  std::unique_ptr<pcl::PointCloud<pcl::PointXYZ>> temp_cloud_;
  Eigen::Matrix<double, 3, Eigen::Dynamic> world_pts_in_lidar_, pixel_uv_, lidar_pts_;

  // data
  bool local_updated_, esdf_need_update_;
  Eigen::Vector3d camera_pos_;
  Eigen::Quaterniond camera_q_;
  unique_ptr<cv::Mat> depth_image_;
  vector<Eigen::Vector3d> proj_points_;
  int proj_points_cnt;
  double fuse_time_, esdf_time_, max_fuse_time_, max_esdf_time_;
  int fuse_num_, esdf_num_;
  pcl::PointCloud<pcl::PointXYZ> point_cloud_;

  normal_distribution<double> rand_noise_;
  default_random_engine eng_;

  ros::Time map_start_time_;

  friend SDFMap;
};
}

#endif
