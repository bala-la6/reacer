#include <plan_env/sdf_map.h>
#include <plan_env/map_ros.h>
#include <plan_env/multi_map_manager.h>

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <visualization_msgs/Marker.h>

#include <fstream>
#include <algorithm>

#include <Eigen/Dense>
#include <cmath>

#include <nav_msgs/Odometry.h>

namespace fast_planner {
MapROS::MapROS() {
}

MapROS::~MapROS() {
}

void MapROS::setMap(SDFMap* map) {
  this->map_ = map;
}

void MapROS::init() {
  node_.param("map_ros/fx", fx_, -1.0);
  node_.param("map_ros/fy", fy_, -1.0);
  node_.param("map_ros/cx", cx_, -1.0);
  node_.param("map_ros/cy", cy_, -1.0);
  node_.param("map_ros/depth_filter_maxdist", depth_filter_maxdist_, -1.0);
  node_.param("map_ros/depth_filter_mindist", depth_filter_mindist_, -1.0);
  node_.param("map_ros/depth_filter_margin", depth_filter_margin_, -1);
  node_.param("map_ros/k_depth_scaling_factor", k_depth_scaling_factor_, -1.0);
  node_.param("map_ros/skip_pixel", skip_pixel_, -1);

  node_.param("map_ros/esdf_slice_height", esdf_slice_height_, -0.1);
  node_.param("map_ros/show_occ_time", show_occ_time_, false);
  node_.param("map_ros/show_esdf_time", show_esdf_time_, false);
  node_.param("map_ros/show_all_map", show_all_map_, false);
  node_.param("map_ros/publish_occupancy_all", publish_occupancy_all_, false);
  node_.param("map_ros/publish_local_map", publish_local_map_, false);
  node_.param("map_ros/publish_local_inflate_map", publish_local_inflate_map_, false);
  node_.param("map_ros/publish_update_range", publish_update_range_, false);
  node_.param("map_ros/publish_depth_cloud", publish_depth_cloud_, false);
  node_.param("map_ros/publish_min_observed_dist", publish_min_observed_dist_, true);
  node_.param("map_ros/publish_unknown_map", publish_unknown_map_, false);
  node_.param("map_ros/publish_esdf_map", publish_esdf_map_, false);
  node_.param("map_ros/min_observed_vis_color_d_max", min_observed_vis_color_d_max_, 5.0);
  node_.param("map_ros/min_observed_vis_min_world_z", min_observed_vis_min_world_z_, 0.10);
  node_.param("map_ros/global_map_pub_period", global_map_pub_period_, 0.5);
  if (global_map_pub_period_ < 0.1) global_map_pub_period_ = 0.1;
  node_.param("map_ros/unknown_map_ground_skip_layers", unknown_map_ground_skip_layers_, 1);
  node_.param("map_ros/unknown_map_ceil_skip_layers", unknown_map_ceil_skip_layers_, 1);
  node_.param("map_ros/frame_id", frame_id_, string("world"));

  node_.param("map_ros/camera_lidar_fusion/fx", cl_fx_, 387.0);
  node_.param("map_ros/camera_lidar_fusion/fy", cl_fy_, 387.0);
  node_.param("map_ros/camera_lidar_fusion/cx", cl_cx_, 320.0);
  node_.param("map_ros/camera_lidar_fusion/cy", cl_cy_, 240.0);
  lidar2cam_rotation_ = Eigen::Quaterniond(0.500, 0.500, -0.500, 0.500);
  lidar2cam_trans_ << 0.033, -0.010, -0.100;
  K_ << cl_fx_, 0.0, cl_cx_, 0.0, cl_fy_, cl_cy_, 0.0, 0.0, 1.0;
  temp_cloud_.reset(new pcl::PointCloud<pcl::PointXYZ>);

  proj_points_.resize(640 * 480 / (skip_pixel_ * skip_pixel_));
  point_cloud_.points.resize(640 * 480 / (skip_pixel_ * skip_pixel_));
  // proj_points_.reserve(640 * 480 / map_->mp_->skip_pixel_ / map_->mp_->skip_pixel_);
  proj_points_cnt = 0;

  local_updated_ = false;
  esdf_need_update_ = false;
  fuse_time_ = 0.0;
  esdf_time_ = 0.0;
  max_fuse_time_ = 0.0;
  max_esdf_time_ = 0.0;
  fuse_num_ = 0;
  esdf_num_ = 0;
  depth_image_.reset(new cv::Mat);

  rand_noise_ = normal_distribution<double>(0, 0.1);
  random_device rd;
  eng_ = default_random_engine(rd());

  esdf_timer_ = node_.createTimer(ros::Duration(0.05), &MapROS::updateESDFCallback, this);
  vis_timer_ = node_.createTimer(ros::Duration(0.2), &MapROS::visCallback, this);

  map_all_pub_ = node_.advertise<sensor_msgs::PointCloud2>("/sdf_map/occupancy_all", 10);
  map_local_pub_ = node_.advertise<sensor_msgs::PointCloud2>("/sdf_map/occupancy_local", 10);
  map_local_inflate_pub_ =
      node_.advertise<sensor_msgs::PointCloud2>("/sdf_map/occupancy_local_inflate", 10);
  unknown_pub_ = node_.advertise<sensor_msgs::PointCloud2>("/sdf_map/unknown", 10);
  esdf_pub_ = node_.advertise<sensor_msgs::PointCloud2>("/sdf_map/esdf", 10);
  update_range_pub_ = node_.advertise<visualization_msgs::Marker>("/sdf_map/update_range", 10);
  depth_pub_ = node_.advertise<sensor_msgs::PointCloud2>("/sdf_map/depth_cloud", 10);
  min_observed_dist_pub_ =
      node_.advertise<sensor_msgs::PointCloud2>("/sdf_map/min_observed_dist", 10);

  // basecoor_sub_ = node_.subscribe("/sdf_map/basecoor", 10, &MapROS::basecoorCallback, this);

  depth_sub_.reset(
      new message_filters::Subscriber<sensor_msgs::Image>(node_, "/map_ros/depth", 50));
  cloud_sub_.reset(
      new message_filters::Subscriber<sensor_msgs::PointCloud2>(node_, "/map_ros/cloud", 50));
  pose_sub_.reset(
      new message_filters::Subscriber<geometry_msgs::PoseStamped>(node_, "/map_ros/pose", 25));
  cloud_odom_sub_.reset(
      new message_filters::Subscriber<nav_msgs::Odometry>(node_, "/map_ros/odometry", 25));

  sync_image_pose_.reset(new message_filters::Synchronizer<MapROS::SyncPolicyImagePose>(
      MapROS::SyncPolicyImagePose(100), *depth_sub_, *pose_sub_));
  sync_image_pose_->registerCallback(boost::bind(&MapROS::depthPoseCallback, this, _1, _2));
  sync_cloud_odom_.reset(new message_filters::Synchronizer<MapROS::SyncPolicyCloudOdom>(
      MapROS::SyncPolicyCloudOdom(100), *cloud_sub_, *cloud_odom_sub_));
  sync_cloud_odom_->registerCallback(boost::bind(&MapROS::cloudPoseCallback, this, _1, _2));

  map_start_time_ = ros::Time::now();
}

void MapROS::visCallback(const ros::TimerEvent& e) {
  if (publish_local_map_ || publish_local_inflate_map_) {
    publishMapLocal();
  }
  if (publish_min_observed_dist_) {
    publishMinObservedDistMap();
  }
  if (show_all_map_ || publish_occupancy_all_) {
    static double tpass_occ_all = 0.0;
    tpass_occ_all += (e.current_real - e.last_real).toSec();
    if (tpass_occ_all > global_map_pub_period_) {
      publishMapAll();
      tpass_occ_all = 0.0;
    }
  }
  // Independent of show_all_map_: unknown cloud when publish_unknown_map without full occ_all toggle.
  if (publish_unknown_map_) {
    static double tpass_unknown = 0.0;
    tpass_unknown += (e.current_real - e.last_real).toSec();
    if (tpass_unknown > global_map_pub_period_) {
      publishUnknown();
      tpass_unknown = 0.0;
    }
  }

  if (publish_esdf_map_) {
    publishESDF();
  }

  if (publish_update_range_) {
    publishUpdateRange();
  }
}

void MapROS::updateESDFCallback(const ros::TimerEvent& /*event*/) {
  if (!esdf_need_update_) return;
  auto t1 = ros::Time::now();

  map_->updateESDF3d();
  esdf_need_update_ = false;

  auto t2 = ros::Time::now();
  esdf_time_ += (t2 - t1).toSec();
  max_esdf_time_ = max(max_esdf_time_, (t2 - t1).toSec());
  esdf_num_++;
  if (show_esdf_time_)
    ROS_WARN("ESDF t: cur: %lf, avg: %lf, max: %lf", (t2 - t1).toSec(), esdf_time_ / esdf_num_,
        max_esdf_time_);
}

void MapROS::depthPoseCallback(
    const sensor_msgs::ImageConstPtr& img, const geometry_msgs::PoseStampedConstPtr& pose) {
  camera_pos_(0) = pose->pose.position.x;
  camera_pos_(1) = pose->pose.position.y;
  camera_pos_(2) = pose->pose.position.z;
  if (!map_->isInMap(camera_pos_))  // exceed mapped region
    return;

  // Simulate swarm communication
  map_->mm_->drone_pos_ = camera_pos_;

  camera_q_ = Eigen::Quaterniond(pose->pose.orientation.w, pose->pose.orientation.x,
      pose->pose.orientation.y, pose->pose.orientation.z);
  cv_bridge::CvImagePtr cv_ptr = cv_bridge::toCvCopy(img, img->encoding);
  if (img->encoding == sensor_msgs::image_encodings::TYPE_32FC1)
    (cv_ptr->image).convertTo(cv_ptr->image, CV_16UC1, k_depth_scaling_factor_);
  cv_ptr->image.copyTo(*depth_image_);

  auto t1 = ros::Time::now();

  // generate point cloud, update map
  processDepthImage();
  map_->inputPointCloud(point_cloud_, proj_points_cnt, camera_pos_, false);

  // ROS_WARN("Depth and inputcloud time: %lf", (ros::Time::now() - t1).toSec());

  if (local_updated_) {
    // t1 = ros::Time::now();

    map_->clearAndInflateLocalMap();

    // ROS_WARN("Inflate time: %lf", (ros::Time::now() - t1).toSec());

    esdf_need_update_ = true;
    local_updated_ = false;
  }

  auto t2 = ros::Time::now();
  fuse_time_ += (t2 - t1).toSec();
  max_fuse_time_ = max(max_fuse_time_, (t2 - t1).toSec());
  fuse_num_ += 1;
  if (show_occ_time_)
    ROS_WARN("Fusion t: cur: %lf, avg: %lf, max: %lf", (t2 - t1).toSec(), fuse_time_ / fuse_num_,
        max_fuse_time_);
}

void MapROS::processFusionCloud() {
  Eigen::Matrix<double, 3, Eigen::Dynamic> cloud_tmp(3, 0);
  for (size_t i = 0; i < temp_cloud_->points.size(); ++i) {
    const auto& p = temp_cloud_->points[i];
    if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) continue;
    Eigen::Matrix<double, 3, 1> col;
    col << p.x, p.y, p.z;
    cloud_tmp.conservativeResize(Eigen::NoChange, cloud_tmp.cols() + 1);
    cloud_tmp.rightCols<1>() = col;
  }
  if (cloud_tmp.cols() == 0) {
    world_pts_in_lidar_.resize(3, 0);
    pixel_uv_.resize(3, 0);
    lidar_pts_.resize(3, 0);
    return;
  }

  Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
  T.rotate(lidar2world_rotation_);
  T.pretranslate(lidar2world_translation_);
  lidar_pts_ = cloud_tmp;
  world_pts_in_lidar_ = T * lidar_pts_;

  Eigen::Isometry3d Tlc = Eigen::Isometry3d::Identity();
  Tlc.rotate(lidar2cam_rotation_.toRotationMatrix());
  Tlc.pretranslate(lidar2cam_trans_);
  Eigen::Matrix<double, 3, Eigen::Dynamic> cam_permute = Tlc * lidar_pts_;
  pixel_uv_.resize(3, cam_permute.cols());
  for (int i = 0; i < cam_permute.cols(); ++i) {
    const double hz = cam_permute(2, i);
    if (!std::isfinite(hz) || std::abs(hz) < 1e-9) {
      pixel_uv_.col(i) << -1.0, -1.0, 1.0;
      continue;
    }
    Eigen::Vector3d n = cam_permute.col(i) / hz;
    pixel_uv_.col(i) = K_ * n;
  }
}

void MapROS::cloudPoseCallback(
    const sensor_msgs::PointCloud2ConstPtr& msg, const nav_msgs::OdometryConstPtr& odom) {
  auto t1 = ros::Time::now();
  lidar2world_rotation_ = Eigen::Quaterniond(odom->pose.pose.orientation.w,
      odom->pose.pose.orientation.x, odom->pose.pose.orientation.y, odom->pose.pose.orientation.z);
  lidar2world_translation_ << odom->pose.pose.position.x, odom->pose.pose.position.y,
      odom->pose.pose.position.z;
  const Eigen::Vector3d lidar_pos = lidar2world_translation_;
  map_->mm_->drone_pos_ = lidar_pos;

  pcl::fromROSMsg(*msg, *temp_cloud_);
  processFusionCloud();
  map_->inputCamLidarPointCloud(world_pts_in_lidar_, pixel_uv_, lidar_pts_, lidar_pos);

  if (local_updated_) {
    map_->clearAndInflateLocalMap();
    esdf_need_update_ = true;
    local_updated_ = false;
  }

  auto t2 = ros::Time::now();
  fuse_time_ += (t2 - t1).toSec();
  max_fuse_time_ = max(max_fuse_time_, (t2 - t1).toSec());
  fuse_num_ += 1;
  if (show_occ_time_)
    ROS_WARN("Lidar fusion t: cur: %lf, avg: %lf, max: %lf", (t2 - t1).toSec(), fuse_time_ / fuse_num_,
        max_fuse_time_);
}

// void MapROS::basecoorCallback(const swarm_msgs::swarm_drone_basecoorConstPtr& msg) {

//   if (msg->self_id != map_->mm_->drone_id_ && msg->self_id != map_->mm_->vis_drone_id_) return;

//   for (int i = 0; i < msg->ids.size(); ++i) {
//     auto id = msg->ids[i];
//     auto pos = msg->drone_basecoor[i];
//     auto yaw = msg->drone_baseyaw[i];
//     map_->md_->swarm_transform_[id] = Eigen::Vector4d(pos.x, pos.y, pos.z, yaw);
//   }

//   // Update global bounding box
//   if (map_->md_->swarm_transform_.find(1) == map_->md_->swarm_transform_.end()) return;

//   auto transform = map_->md_->swarm_transform_[1];
//   double yaw = transform[3];
//   map_->mp_->rot_sw_ << cos(yaw), -sin(yaw), 0, sin(yaw), cos(yaw), 0, 0, 0, 1;
//   map_->mp_->trans_sw_ = transform.head<3>();

//   // Compute vertices, box and normals of map in current drone's frame
//   Eigen::Vector3d left_bottom, right_top, left_top, right_bottom;
//   left_bottom = map_->mp_->box_mind_;
//   right_top = map_->mp_->box_maxd_;

//   left_top[0] = left_bottom[0];
//   left_top[1] = right_top[1];
//   left_top[2] = left_bottom[2];
//   right_bottom[0] = right_top[0];
//   right_bottom[1] = left_bottom[1];
//   right_bottom[2] = left_bottom[2];
//   right_top[2] = left_bottom[2];

//   map_->mp_->vertices_ = { left_bottom, right_bottom, right_top, left_top };
//   if (map_->mp_->use_swarm_tf_) {
//     for (auto& vert : map_->mp_->vertices_) vert = map_->mp_->rot_sw_ * vert +
//     map_->mp_->trans_sw_;
//   }

//   map_->mp_->vmin_ = map_->mp_->vmax_ = map_->mp_->vertices_[0];
//   for (int j = 1; j < map_->mp_->vertices_.size(); ++j) {
//     for (int k = 0; k < 2; ++k) {
//       map_->mp_->vmin_[k] = min(map_->mp_->vmin_[k], map_->mp_->vertices_[j][k]);
//       map_->mp_->vmax_[k] = max(map_->mp_->vmax_[k], map_->mp_->vertices_[j][k]);
//     }
//   }

//   map_->mp_->normals_.clear();
//   for (int j = 0; j < 4; ++j) {
//     Eigen::Vector3d dir =
//         (map_->mp_->vertices_[(j + 1) % 4] - map_->mp_->vertices_[j]).normalized();
//     map_->mp_->normals_.push_back(dir);
//   }
// }

void MapROS::processDepthImage() {
  proj_points_cnt = 0;

  uint16_t* row_ptr;
  int cols = depth_image_->cols;
  int rows = depth_image_->rows;
  double depth;
  Eigen::Matrix3d camera_r = camera_q_.toRotationMatrix();
  Eigen::Vector3d pt_cur, pt_world;
  const double inv_factor = 1.0 / k_depth_scaling_factor_;

  for (int v = depth_filter_margin_; v < rows - depth_filter_margin_; v += skip_pixel_) {
    row_ptr = depth_image_->ptr<uint16_t>(v) + depth_filter_margin_;
    for (int u = depth_filter_margin_; u < cols - depth_filter_margin_; u += skip_pixel_) {
      depth = (*row_ptr) * inv_factor;
      row_ptr = row_ptr + skip_pixel_;

      // // filter depth
      // if (depth > 0.01)
      //   depth += rand_noise_(eng_);

      // TODO: simplify the logic here
      // if (*row_ptr == 0) continue;

      if (*row_ptr == 0 || depth > depth_filter_maxdist_)
        depth = depth_filter_maxdist_;
      else if (depth < depth_filter_mindist_)
        continue;

      pt_cur(0) = (u - cx_) * depth / fx_;
      pt_cur(1) = (v - cy_) * depth / fy_;
      pt_cur(2) = depth;
      pt_world = camera_r * pt_cur + camera_pos_;
      auto& pt = point_cloud_.points[proj_points_cnt++];
      pt.x = pt_world[0];
      pt.y = pt_world[1];
      pt.z = pt_world[2];
    }
  }

  if (publish_depth_cloud_) {
    publishDepth();
  }
}

void MapROS::publishMapAll() {
  pcl::PointXYZ pt;
  pcl::PointCloud<pcl::PointXYZ> cloud1, cloud2;

  // for (int x = map_->mp_->box_min_(0) - 20; x < map_->mp_->box_max_(0) + 20; ++x)
  //   for (int y = map_->mp_->box_min_(1) - 20; y < map_->mp_->box_max_(1) + 20; ++y)
  //     for (int z = map_->mp_->box_min_(2) /* + 1 */; z < map_->mp_->box_max_(2); ++z) {
  Eigen::Vector3i min_idx, max_idx;
  map_->posToIndex(map_->md_->all_min_, min_idx);
  map_->posToIndex(map_->md_->all_max_, max_idx);

  map_->boundIndex(min_idx);
  map_->boundIndex(max_idx);
  // for (int k = 0; k < 2; ++k) {
  //   min_idx(k) = max(min(min_idx(k), map_->mp_->box_max_(k) - 1), map_->mp_->box_min_(k));
  //   max_idx(k) = max(min(max_idx(k), map_->mp_->box_max_(k) - 1), map_->mp_->box_min_(k));
  // }

  for (int x = min_idx[0]; x <= max_idx[0]; ++x)
    for (int y = min_idx[1]; y <= max_idx[1]; ++y)
      for (int z = min_idx[2]; z <= max_idx[2]; ++z) {
        if (map_->md_->occupancy_buffer_[map_->toAddress(x, y, z)] >
            map_->mp_->min_occupancy_log_) {
          Eigen::Vector3d pos;
          map_->indexToPos(Eigen::Vector3i(x, y, z), pos);
          pt.x = pos(0);
          pt.y = pos(1);
          pt.z = pos(2);
          cloud1.push_back(pt);
        }
      }
  cloud1.width = cloud1.points.size();
  cloud1.height = 1;
  cloud1.is_dense = true;
  cloud1.header.frame_id = frame_id_;
  sensor_msgs::PointCloud2 cloud_msg;
  pcl::toROSMsg(cloud1, cloud_msg);
  map_all_pub_.publish(cloud_msg);

  // // Output time and known volumn
  // double time_now = (ros::Time::now() - map_start_time_).toSec();
  // double known_volumn = 0;

  // for (int x = map_->mp_->box_min_(0) /* + 1 */; x < map_->mp_->box_max_(0); ++x)
  //   for (int y = map_->mp_->box_min_(1) /* + 1 */; y < map_->mp_->box_max_(1); ++y)
  //     for (int z = map_->mp_->box_min_(2) /* + 1 */; z < map_->mp_->box_max_(2); ++z) {
  //       if (map_->md_->occupancy_buffer_[map_->toAddress(x, y, z)] >
  //           map_->mp_->clamp_min_log_ - 1e-3)
  //         known_volumn += 0.1 * 0.1 * 0.1;
  //     }

  // ofstream file("/home/boboyu/workspaces/plan_ws/src/fast_planner/exploration_manager/resource/"
  //               "curve1.txt",
  //     ios::app);
  // file << "time:" << time_now << ",vol:" << known_volumn << std::endl;
}

void MapROS::publishMinObservedDistMap() {
  pcl::PointCloud<pcl::PointXYZRGB> cloud;
  pcl::PointXYZRGB pt;
  const double c_lo = map_->mp_->obs_dist_chunk_sync_thresh_;
  const double c_hi = min_observed_vis_color_d_max_;
  const double denom = (c_hi > c_lo + 1e-9) ? (c_hi - c_lo) : 1.0;

  Eigen::Vector3i min_idx, max_idx;
  map_->posToIndex(map_->md_->all_min_, min_idx);
  map_->posToIndex(map_->md_->all_max_, max_idx);
  map_->boundIndex(min_idx);
  map_->boundIndex(max_idx);

  const int z_lo = min_idx(2);
  const int z_hi = max_idx(2);

  for (int x = min_idx(0); x <= max_idx(0); ++x)
    for (int y = min_idx(1); y <= max_idx(1); ++y)
      for (int z = z_lo; z <= z_hi; ++z) {
        const int adr = map_->toAddress(Eigen::Vector3i(x, y, z));
        if (map_->md_->occupancy_buffer_[adr] <= map_->mp_->min_occupancy_log_) continue;
        const double d = map_->md_->min_observed_dist_[adr];
        Eigen::Vector3d pos;
        map_->indexToPos(Eigen::Vector3i(x, y, z), pos);
        if (pos(2) < min_observed_vis_min_world_z_) continue;
        pt.x = static_cast<float>(pos(0));
        pt.y = static_cast<float>(pos(1));
        pt.z = static_cast<float>(pos(2));
        // d 小 → 偏白、d 大 → 偏绿：R/B 用 (1−t)，G 恒 255。
        double t = (d - c_lo) / denom;
        if (t < 0.0) t = 0.0;
        else if (t > 1.0) t = 1.0;
        const double u = 1.0 - t;
        pt.r = static_cast<uint8_t>(std::lround(255.0 * u));
        pt.g = 255;
        pt.b = static_cast<uint8_t>(std::lround(255.0 * u));
        cloud.push_back(pt);
      }

  cloud.width = cloud.points.size();
  cloud.height = 1;
  cloud.is_dense = true;
  cloud.header.frame_id = frame_id_;
  sensor_msgs::PointCloud2 cloud_msg;
  pcl::toROSMsg(cloud, cloud_msg);
  cloud_msg.header.stamp = ros::Time::now();
  min_observed_dist_pub_.publish(cloud_msg);
}

void MapROS::publishMapLocal() {
  pcl::PointXYZ pt;
  pcl::PointCloud<pcl::PointXYZ> cloud;
  pcl::PointCloud<pcl::PointXYZ> cloud2;
  Eigen::Vector3i min_cut = map_->md_->local_bound_min_;
  Eigen::Vector3i max_cut = map_->md_->local_bound_max_;
  map_->boundIndex(min_cut);
  map_->boundIndex(max_cut);

  // for (int z = min_cut(2); z <= max_cut(2); ++z)
  for (int x = min_cut(0); x <= max_cut(0); ++x)
    for (int y = min_cut(1); y <= max_cut(1); ++y)
      for (int z = map_->mp_->box_min_(2); z < map_->mp_->box_max_(2); ++z) {
        if (map_->md_->occupancy_buffer_[map_->toAddress(x, y, z)] >
            map_->mp_->min_occupancy_log_) {
          // Occupied cells
          Eigen::Vector3d pos;
          map_->indexToPos(Eigen::Vector3i(x, y, z), pos);

          pt.x = pos(0);
          pt.y = pos(1);
          pt.z = pos(2);
          cloud.push_back(pt);
        }
        else if (map_->md_->occupancy_buffer_inflate_[map_->toAddress(x, y, z)] == 1) {
          // Obstacles used by planners after inflation.
          Eigen::Vector3d pos;
          map_->indexToPos(Eigen::Vector3i(x, y, z), pos);

          pt.x = pos(0);
          pt.y = pos(1);
          pt.z = pos(2);
          cloud2.push_back(pt);
        }
      }

  cloud.width = cloud.points.size();
  cloud.height = 1;
  cloud.is_dense = true;
  cloud.header.frame_id = frame_id_;
  cloud2.width = cloud2.points.size();
  cloud2.height = 1;
  cloud2.is_dense = true;
  cloud2.header.frame_id = frame_id_;
  sensor_msgs::PointCloud2 cloud_msg;

  if (publish_local_map_) {
    pcl::toROSMsg(cloud, cloud_msg);
    map_local_pub_.publish(cloud_msg);
  }
  if (publish_local_inflate_map_) {
    pcl::toROSMsg(cloud2, cloud_msg);
    map_local_inflate_pub_.publish(cloud_msg);
  }
}

void MapROS::publishUnknown() {
  pcl::PointXYZ pt;
  pcl::PointCloud<pcl::PointXYZ> cloud;
  const double res = map_->getResolution();
  const int skip_bot = std::max(0, unknown_map_ground_skip_layers_);
  const double min_world_z = map_->mp_->ground_height_ + static_cast<double>(skip_bot) * res;
  const int skip_top = std::max(0, unknown_map_ceil_skip_layers_);
  const int z_max_excl = map_->mp_->box_max_(2) - skip_top;

  // Same valid index range as SDFMap::isInBox: [box_min_, box_max_), minus top z layers
  for (int x = map_->mp_->box_min_(0); x < map_->mp_->box_max_(0); ++x)
    for (int y = map_->mp_->box_min_(1); y < map_->mp_->box_max_(1); ++y)
      for (int z = map_->mp_->box_min_(2); z < z_max_excl; ++z) {
        if (map_->md_->occupancy_buffer_[map_->toAddress(x, y, z)] >=
            map_->mp_->clamp_min_log_ - 1e-3)
          continue;
        Eigen::Vector3d pos;
        map_->indexToPos(Eigen::Vector3i(x, y, z), pos);
        if (pos[2] < min_world_z) continue;
        pt.x = pos(0);
        pt.y = pos(1);
        pt.z = pos(2);
        cloud.push_back(pt);
      }
  cloud.width = cloud.points.size();
  cloud.height = 1;
  cloud.is_dense = true;
  cloud.header.frame_id = frame_id_;
  sensor_msgs::PointCloud2 cloud_msg;
  pcl::toROSMsg(cloud, cloud_msg);
  unknown_pub_.publish(cloud_msg);
}

void MapROS::publishDepth() {
  pcl::PointXYZ pt;
  pcl::PointCloud<pcl::PointXYZ> cloud;
  for (int i = 0; i < proj_points_cnt; ++i) {
    cloud.push_back(point_cloud_.points[i]);
  }
  cloud.width = cloud.points.size();
  cloud.height = 1;
  cloud.is_dense = true;
  cloud.header.frame_id = frame_id_;
  sensor_msgs::PointCloud2 cloud_msg;
  pcl::toROSMsg(cloud, cloud_msg);
  depth_pub_.publish(cloud_msg);
}

void MapROS::publishUpdateRange() {
  Eigen::Vector3d esdf_min_pos, esdf_max_pos, cube_pos, cube_scale;
  visualization_msgs::Marker mk;
  map_->indexToPos(map_->md_->local_bound_min_, esdf_min_pos);
  map_->indexToPos(map_->md_->local_bound_max_, esdf_max_pos);

  cube_pos = 0.5 * (esdf_min_pos + esdf_max_pos);
  cube_scale = esdf_max_pos - esdf_min_pos;
  mk.header.frame_id = frame_id_;
  mk.header.stamp = ros::Time::now();
  mk.type = visualization_msgs::Marker::CUBE;
  mk.action = visualization_msgs::Marker::ADD;
  mk.id = 0;
  mk.pose.position.x = cube_pos(0);
  mk.pose.position.y = cube_pos(1);
  mk.pose.position.z = cube_pos(2);
  mk.scale.x = cube_scale(0);
  mk.scale.y = cube_scale(1);
  mk.scale.z = cube_scale(2);
  mk.color.a = 0.3;
  mk.color.r = 1.0;
  mk.color.g = 0.0;
  mk.color.b = 0.0;
  mk.pose.orientation.w = 1.0;
  mk.pose.orientation.x = 0.0;
  mk.pose.orientation.y = 0.0;
  mk.pose.orientation.z = 0.0;

  update_range_pub_.publish(mk);
}

void MapROS::publishESDF() {
  double dist;
  pcl::PointCloud<pcl::PointXYZI> cloud;
  pcl::PointXYZI pt;

  const double min_dist = 0.0;
  const double max_dist = 3.0;

  Eigen::Vector3i min_cut =
      map_->md_->local_bound_min_ - Eigen::Vector3i(map_->mp_->local_map_margin_,
                                        map_->mp_->local_map_margin_, map_->mp_->local_map_margin_);
  Eigen::Vector3i max_cut =
      map_->md_->local_bound_max_ + Eigen::Vector3i(map_->mp_->local_map_margin_,
                                        map_->mp_->local_map_margin_, map_->mp_->local_map_margin_);
  map_->boundIndex(min_cut);
  map_->boundIndex(max_cut);

  for (int x = min_cut(0); x <= max_cut(0); ++x)
    for (int y = min_cut(1); y <= max_cut(1); ++y) {
      Eigen::Vector3d pos;
      map_->indexToPos(Eigen::Vector3i(x, y, 1), pos);
      pos(2) = esdf_slice_height_;
      dist = map_->getDistance(pos);
      dist = min(dist, max_dist);
      dist = max(dist, min_dist);
      pt.x = pos(0);
      pt.y = pos(1);
      pt.z = 0.2;
      pt.intensity = (dist - min_dist) / (max_dist - min_dist);
      cloud.push_back(pt);
    }

  cloud.width = cloud.points.size();
  cloud.height = 1;
  cloud.is_dense = true;
  cloud.header.frame_id = frame_id_;
  sensor_msgs::PointCloud2 cloud_msg;
  pcl::toROSMsg(cloud, cloud_msg);

  esdf_pub_.publish(cloud_msg);

  // ROS_INFO("pub esdf");
}
}  // namespace fast_planner