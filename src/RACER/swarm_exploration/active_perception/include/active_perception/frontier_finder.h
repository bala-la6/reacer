#ifndef _FRONTIER_FINDER_H_
#define _FRONTIER_FINDER_H_

#include <ros/ros.h>
#include <Eigen/Eigen>
#include <memory>
#include <utility>
#include <vector>
#include <list>

using Eigen::Vector3d;
using std::list;
using std::pair;
using std::shared_ptr;
using std::unique_ptr;
using std::vector;

class RayCaster;

namespace fast_planner {
class EDTEnvironment;
class PerceptionUtils;

enum class FrontierKind { UnknownAdj, UnderObsSurface };

// Viewpoint to cover a frontier cluster
struct Viewpoint {
  // Position and heading
  Vector3d pos_;
  double yaw_;
  // Fraction of the cluster that can be covered
  // double fraction_;
  int visib_num_;
  double sort_score_;
};

// A frontier cluster, the viewpoints to cover it
struct Frontier {
  // Complete voxels belonging to the cluster
  vector<Vector3d> cells_;
  // down-sampled voxels filtered by voxel grid filter
  vector<Vector3d> filtered_cells_;
  // Average position of all voxels
  Vector3d average_;
  // Idx of cluster
  int id_;
  FrontierKind kind_{ FrontierKind::UnknownAdj };
  // Viewpoints that can cover the cluster
  vector<Viewpoint> viewpoints_;
  // Bounding box of cluster, center & 1/2 side length
  Vector3d box_min_, box_max_;
  // Path and cost from this cluster to other clusters
  list<vector<Vector3d>> paths_;
  list<double> costs_;
};

class FrontierFinder {
public:
  FrontierFinder(const shared_ptr<EDTEnvironment>& edt, ros::NodeHandle& nh);
  ~FrontierFinder();

  void searchFrontiers();
  void computeFrontiersToVisit();

  void getFrontiers(vector<vector<Vector3d>>& clusters);
  /** Parallel to getFrontiers order: 0 = UnknownAdj, 1 = UnderObsSurface (for visualization). */
  void getFrontierKinds(vector<int>& kinds);
  void getDormantFrontiers(vector<vector<Vector3d>>& clusters);
  void getFrontierBoxes(vector<pair<Vector3d, Vector3d>>& boxes);
  // Get viewpoint with highest coverage for each frontier
  void getTopViewpointsInfo(const Vector3d& cur_pos, vector<Vector3d>& points, vector<double>& yaws,
      vector<Vector3d>& averages);
  // Get several viewpoints for a subset of frontiers
  void getViewpointsInfo(const Vector3d& cur_pos, const vector<int>& ids, const int& view_num,
      const double& max_decay, vector<vector<Vector3d>>& points, vector<vector<double>>& yaws);
  void updateFrontierCostMatrix();
  void getFullCostMatrix(const Vector3d& cur_pos, const Vector3d& cur_vel, const Vector3d cur_yaw,
      Eigen::MatrixXd& mat);
  void getSwarmCostMatrix(const vector<Vector3d>& positions, const vector<Vector3d>& velocities,
      const vector<double> yaws, Eigen::MatrixXd& mat);
  void getSwarmCostMatrix(const vector<Vector3d>& positions, const vector<Vector3d>& velocities,
      const vector<double>& yaws, const vector<int>& ftr_ids,
      const vector<Eigen::Vector3d>& grid_pos, Eigen::MatrixXd& mat);

  void getPathForTour(const Vector3d& pos, const vector<int>& frontier_ids, vector<Vector3d>& path);

  void setNextFrontier(const int& id);
  bool isFrontierCovered();
  void wrapYaw(double& yaw);
  int computeGainOfView(const Eigen::Vector3d& pos, const double& yaw);
  int deleteFrontiers(const vector<uint16_t>& ids);
  int addFrontiers(const vector<pair<Eigen::Vector3d, double>>& views);

  shared_ptr<PerceptionUtils> percep_utils_;

private:
  void splitLargeFrontiers(list<Frontier>& frontiers);
  bool splitHorizontally(const Frontier& frontier, list<Frontier>& splits);
  void mergeFrontiers(Frontier& ftr1, const Frontier& ftr2);
  bool isFrontierChanged(const Frontier& ft);
  bool haveOverlap(
      const Vector3d& min1, const Vector3d& max1, const Vector3d& min2, const Vector3d& max2);
  bool haveAnyOverlap(const Vector3d& min1, const Vector3d& max1, const vector<Vector3d>& mins,
      const vector<Vector3d>& maxs);
  void computeFrontierInfo(Frontier& frontier);
  void downsample(const vector<Vector3d>& cluster_in, vector<Vector3d>& cluster_out);
  void sampleViewpoints(Frontier& frontier);

  std::pair<int, double> scoreViewpointCoverage(const Vector3d& pos, const double& yaw,
      const vector<Vector3d>& cluster, FrontierKind kind);
  bool isNearUnknown(const Vector3d& pos);
  /** @param clearance_scale Multiplier on min_candidate_clearance_; 0 disables the check. */
  bool isNearUnknownScaled(const Vector3d& pos, double clearance_scale);
  vector<Eigen::Vector3i> sixNeighbors(const Eigen::Vector3i& voxel);
  vector<Eigen::Vector3i> tenNeighbors(const Eigen::Vector3i& voxel);
  vector<Eigen::Vector3i> allNeighbors(const Eigen::Vector3i& voxel);
  bool isNeighborUnknown(const Eigen::Vector3i& voxel);
  bool neighborHasTrueUnknown(const Eigen::Vector3i& voxel);
  bool cellQualifiesTypeB(const Eigen::Vector3i& voxel);
  void expandFrontier(const Eigen::Vector3i& first, FrontierKind kind);

  // Wrapper of sdf map
  int toadr(const Eigen::Vector3i& idx);
  bool knownfree(const Eigen::Vector3i& idx);
  bool inmap(const Eigen::Vector3i& idx);

  // Deprecated
  Eigen::Vector3i searchClearVoxel(const Eigen::Vector3i& pt);
  bool isInBoxes(const vector<pair<Vector3d, Vector3d>>& boxes, const Eigen::Vector3i& idx);
  bool canBeMerged(const Frontier& ftr1, const Frontier& ftr2);
  void findViewpoints(const Vector3d& sample, const Vector3d& ftr_avg, vector<Viewpoint>& vps);

  // Data: 0 unmarked, 1 UnknownAdj cluster, 2 UnderObsSurface cluster
  vector<uint8_t> frontier_flag_;
  list<Frontier> frontiers_, dormant_frontiers_, tmp_frontiers_;
  vector<int> removed_ids_;
  list<Frontier>::iterator first_new_ftr_;
  Frontier next_frontier_;

  // Params
  int cluster_min_;
  double cluster_size_xy_, cluster_size_z_;
  double candidate_rmax_, candidate_rmin_, candidate_dphi_, min_candidate_dist_,
      min_candidate_clearance_;
  /** Type B viewpoint ring; if < 0, use candidate_rmin_/candidate_rmax_. */
  double type_b_candidate_rmin_{ -1.0 }, type_b_candidate_rmax_{ -1.0 };
  int down_sample_;
  double min_view_finish_fraction_, resolution_;
  int min_visib_num_, candidate_rnum_;
  /** If >= 0, viewpoint scoring requires dot(view_ray, cam_axis) >= this (stricter with larger value). */
  double min_view_axis_cos_;

  /** UnderObsSurface (Type B): independent viewpoint sampling / scoring thresholds. */
  int type_b_min_visib_num_{ -1 };
  double type_b_min_view_axis_cos_{ -10.0 };

  // Utils
  shared_ptr<EDTEnvironment> edt_env_;
  unique_ptr<RayCaster> raycaster_;
};

}  // namespace fast_planner
#endif