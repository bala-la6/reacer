#include <active_perception/frontier_finder.h>
#include <plan_env/sdf_map.h>
#include <plan_env/raycast.h>
// #include <path_searching/astar2.h>

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <plan_env/edt_environment.h>
#include <plan_env/multi_map_manager.h>
#include <active_perception/perception_utils.h>
#include <active_perception/graph_node.h>

// use PCL region growing segmentation
// #include <pcl/point_types.h>
// #include <pcl/search/search.h>
// #include <pcl/search/kdtree.h>
// #include <pcl/features/normal_3d.h>
// #include <pcl/segmentation/region_growing.h>
#include <pcl/filters/voxel_grid.h>

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>

namespace fast_planner {
FrontierFinder::FrontierFinder(const EDTEnvironment::Ptr& edt, ros::NodeHandle& nh) {
  this->edt_env_ = edt;
  int voxel_num = edt->sdf_map_->getVoxelNum();
  frontier_flag_ = vector<uint8_t>(voxel_num, 0);

  nh.param("frontier/cluster_min", cluster_min_, -1);
  nh.param("frontier/cluster_size_xy", cluster_size_xy_, -1.0);
  nh.param("frontier/cluster_size_z", cluster_size_z_, -1.0);
  nh.param("frontier/min_candidate_dist", min_candidate_dist_, -1.0);
  nh.param("frontier/min_candidate_clearance", min_candidate_clearance_, -1.0);
  nh.param("frontier/candidate_dphi", candidate_dphi_, -1.0);
  nh.param("frontier/candidate_rmax", candidate_rmax_, -1.0);
  nh.param("frontier/candidate_rmin", candidate_rmin_, -1.0);
  nh.param("frontier/type_b_candidate_rmin", type_b_candidate_rmin_, -1.0);
  nh.param("frontier/type_b_candidate_rmax", type_b_candidate_rmax_, -1.0);
  nh.param("frontier/candidate_rnum", candidate_rnum_, -1);
  nh.param("frontier/down_sample", down_sample_, -1);
  nh.param("frontier/min_visib_num", min_visib_num_, -1);
  nh.param("frontier/min_view_finish_fraction", min_view_finish_fraction_, -1.0);
  nh.param("frontier/min_view_axis_cos", min_view_axis_cos_, -1.0);
  nh.param("frontier/type_b_min_visib_num", type_b_min_visib_num_, -1);
  nh.param("frontier/type_b_min_view_axis_cos", type_b_min_view_axis_cos_, -10.0);

  raycaster_.reset(new RayCaster);
  resolution_ = edt_env_->sdf_map_->getResolution();
  Eigen::Vector3d origin, size;
  edt_env_->sdf_map_->getRegion(origin, size);
  raycaster_->setParams(resolution_, origin);

  percep_utils_.reset(new PerceptionUtils(nh));
}

FrontierFinder::~FrontierFinder() {
}

void FrontierFinder::searchFrontiers() {
  ros::Time t1 = ros::Time::now();
  tmp_frontiers_.clear();

  // Bounding box of updated region
  Vector3d update_min, update_max;
  edt_env_->sdf_map_->getUpdatedBox(update_min, update_max, false);

  // Bounding box of external chunks
  vector<Eigen::Vector3d> chunk_mins, chunk_maxs;
  edt_env_->sdf_map_->mm_->getChunkBoxes(chunk_mins, chunk_maxs, false);

  vector<Eigen::Vector3d> mins, maxs;
  mins.push_back(update_min);
  mins.insert(mins.end(), chunk_mins.begin(), chunk_mins.end());
  maxs.push_back(update_max);
  maxs.insert(maxs.end(), chunk_maxs.begin(), chunk_maxs.end());

  // Removed changed frontiers in updated map
  auto resetFlag = [&](list<Frontier>::iterator& iter, list<Frontier>& frontiers) {
    Eigen::Vector3i idx;
    for (auto cell : iter->cells_) {
      edt_env_->sdf_map_->posToIndex(cell, idx);
      frontier_flag_[toadr(idx)] = 0;
    }
    iter = frontiers.erase(iter);
  };

  // std::cout << "Before remove: " << frontiers_.size() << std::endl;

  removed_ids_.clear();
  int rmv_idx = 0;
  for (auto iter = frontiers_.begin(); iter != frontiers_.end();) {
    // haveOverlap(iter->box_min_, iter->box_max_, update_min, update_max)
    if (haveAnyOverlap(iter->box_min_, iter->box_max_, mins, maxs) && isFrontierChanged(*iter)) {
      resetFlag(iter, frontiers_);
      removed_ids_.push_back(rmv_idx);
    } else {
      ++rmv_idx;
      ++iter;
    }
  }
  // std::cout << "After remove: " << frontiers_.size() << std::endl;
  for (auto iter = dormant_frontiers_.begin(); iter != dormant_frontiers_.end();) {
    if (haveAnyOverlap(iter->box_min_, iter->box_max_, mins, maxs) && isFrontierChanged(*iter))
      resetFlag(iter, dormant_frontiers_);
    else
      ++iter;
  }

  // Search new frontier within box slightly inflated from updated box
  Vector3d box_min, box_max;
  edt_env_->sdf_map_->getBox(box_min, box_max);

  vector<Eigen::Vector3d> search_mins, search_maxs;
  for (int i = 0; i < mins.size(); ++i) {
    search_mins.push_back(mins[i] - Vector3d(1, 1, 0.2));
    search_maxs.push_back(maxs[i] + Vector3d(1, 1, 0.2));
    for (int k = 0; k < 3; ++k) {
      search_mins[i][k] = max(search_mins[i][k], box_min[k]);
      search_maxs[i][k] = min(search_maxs[i][k], box_max[k]);
    }
  }
  vector<Eigen::Vector3i> min_ids(mins.size()), max_ids(mins.size());
  for (int i = 0; i < mins.size(); ++i) {
    edt_env_->sdf_map_->posToIndex(search_mins[i], min_ids[i]);
    edt_env_->sdf_map_->posToIndex(search_maxs[i], max_ids[i]);
  }

  // Type B first (UnderObsSurface), else Type A (UnknownAdj).
  for (int i = 0; i < min_ids.size(); ++i) {
    const auto& min_id = min_ids[i];
    const auto& max_id = max_ids[i];

    for (int z = min_id(2); z <= max_id(2); ++z)
      for (int x = min_id(0); x <= max_id(0); ++x)
        for (int y = min_id(1); y <= max_id(1); ++y) {
          const Eigen::Vector3i cur(x, y, z);
          if (frontier_flag_[toadr(cur)] != 0) continue;
          if (!knownfree(cur)) continue;
          if (cellQualifiesTypeB(cur))
            expandFrontier(cur, FrontierKind::UnderObsSurface);
          else if (neighborHasTrueUnknown(cur))
            expandFrontier(cur, FrontierKind::UnknownAdj);
        }
  }

  splitLargeFrontiers(tmp_frontiers_);
}

bool FrontierFinder::neighborHasTrueUnknown(const Eigen::Vector3i& voxel) {
  for (auto nbr : sixNeighbors(voxel)) {
    if (!edt_env_->sdf_map_->isInMap(nbr)) continue;
    if (edt_env_->sdf_map_->getOccupancy(nbr) == SDFMap::UNKNOWN) return true;
  }
  return false;
}

bool FrontierFinder::cellQualifiesTypeB(const Eigen::Vector3i& voxel) {
  if (edt_env_->sdf_map_->getOccupancy(voxel) != SDFMap::FREE) return false;
  for (auto nbr : sixNeighbors(voxel)) {
    if (!edt_env_->sdf_map_->isInMap(nbr)) continue;
    if (edt_env_->sdf_map_->getOccupancy(nbr) == SDFMap::OCCUPIED &&
        edt_env_->sdf_map_->isUnderObservedOccupiedForFrontier(nbr))
      return true;
  }
  return false;
}

void FrontierFinder::expandFrontier(const Eigen::Vector3i& first, const FrontierKind kind) {
  auto qualifies = [&](const Eigen::Vector3i& cell) {
    if (edt_env_->sdf_map_->getOccupancy(cell) != SDFMap::FREE) return false;
    if (kind == FrontierKind::UnknownAdj) return neighborHasTrueUnknown(cell);
    return cellQualifiesTypeB(cell);
  };

  const uint8_t mark = (kind == FrontierKind::UnknownAdj) ? 1 : 2;

  queue<Eigen::Vector3i> cell_queue;
  vector<Eigen::Vector3d> expanded;
  Vector3d pos;

  if (!qualifies(first)) return;

  edt_env_->sdf_map_->indexToPos(first, pos);
  expanded.push_back(pos);
  cell_queue.push(first);
  frontier_flag_[toadr(first)] = mark;

  while (!cell_queue.empty()) {
    auto cur = cell_queue.front();
    cell_queue.pop();
    auto nbrs = allNeighbors(cur);
    for (auto nbr : nbrs) {
      int adr = toadr(nbr);
      if (frontier_flag_[adr] != 0 || !edt_env_->sdf_map_->isInBox(nbr) || !qualifies(nbr))
        continue;

      edt_env_->sdf_map_->indexToPos(nbr, pos);
      if (pos[2] < 0.2) continue;
      expanded.push_back(pos);
      cell_queue.push(nbr);
      frontier_flag_[adr] = mark;
    }
  }

  if (expanded.size() > cluster_min_) {
    Frontier frontier;
    frontier.cells_ = expanded;
    frontier.kind_ = kind;
    computeFrontierInfo(frontier);
    tmp_frontiers_.push_back(frontier);
  } else {
    for (auto& p : expanded) {
      Eigen::Vector3i idx;
      edt_env_->sdf_map_->posToIndex(p, idx);
      frontier_flag_[toadr(idx)] = 0;
    }
  }
}

void FrontierFinder::splitLargeFrontiers(list<Frontier>& frontiers) {
  list<Frontier> splits, tmps;
  for (auto it = frontiers.begin(); it != frontiers.end(); ++it) {
    // Check if each frontier needs to be split horizontally
    if (splitHorizontally(*it, splits)) {
      tmps.insert(tmps.end(), splits.begin(), splits.end());
      splits.clear();
    } else
      tmps.push_back(*it);
  }
  frontiers = tmps;
}

bool FrontierFinder::splitHorizontally(const Frontier& frontier, list<Frontier>& splits) {
  // Split a frontier into small piece if it is too large
  auto mean = frontier.average_.head<2>();
  bool need_split = false;
  for (auto cell : frontier.filtered_cells_) {
    if ((cell.head<2>() - mean).norm() > cluster_size_xy_) {
      need_split = true;
      break;
    }
  }
  if (!need_split) return false;

  // Compute principal component
  // Covariance matrix of cells
  Eigen::Matrix2d cov;
  cov.setZero();
  for (auto cell : frontier.filtered_cells_) {
    Eigen::Vector2d diff = cell.head<2>() - mean;
    cov += diff * diff.transpose();
  }
  cov /= double(frontier.filtered_cells_.size());

  // Find eigenvector corresponds to maximal eigenvector
  Eigen::EigenSolver<Eigen::Matrix2d> es(cov);
  auto values = es.eigenvalues().real();
  auto vectors = es.eigenvectors().real();
  int max_idx;
  double max_eigenvalue = -1000000;
  for (int i = 0; i < values.rows(); ++i) {
    if (values[i] > max_eigenvalue) {
      max_idx = i;
      max_eigenvalue = values[i];
    }
  }
  Eigen::Vector2d first_pc = vectors.col(max_idx);
  // std::cout << "max idx: " << max_idx << std::endl;
  // std::cout << "mean: " << mean.transpose() << ", first pc: " << first_pc.transpose() <<
  // std::endl;

  // Split the frontier into two groups along the first PC
  Frontier ftr1, ftr2;
  for (auto cell : frontier.cells_) {
    if ((cell.head<2>() - mean).dot(first_pc) >= 0)
      ftr1.cells_.push_back(cell);
    else
      ftr2.cells_.push_back(cell);
  }
  computeFrontierInfo(ftr1);
  computeFrontierInfo(ftr2);
  ftr1.kind_ = frontier.kind_;
  ftr2.kind_ = frontier.kind_;

  // Recursive call to split frontier that is still too large
  list<Frontier> splits2;
  if (splitHorizontally(ftr1, splits2)) {
    splits.insert(splits.end(), splits2.begin(), splits2.end());
    splits2.clear();
  } else
    splits.push_back(ftr1);

  if (splitHorizontally(ftr2, splits2))
    splits.insert(splits.end(), splits2.begin(), splits2.end());
  else
    splits.push_back(ftr2);

  return true;
}

bool FrontierFinder::isInBoxes(
    const vector<pair<Vector3d, Vector3d>>& boxes, const Eigen::Vector3i& idx) {
  Vector3d pt;
  edt_env_->sdf_map_->indexToPos(idx, pt);
  for (auto box : boxes) {
    // Check if contained by a box
    bool inbox = true;
    for (int i = 0; i < 3; ++i) {
      inbox = inbox && pt[i] > box.first[i] && pt[i] < box.second[i];
      if (!inbox) break;
    }
    if (inbox) return true;
  }
  return false;
}

void FrontierFinder::updateFrontierCostMatrix() {
  // std::cout << "cost mat size before remove: " << std::endl;
  // for (auto ftr : frontiers_)
  //   std::cout << "(" << ftr.costs_.size() << "," << ftr.paths_.size() << "), ";
  // std::cout << "" << std::endl;

  // std::cout << "cost mat size remove: " << std::endl;
  if (!removed_ids_.empty()) {
    // Delete path and cost for removed clusters
    for (auto it = frontiers_.begin(); it != first_new_ftr_; ++it) {
      auto cost_iter = it->costs_.begin();
      auto path_iter = it->paths_.begin();
      int iter_idx = 0;
      for (int i = 0; i < removed_ids_.size(); ++i) {
        // Step iterator to the item to be removed
        while (iter_idx < removed_ids_[i]) {
          ++cost_iter;
          ++path_iter;
          ++iter_idx;
        }
        cost_iter = it->costs_.erase(cost_iter);
        path_iter = it->paths_.erase(path_iter);
      }
      // std::cout << "(" << it->costs_.size() << "," << it->paths_.size() << "), ";
    }
    removed_ids_.clear();
  }

  auto updateCost = [](const list<Frontier>::iterator& it1, const list<Frontier>::iterator& it2) {
    // std::cout << "(" << it1->id_ << "," << it2->id_ << "), ";
    // Search path from old cluster's top viewpoint to new cluster'
    Viewpoint& vui = it1->viewpoints_.front();
    Viewpoint& vuj = it2->viewpoints_.front();
    vector<Vector3d> path_ij;
    double cost_ij = ViewNode::computeCost(
        vui.pos_, vuj.pos_, vui.yaw_, vuj.yaw_, Vector3d(0, 0, 0), 0, path_ij);
    // Insert item for both old and new clusters
    it1->costs_.push_back(cost_ij);
    it1->paths_.push_back(path_ij);
    reverse(path_ij.begin(), path_ij.end());
    it2->costs_.push_back(cost_ij);
    it2->paths_.push_back(path_ij);
  };

  // std::cout << "cost mat add: " << std::endl;
  // Compute path and cost between old and new clusters
  for (auto it1 = frontiers_.begin(); it1 != first_new_ftr_; ++it1)
    for (auto it2 = first_new_ftr_; it2 != frontiers_.end(); ++it2) updateCost(it1, it2);

  // Compute path and cost between new clusters
  for (auto it1 = first_new_ftr_; it1 != frontiers_.end(); ++it1)
    for (auto it2 = it1; it2 != frontiers_.end(); ++it2) {
      if (it1 == it2) {
        // std::cout << "(" << it1->id_ << "," << it2->id_ << "), ";
        it1->costs_.push_back(0);
        it1->paths_.push_back({});
      } else
        updateCost(it1, it2);
    }
  first_new_ftr_ = frontiers_.end();

  if (!frontiers_.empty())
    std::cout << "Frontier cost mat size: " << frontiers_.front().costs_.size() << std::endl;

  // std::cout << "cost mat size final: " << std::endl;
  // for (auto ftr : frontiers_)
  //   std::cout << "(" << ftr.costs_.size() << "," << ftr.paths_.size() << "), ";
  // std::cout << "" << std::endl;
}

void FrontierFinder::mergeFrontiers(Frontier& ftr1, const Frontier& ftr2) {
  // Merge ftr2 into ftr1
  ftr1.average_ =
      (ftr1.average_ * double(ftr1.cells_.size()) + ftr2.average_ * double(ftr2.cells_.size())) /
      (double(ftr1.cells_.size() + ftr2.cells_.size()));
  ftr1.cells_.insert(ftr1.cells_.end(), ftr2.cells_.begin(), ftr2.cells_.end());
  computeFrontierInfo(ftr1);
}

bool FrontierFinder::canBeMerged(const Frontier& ftr1, const Frontier& ftr2) {
  if (ftr1.kind_ != ftr2.kind_) return false;
  Vector3d merged_avg =
      (ftr1.average_ * double(ftr1.cells_.size()) + ftr2.average_ * double(ftr2.cells_.size())) /
      (double(ftr1.cells_.size() + ftr2.cells_.size()));
  // Check if it can merge two frontier without exceeding size limit
  for (auto c1 : ftr1.cells_) {
    auto diff = c1 - merged_avg;
    if (diff.head<2>().norm() > cluster_size_xy_ || diff[2] > cluster_size_z_) return false;
  }
  for (auto c2 : ftr2.cells_) {
    auto diff = c2 - merged_avg;
    if (diff.head<2>().norm() > cluster_size_xy_ || diff[2] > cluster_size_z_) return false;
  }
  return true;
}

bool FrontierFinder::haveOverlap(
    const Vector3d& min1, const Vector3d& max1, const Vector3d& min2, const Vector3d& max2) {
  // Check if two box have overlap part
  Vector3d bmin, bmax;
  for (int i = 0; i < 3; ++i) {
    bmin[i] = max(min1[i], min2[i]);
    bmax[i] = min(max1[i], max2[i]);
    if (bmin[i] > bmax[i] + 1e-3) return false;
  }
  return true;
}

bool FrontierFinder::haveAnyOverlap(const Vector3d& min1, const Vector3d& max1,
    const vector<Vector3d>& mins, const vector<Vector3d>& maxs) {

  for (int i = 0; i < mins.size(); ++i) {
    if (haveOverlap(min1, max1, mins[i], maxs[i])) return true;
  }
  return false;
}

bool FrontierFinder::isFrontierChanged(const Frontier& ft) {
  for (auto cell : ft.cells_) {
    Eigen::Vector3i idx;
    edt_env_->sdf_map_->posToIndex(cell, idx);
    if (ft.kind_ == FrontierKind::UnknownAdj) {
      if (!(knownfree(idx) && neighborHasTrueUnknown(idx))) return true;
    } else {
      if (!(knownfree(idx) && cellQualifiesTypeB(idx))) return true;
    }
  }
  return false;
}

void FrontierFinder::computeFrontierInfo(Frontier& ftr) {
  // Compute average position and bounding box of cluster
  ftr.average_.setZero();
  ftr.box_max_ = ftr.cells_.front();
  ftr.box_min_ = ftr.cells_.front();
  for (auto cell : ftr.cells_) {
    ftr.average_ += cell;
    for (int i = 0; i < 3; ++i) {
      ftr.box_min_[i] = min(ftr.box_min_[i], cell[i]);
      ftr.box_max_[i] = max(ftr.box_max_[i], cell[i]);
    }
  }
  ftr.average_ /= double(ftr.cells_.size());

  // Compute downsampled cluster
  downsample(ftr.cells_, ftr.filtered_cells_);
}

void FrontierFinder::computeFrontiersToVisit() {
  first_new_ftr_ = frontiers_.end();
  int new_num = 0;
  int new_dormant_num = 0;
  // Try find viewpoints for each cluster and categorize them according to viewpoint number
  for (auto& tmp_ftr : tmp_frontiers_) {
    // Search viewpoints around frontier
    sampleViewpoints(tmp_ftr);
    if (!tmp_ftr.viewpoints_.empty()) {
      ++new_num;
      list<Frontier>::iterator inserted = frontiers_.insert(frontiers_.end(), tmp_ftr);
      // Sort the viewpoints by coverage fraction, best view in front
      sort(inserted->viewpoints_.begin(), inserted->viewpoints_.end(),
          [](const Viewpoint& v1, const Viewpoint& v2) { return v1.sort_score_ > v2.sort_score_; });
      if (first_new_ftr_ == frontiers_.end()) first_new_ftr_ = inserted;
    } else {
      // Find no viewpoint, move cluster to dormant list
      dormant_frontiers_.push_back(tmp_ftr);
      ++new_dormant_num;
    }
  }
  // Reset indices of frontiers
  int idx = 0;
  for (auto& ft : frontiers_) {
    ft.id_ = idx++;
  }
  int n_unk = 0, n_surf = 0;
  for (const auto& ft : frontiers_) {
    if (ft.kind_ == FrontierKind::UnknownAdj)
      ++n_unk;
    else
      ++n_surf;
  }
  ROS_INFO("Frontiers: total=%zu (unknown_adj=%d, underobs_surface=%d), dormant=%zu, new=%d",
      frontiers_.size(), n_unk, n_surf, dormant_frontiers_.size(), new_num);
}

void FrontierFinder::getTopViewpointsInfo(const Vector3d& cur_pos, vector<Eigen::Vector3d>& points,
    vector<double>& yaws, vector<Eigen::Vector3d>& averages) {
  points.clear();
  yaws.clear();
  averages.clear();

  for (auto frontier : frontiers_) {
    bool no_view = true;
    for (auto view : frontier.viewpoints_) {
      // Retrieve the first viewpoint that is far enough and has highest coverage
      if ((view.pos_ - cur_pos).norm() < min_candidate_dist_) continue;
      points.push_back(view.pos_);
      yaws.push_back(view.yaw_);
      averages.push_back(frontier.average_);
      no_view = false;
      break;
    }
    if (no_view) {
      if (frontier.viewpoints_.empty()) {
        points.push_back(frontier.average_);
        yaws.push_back(0.0);
        averages.push_back(frontier.average_);
      } else {
        auto view = frontier.viewpoints_.front();
        points.push_back(view.pos_);
        yaws.push_back(view.yaw_);
        averages.push_back(frontier.average_);
      }
    }
  }
}

void FrontierFinder::getViewpointsInfo(const Vector3d& cur_pos, const vector<int>& ids,
    const int& view_num, const double& max_decay, vector<vector<Eigen::Vector3d>>& points,
    vector<vector<double>>& yaws) {
  points.clear();
  yaws.clear();
  for (auto id : ids) {
    // Scan all frontiers to find one with the same id
    for (auto frontier : frontiers_) {
      if (frontier.id_ == id) {
        // Get several top viewpoints that are far enough
        vector<Eigen::Vector3d> pts;
        vector<double> ys;
        int visib_thresh = frontier.viewpoints_.front().visib_num_ * max_decay;
        for (auto view : frontier.viewpoints_) {
          if (pts.size() >= view_num || view.visib_num_ <= visib_thresh) break;
          if ((view.pos_ - cur_pos).norm() < min_candidate_dist_) continue;
          pts.push_back(view.pos_);
          ys.push_back(view.yaw_);
        }
        if (pts.empty()) {
          // All viewpoints are very close, ignore the distance limit
          for (auto view : frontier.viewpoints_) {
            if (pts.size() >= view_num || view.visib_num_ <= visib_thresh) break;
            pts.push_back(view.pos_);
            ys.push_back(view.yaw_);
          }
        }
        points.push_back(pts);
        yaws.push_back(ys);
      }
    }
  }
}

void FrontierFinder::getFrontiers(vector<vector<Eigen::Vector3d>>& clusters) {
  clusters.clear();
  for (auto frontier : frontiers_) clusters.push_back(frontier.cells_);
  // clusters.push_back(frontier.filtered_cells_);
}

void FrontierFinder::getFrontierKinds(vector<int>& kinds) {
  kinds.clear();
  for (const auto& frontier : frontiers_)
    kinds.push_back(frontier.kind_ == FrontierKind::UnderObsSurface ? 1 : 0);
}

void FrontierFinder::getDormantFrontiers(vector<vector<Vector3d>>& clusters) {
  clusters.clear();
  for (auto ft : dormant_frontiers_) clusters.push_back(ft.cells_);
}

void FrontierFinder::getFrontierBoxes(vector<pair<Eigen::Vector3d, Eigen::Vector3d>>& boxes) {
  boxes.clear();
  for (auto frontier : frontiers_) {
    Vector3d center = (frontier.box_max_ + frontier.box_min_) * 0.5;
    Vector3d scale = frontier.box_max_ - frontier.box_min_;
    boxes.push_back(make_pair(center, scale));
  }
}

void FrontierFinder::getPathForTour(
    const Vector3d& pos, const vector<int>& frontier_ids, vector<Vector3d>& path) {
  if (frontier_ids.empty()) return;

  // Make an frontier_indexer to access the frontier list easier
  vector<list<Frontier>::iterator> frontier_indexer;
  for (auto it = frontiers_.begin(); it != frontiers_.end(); ++it) frontier_indexer.push_back(it);

  // Compute the path from current pos to the first frontier
  vector<Vector3d> segment;
  ViewNode::searchPath(pos, frontier_indexer[frontier_ids[0]]->viewpoints_.front().pos_, segment);
  path.insert(path.end(), segment.begin(), segment.end());

  // Get paths of tour passing all clusters
  for (int i = 0; i < frontier_ids.size() - 1; ++i) {
    // Move to path to next cluster
    auto path_iter = frontier_indexer[frontier_ids[i]]->paths_.begin();
    int next_idx = frontier_ids[i + 1];
    for (int j = 0; j < next_idx; ++j) ++path_iter;
    path.insert(path.end(), path_iter->begin(), path_iter->end());
  }
}

void FrontierFinder::getFullCostMatrix(const Vector3d& cur_pos, const Vector3d& cur_vel,
    const Vector3d cur_yaw, Eigen::MatrixXd& mat) {
  // Use Asymmetric TSP
  int dimen = frontiers_.size();
  mat.resize(dimen + 1, dimen + 1);
  // std::cout << "mat size: " << mat.rows() << ", " << mat.cols() << std::endl;
  // Fill block for clusters
  int i = 1, j = 1;
  for (auto ftr : frontiers_) {
    for (auto cs : ftr.costs_) {
      // std::cout << "(" << i << ", " << j << ")"
      // << ", ";
      mat(i, j++) = cs;
    }
    ++i;
    j = 1;
  }
  // std::cout << "" << std::endl;

  // Fill block from current state to clusters
  mat.leftCols<1>().setZero();
  for (auto ftr : frontiers_) {
    // std::cout << "(0, " << j << ")"
    // << ", ";
    Viewpoint vj = ftr.viewpoints_.front();
    vector<Vector3d> path;
    mat(0, j++) =
        ViewNode::computeCost(cur_pos, vj.pos_, cur_yaw[0], vj.yaw_, cur_vel, cur_yaw[1], path);
  }
  // std::cout << "" << std::endl;
}

void FrontierFinder::getSwarmCostMatrix(const vector<Vector3d>& positions,
    const vector<Vector3d>& velocities, const vector<double> yaws, Eigen::MatrixXd& mat) {

  const int drone_num = positions.size();
  const int ftr_num = frontiers_.size();
  const int dimen = 1 + drone_num + ftr_num;
  mat = Eigen::MatrixXd::Zero(dimen, dimen);

  // Virtual depot to drones
  for (int i = 0; i < drone_num; ++i) {
    mat(0, 1 + i) = -1000;
    mat(1 + i, 0) = 1000;
  }
  // Virtual depot to frontiers
  for (int i = 0; i < ftr_num; ++i) {
    mat(0, 1 + drone_num + i) = 1000;
    mat(1 + drone_num + i, 0) = 0;
  }
  // Costs between drones
  for (int i = 0; i < drone_num; ++i) {
    for (int j = 0; j < drone_num; ++j) {
      mat(1 + i, 1 + j) = 10000;
    }
  }

  // Costs from drones to frontiers
  for (int i = 0; i < drone_num; ++i) {
    int j = 0;
    for (auto ftr : frontiers_) {
      Viewpoint vj = ftr.viewpoints_.front();
      vector<Vector3d> path;
      mat(1 + i, 1 + drone_num + j) =
          ViewNode::computeCost(positions[i], vj.pos_, yaws[0], vj.yaw_, velocities[i], 0.0, path);
      mat(1 + drone_num + j, 1 + i) = 0;
      ++j;
    }
  }
  // Costs between frontiers
  int i = 0, j = 0;
  for (auto ftr : frontiers_) {
    for (auto cs : ftr.costs_) {
      mat(1 + drone_num + i, 1 + drone_num + j) = cs;
      ++j;
    }
    ++i;
    j = 0;
  }
  // Diag
  for (int i = 0; i < dimen; ++i) {
    mat(i, i) = 1000;
  }

  // std::cout << "mat: " << std::endl;
  // std::cout << mat << std::endl;
}

void FrontierFinder::getSwarmCostMatrix(const vector<Vector3d>& positions,
    const vector<Vector3d>& velocities, const vector<double>& yaws, const vector<int>& ftr_ids,
    const vector<Eigen::Vector3d>& grid_pos, Eigen::MatrixXd& mat) {

  Eigen::MatrixXd full_mat;
  getSwarmCostMatrix(positions, velocities, yaws, full_mat);

  // Get part of the full matrix according to selected frontier

  const int drone_num = positions.size();
  const int ftr_num = ftr_ids.size();
  int dimen = 1 + drone_num + ftr_num;
  if (!grid_pos.empty()) dimen += 1;

  mat = Eigen::MatrixXd::Zero(dimen, dimen);

  // Virtual depot to drones
  for (int i = 0; i < drone_num; ++i) {
    mat(0, 1 + i) = -1000;
    mat(1 + i, 0) = 1000;
  }
  // Virtual depot to frontiers
  for (int i = 0; i < ftr_num; ++i) {
    mat(0, 1 + drone_num + i) = 1000;
    mat(1 + drone_num + i, 0) = 0;
  }
  // Costs between drones
  for (int i = 0; i < drone_num; ++i) {
    for (int j = 0; j < drone_num; ++j) {
      mat(1 + i, 1 + j) = 10000;
    }
  }

  // Costs from drones to frontiers
  for (int i = 0; i < drone_num; ++i) {
    for (int j = 0; j < ftr_num; ++j) {
      mat(1 + i, 1 + drone_num + j) = full_mat(1 + i, 1 + drone_num + ftr_ids[j]);
      mat(1 + drone_num + j, 1 + i) = 0;
    }
  }
  // Costs between frontiers
  for (int i = 0; i < ftr_num; ++i) {
    for (int j = 0; j < ftr_num; ++j) {
      mat(1 + drone_num + i, 1 + drone_num + j) =
          full_mat(1 + drone_num + ftr_ids[i], 1 + drone_num + ftr_ids[j]);
    }
  }
  // Diag
  for (int i = 0; i < dimen; ++i) {
    mat(i, i) = 1000;
  }

  // Consider next grid in global tour
  if (!grid_pos.empty()) {
    // Depot, 1000, -1000
    mat(0, 1 + drone_num + ftr_num) = 1000;
    mat(1 + drone_num + ftr_num, 0) = -1000;

    // Drone
    for (int i = 0; i < drone_num; ++i) {
      mat(1 + i, 1 + drone_num + ftr_num) = 1000;
      mat(1 + drone_num + ftr_num, 1 + i) = 1000;
    }

    // Frontier
    vector<Eigen::Vector3d> points, tmps;
    vector<double> yaws;
    getTopViewpointsInfo(positions[0], points, yaws, tmps);
    Eigen::Vector3d next_grid = grid_pos[0];

    for (int i = 0; i < ftr_num; ++i) {
      double cost = ViewNode::computeCost(
          next_grid, points[ftr_ids[i]], 0, 0, Eigen::Vector3d(0, 0, 0), 0, tmps);
      mat(1 + drone_num + i, 1 + drone_num + ftr_num) = cost;
      mat(1 + drone_num + ftr_num, 1 + drone_num + i) = cost;
    }
  }
}

int FrontierFinder::computeGainOfView(const Eigen::Vector3d& pos, const double& yaw) {
  percep_utils_->setPose(pos, yaw);

  // Compute info gain in the FOV
  Eigen::Vector3d bmin, bmax;
  percep_utils_->getFOVBoundingBox(bmin, bmax);

  const double dist_th = edt_env_->sdf_map_->obsDistChunkSyncThresh();
  int gain = 0;
  for (double sx = bmin[0]; sx <= bmax[0]; sx += 0.8) {
    for (double sy = bmin[1]; sy <= bmax[1]; sy += 0.8) {
      for (double sz = bmin[2]; sz <= bmax[2]; sz += 0.8) {
        Eigen::Vector3d sample(sx, sy, sz);
        if (!percep_utils_->insideFOV(sample) || !edt_env_->sdf_map_->actsAsUnknownForFrontier(sample))
          continue;
        // UNKNOWN: unchanged. Under-observed OCC: only if viewpoint pos is close to sample (geometry).
        if (edt_env_->sdf_map_->getOccupancy(sample) == SDFMap::UNKNOWN) {
          ++gain;
        } else {
          const double d_ps = (sample - pos).norm();
          if (d_ps < dist_th) ++gain;
        }
      }
    }
  }
  return gain;
}

int FrontierFinder::deleteFrontiers(const vector<uint16_t>& ids) {
  // Remove uninformative cluster and update cost matrix of other clusters
  auto tmp_ids = ids;
  sort(tmp_ids.begin(), tmp_ids.end(), greater<int>());

  removed_ids_.clear();
  int rmv_idx = 0;
  for (auto iter = frontiers_.begin(); iter != frontiers_.end() && !tmp_ids.empty();) {
    if (iter->id_ == tmp_ids.back()) {
      // Reset flag and remove cluster from list
      iter = frontiers_.erase(iter);
      removed_ids_.push_back(rmv_idx);
      tmp_ids.pop_back();
      // Eigen::Vector3i idx;
      // for (auto cell : iter->cells_) {
      //   edt_env_->sdf_map_->posToIndex(cell, idx);
      //   frontier_flag_[toadr(idx)] = 0;
      // }
    } else {
      ++rmv_idx;
      ++iter;
    }
  }

  // Reset ids
  int idx = 0;
  for (auto& ft : frontiers_) {
    ft.id_ = idx++;
  }

  return frontiers_.size();
}

int FrontierFinder::addFrontiers(const vector<pair<Eigen::Vector3d, double>>& views) {

  first_new_ftr_ = frontiers_.end();
  for (auto v : views) {
    // Create new frontier with only viewpoint info
    Viewpoint view;
    view.pos_ = v.first;
    view.yaw_ = v.second;
    view.visib_num_ = 0;
    view.sort_score_ = 0.0;

    Frontier ftr;
    ftr.kind_ = FrontierKind::UnknownAdj;
    ftr.viewpoints_.push_back(view);

    auto inserted = frontiers_.insert(frontiers_.end(), ftr);
    if (first_new_ftr_ == frontiers_.end()) first_new_ftr_ = inserted;
  }

  int idx = 0;
  for (auto& ft : frontiers_) {
    ft.id_ = idx++;
  }
  for (auto ftr : frontiers_) {
    std::cout << ftr.viewpoints_.size() << ", ";
  }
  std::cout << "" << std::endl;
  return frontiers_.size();
}

void FrontierFinder::findViewpoints(
    const Vector3d& sample, const Vector3d& ftr_avg, vector<Viewpoint>& vps) {
  if (!edt_env_->sdf_map_->isInBox(sample) ||
      edt_env_->sdf_map_->getInflateOccupancy(sample) == 1 || isNearUnknown(sample))
    return;

  const double ray_length = std::max(1e-3, percep_utils_->maxDist());
  const double vertical_angle = std::max(1e-6, percep_utils_->topAngle());
  const double right_cam_yaw = percep_utils_->rightAngle();

  // Central yaw is determined by frontier's average position and sample
  auto dir = ftr_avg - sample;
  double hc = atan2(dir[1], dir[0]);

  vector<int> slice_gains;
  // Evaluate info gain of different slices
  for (double phi_h = -M_PI_2; phi_h <= M_PI_2 + 1e-3; phi_h += M_PI / 18) {
    // Compute gain of one slice
    int gain = 0;
    for (double phi_v = -vertical_angle; phi_v <= vertical_angle + 1e-9;
         phi_v += vertical_angle / 3.0) {
      // Find endpoint of a ray
      Vector3d end;
      end[0] = sample[0] + ray_length * cos(phi_v) * cos(hc + phi_h);
      end[1] = sample[1] + ray_length * cos(phi_v) * sin(hc + phi_h);
      end[2] = sample[2] + ray_length * sin(phi_v);

      // Do raycasting to check info gain
      Vector3i idx;
      raycaster_->input(sample, end);
      while (raycaster_->nextId(idx)) {
        // Hit obstacle, stop the ray
        if (edt_env_->sdf_map_->getInflateOccupancy(idx) == 1 || !edt_env_->sdf_map_->isInBox(idx))
          break;
        // Count number of unknown cells
        if (edt_env_->sdf_map_->actsAsUnknownForFrontier(idx)) ++gain;
      }
    }
    slice_gains.push_back(gain);
  }

  // Sum up slices' gain to get different yaw's gain
  vector<pair<double, int>> yaw_gains;
  for (int i = 0; i < 6; ++i)  // [-90,-10]-> [10,90], delta_yaw = 20, 6 groups
  {
    double yaw = hc - M_PI_2 + M_PI / 9.0 * i + right_cam_yaw;
    int gain = 0;
    for (int j = 2 * i; j < 2 * i + 9; ++j)  // 80 degree hFOV, 9 slices
      gain += slice_gains[j];
    yaw_gains.push_back(make_pair(yaw, gain));
  }

  // Get several yaws with highest gain
  vps.clear();
  sort(yaw_gains.begin(), yaw_gains.end(),
      [](const pair<double, int>& p1, const pair<double, int>& p2) {
        return p1.second > p2.second;
      });
  for (int i = 0; i < 3 && i < static_cast<int>(yaw_gains.size()); ++i) {
    if (yaw_gains[i].second < min_visib_num_) break;
    Viewpoint vp = { sample, yaw_gains[i].first, yaw_gains[i].second,
        static_cast<double>(yaw_gains[i].second) };
    while (vp.yaw_ < -M_PI) vp.yaw_ += 2 * M_PI;
    while (vp.yaw_ > M_PI) vp.yaw_ -= 2 * M_PI;
    vps.push_back(vp);
  }
}

// Sample viewpoints around frontier's average position, check coverage to the frontier cells
void FrontierFinder::sampleViewpoints(Frontier& frontier) {
  if (frontier.filtered_cells_.empty()) return;

  const double min_sample_sep = std::max(1e-4, 0.08 * resolution_);
  const double min_sample_sep_sq = min_sample_sep * min_sample_sep;

  const bool type_b = (frontier.kind_ == FrontierKind::UnderObsSurface);
  const double rmin = type_b ? (type_b_candidate_rmin_ >= 0.0 ? type_b_candidate_rmin_ : candidate_rmin_)
                              : candidate_rmin_;
  const double rmax = type_b ? (type_b_candidate_rmax_ >= 0.0 ? type_b_candidate_rmax_ : candidate_rmax_)
                              : candidate_rmax_;
  const double dphi = candidate_dphi_;
  const int rnum = std::max(1, candidate_rnum_);
  const int vis_thresh = type_b ? (type_b_min_visib_num_ >= 0 ? type_b_min_visib_num_
                                                       : std::max(1, min_visib_num_ / 2))
                                 : min_visib_num_;

  for (int si = 0; si <= rnum; ++si) {
    double rc = rmin + (rmax - rmin) * double(si) / double(std::max(1, rnum));
    for (double phi = -M_PI; phi < M_PI; phi += dphi) {
      const Vector3d sample_pos = frontier.average_ + rc * Vector3d(cos(phi), sin(phi), 0);

      if (!edt_env_->sdf_map_->isInBox(sample_pos)) {
        continue;
      }
      if (edt_env_->sdf_map_->getInflateOccupancy(sample_pos) == 1) {
        continue;
      }
      if (isNearUnknown(sample_pos)) {
        continue;
      }

      auto& cells = frontier.filtered_cells_;
      bool too_close = false;
      for (const auto& c : cells) {
        if ((c - sample_pos).squaredNorm() < min_sample_sep_sq) {
          too_close = true;
          break;
        }
      }
      if (too_close) {
        continue;
      }

      const Eigen::Vector3d ref_vec = cells.front() - sample_pos;
      const double ref_n = ref_vec.norm();
      if (ref_n < min_sample_sep) {
        continue;
      }
      const Eigen::Vector3d ref_dir = ref_vec / ref_n;

      double yaw_sum = 0.0;
      int yaw_cnt = 0;
      for (int i = 1; i < static_cast<int>(cells.size()); ++i) {
        const Eigen::Vector3d dvec = cells[i] - sample_pos;
        const double dn = dvec.norm();
        if (dn < min_sample_sep) continue;
        const Eigen::Vector3d dir = dvec / dn;
        const double cth = std::max(-1.0, std::min(1.0, dir.dot(ref_dir)));
        double yaw = acos(cth);
        if (ref_dir.cross(dir)[2] < 0) yaw = -yaw;
        yaw_sum += yaw;
        ++yaw_cnt;
      }
      double avg_yaw = atan2(ref_dir[1], ref_dir[0]);
      if (yaw_cnt > 0) avg_yaw += yaw_sum / double(yaw_cnt);
      wrapYaw(avg_yaw);

      auto scored = scoreViewpointCoverage(sample_pos, avg_yaw, cells, frontier.kind_);
      if (scored.first > vis_thresh) {
        Viewpoint vp = { sample_pos, avg_yaw, scored.first, scored.second };
        frontier.viewpoints_.push_back(vp);
      }
    }
  }
}

bool FrontierFinder::isFrontierCovered() {
  Vector3d update_min, update_max;
  edt_env_->sdf_map_->getUpdatedBox(update_min, update_max);

  // Bounding box of external chunks
  vector<Eigen::Vector3d> chunk_mins, chunk_maxs;
  edt_env_->sdf_map_->mm_->getChunkBoxes(chunk_mins, chunk_maxs, false);

  vector<Eigen::Vector3d> mins, maxs;
  mins.push_back(update_min);
  mins.insert(mins.end(), chunk_mins.begin(), chunk_mins.end());
  maxs.push_back(update_max);
  maxs.insert(maxs.end(), chunk_maxs.begin(), chunk_maxs.end());

  auto checkChanges = [&](const list<Frontier>& frontiers) {
    for (auto ftr : frontiers) {
      // haveOverlap(ftr.box_min_, ftr.box_max_, update_min, update_max)
      if (!haveAnyOverlap(ftr.box_min_, ftr.box_max_, mins, maxs)) continue;
      const int change_thresh = min_view_finish_fraction_ * ftr.cells_.size();
      int change_num = 0;
      for (auto cell : ftr.cells_) {
        Eigen::Vector3i idx;
        edt_env_->sdf_map_->posToIndex(cell, idx);
        bool still_frontier = false;
        if (ftr.kind_ == FrontierKind::UnknownAdj)
          still_frontier = knownfree(idx) && neighborHasTrueUnknown(idx);
        else
          still_frontier = knownfree(idx) && cellQualifiesTypeB(idx);
        if (!still_frontier && ++change_num >= change_thresh) return true;
      }
    }
    return false;
  };

  if (checkChanges(frontiers_) || checkChanges(dormant_frontiers_)) return true;

  return false;
}

bool FrontierFinder::isNearUnknown(const Eigen::Vector3d& pos) {
  return isNearUnknownScaled(pos, 1.0);
}

bool FrontierFinder::isNearUnknownScaled(const Eigen::Vector3d& pos, double clearance_scale) {
  if (clearance_scale <= 0.0) return false;
  const int vox_num = floor(clearance_scale * min_candidate_clearance_ / resolution_);
  for (int x = -vox_num; x <= vox_num; ++x)
    for (int y = -vox_num; y <= vox_num; ++y)
      for (int z = -1; z <= 1; ++z) {
        Eigen::Vector3d vox;
        vox << pos[0] + x * resolution_, pos[1] + y * resolution_, pos[2] + z * resolution_;
        Eigen::Vector3i vid;
        edt_env_->sdf_map_->posToIndex(vox, vid);
        if (!edt_env_->sdf_map_->isInMap(vid)) continue;
        // True UNKNOWN only (not under-observed OCC from actsAsUnknownForFrontier).
        if (edt_env_->sdf_map_->getOccupancy(vid) == SDFMap::UNKNOWN) return true;
      }
  return false;
}

std::pair<int, double> FrontierFinder::scoreViewpointCoverage(const Eigen::Vector3d& pos,
    const double& yaw, const vector<Eigen::Vector3d>& cluster, FrontierKind kind) {
  percep_utils_->setPose(pos, yaw);
  const bool type_b_rules = (kind == FrontierKind::UnderObsSurface);
  const double axis_cos_thresh =
      type_b_rules
          ? (type_b_min_view_axis_cos_ > -9.0 ? type_b_min_view_axis_cos_
                                              : std::max(0.0, min_view_axis_cos_ - 0.35))
          : min_view_axis_cos_;

  int visib_num = 0;
  Eigen::Vector3i idx;
  for (auto cell : cluster) {
    if (!percep_utils_->insideFOV(cell)) continue;
    if (axis_cos_thresh >= 0.0 && percep_utils_->viewAxisCosine(cell) < axis_cos_thresh) continue;

    raycaster_->input(cell, pos);
    bool visib = true;
    while (raycaster_->nextId(idx)) {
      const int inflate = edt_env_->sdf_map_->getInflateOccupancy(idx);
      const int occ_state = edt_env_->sdf_map_->getOccupancy(idx);
      if (inflate == 1) {
        // Type B: obstacle inflation marks FREE voxels near walls; treat as clear for LOS only when still FREE.
        if (type_b_rules && occ_state == SDFMap::FREE)
          continue;
        visib = false;
        break;
      }
      if (occ_state == SDFMap::UNKNOWN) {
        visib = false;
        break;
      }
    }
    if (visib) visib_num += 1;
  }
  const double sort_score = double(visib_num);
  return { visib_num, sort_score };
}

void FrontierFinder::downsample(
    const vector<Eigen::Vector3d>& cluster_in, vector<Eigen::Vector3d>& cluster_out) {
  // downsamping cluster
  pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZ>);
  pcl::PointCloud<pcl::PointXYZ>::Ptr cloudf(new pcl::PointCloud<pcl::PointXYZ>);
  for (auto cell : cluster_in) cloud->points.emplace_back(cell[0], cell[1], cell[2]);

  const double leaf_size = edt_env_->sdf_map_->getResolution() * down_sample_;
  pcl::VoxelGrid<pcl::PointXYZ> sor;
  sor.setInputCloud(cloud);
  sor.setLeafSize(leaf_size, leaf_size, leaf_size);
  sor.filter(*cloudf);

  cluster_out.clear();
  for (auto pt : cloudf->points) cluster_out.emplace_back(pt.x, pt.y, pt.z);
}

void FrontierFinder::wrapYaw(double& yaw) {
  while (yaw < -M_PI) yaw += 2 * M_PI;
  while (yaw > M_PI) yaw -= 2 * M_PI;
}

Eigen::Vector3i FrontierFinder::searchClearVoxel(const Eigen::Vector3i& pt) {
  queue<Eigen::Vector3i> init_que;
  vector<Eigen::Vector3i> nbrs;
  Eigen::Vector3i cur, start_idx;
  init_que.push(pt);
  // visited_flag_[toadr(pt)] = 1;

  while (!init_que.empty()) {
    cur = init_que.front();
    init_que.pop();
    if (knownfree(cur)) {
      start_idx = cur;
      break;
    }

    nbrs = sixNeighbors(cur);
    for (auto nbr : nbrs) {
      int adr = toadr(nbr);
      // if (visited_flag_[adr] == 0)
      // {
      //   init_que.push(nbr);
      //   visited_flag_[adr] = 1;
      // }
    }
  }
  return start_idx;
}

inline vector<Eigen::Vector3i> FrontierFinder::sixNeighbors(const Eigen::Vector3i& voxel) {
  vector<Eigen::Vector3i> neighbors(6);
  Eigen::Vector3i tmp;

  tmp = voxel - Eigen::Vector3i(1, 0, 0);
  neighbors[0] = tmp;
  tmp = voxel + Eigen::Vector3i(1, 0, 0);
  neighbors[1] = tmp;
  tmp = voxel - Eigen::Vector3i(0, 1, 0);
  neighbors[2] = tmp;
  tmp = voxel + Eigen::Vector3i(0, 1, 0);
  neighbors[3] = tmp;
  tmp = voxel - Eigen::Vector3i(0, 0, 1);
  neighbors[4] = tmp;
  tmp = voxel + Eigen::Vector3i(0, 0, 1);
  neighbors[5] = tmp;

  return neighbors;
}

inline vector<Eigen::Vector3i> FrontierFinder::tenNeighbors(const Eigen::Vector3i& voxel) {
  vector<Eigen::Vector3i> neighbors(10);
  Eigen::Vector3i tmp;
  int count = 0;

  for (int x = -1; x <= 1; ++x) {
    for (int y = -1; y <= 1; ++y) {
      if (x == 0 && y == 0) continue;
      tmp = voxel + Eigen::Vector3i(x, y, 0);
      neighbors[count++] = tmp;
    }
  }
  neighbors[count++] = tmp - Eigen::Vector3i(0, 0, 1);
  neighbors[count++] = tmp + Eigen::Vector3i(0, 0, 1);
  return neighbors;
}

inline vector<Eigen::Vector3i> FrontierFinder::allNeighbors(const Eigen::Vector3i& voxel) {
  vector<Eigen::Vector3i> neighbors(26);
  Eigen::Vector3i tmp;
  int count = 0;
  for (int x = -1; x <= 1; ++x)
    for (int y = -1; y <= 1; ++y)
      for (int z = -1; z <= 1; ++z) {
        if (x == 0 && y == 0 && z == 0) continue;
        tmp = voxel + Eigen::Vector3i(x, y, z);
        neighbors[count++] = tmp;
      }
  return neighbors;
}

inline bool FrontierFinder::isNeighborUnknown(const Eigen::Vector3i& voxel) {
  // Neighbor is map-unknown, or under-observed occupied surface (acts like unknown for frontier).
  auto nbrs = sixNeighbors(voxel);
  for (auto nbr : nbrs) {
    if (edt_env_->sdf_map_->actsAsUnknownForFrontier(nbr)) return true;
  }
  return false;
}

inline int FrontierFinder::toadr(const Eigen::Vector3i& idx) {
  return edt_env_->sdf_map_->toAddress(idx);
}

inline bool FrontierFinder::knownfree(const Eigen::Vector3i& idx) {
  return edt_env_->sdf_map_->getOccupancy(idx) == SDFMap::FREE;
}

inline bool FrontierFinder::inmap(const Eigen::Vector3i& idx) {
  return edt_env_->sdf_map_->isInMap(idx);
}

}  // namespace fast_planner
