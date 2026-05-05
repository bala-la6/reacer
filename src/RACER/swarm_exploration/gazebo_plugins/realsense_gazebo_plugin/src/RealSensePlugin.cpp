/*
// Copyright (c) 2016 Intel Corporation
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
*/

#include "realsense_gazebo_plugin/RealSensePlugin.h"
#include <gazebo/physics/physics.hh>
#include <gazebo/rendering/DepthCamera.hh>
#include <gazebo/sensors/sensors.hh>
#include <chrono>
#include <thread>

#define DEPTH_SCALE_M 0.001

#define DEPTH_CAMERA_TOPIC "depth"
#define COLOR_CAMERA_TOPIC "color"
#define IRED1_CAMERA_TOPIC "infrared"
#define IRED2_CAMERA_TOPIC "infrared2"

using namespace gazebo;

/////////////////////////////////////////////////
RealSensePlugin::RealSensePlugin() {
  this->depthCam = nullptr;
  this->ired1Cam = nullptr;
  this->ired2Cam = nullptr;
  this->colorCam = nullptr;
  this->prefix = "";
  this->pointCloud_ = false;
  this->pointCloudTopic_ = "";
  this->pointCloudCutOff_ = 0.5;
  this->pointCloudCutOffMax_ = 5.0;
  this->colorUpdateRate_ = 30.0;
  this->infraredUpdateRate_ = 0.0;
  this->depthUpdateRate_ = 0.0;
  this->initializationDelaySec_ = 0.0;
  this->sensorSearchTimeoutSec_ = 120.0;
  this->sensorRetryIntervalSec_ = 2.0;
  this->nextRetrySimTimeSec_ = 0.0;
  this->streamsInitialized_ = false;
  this->rangeMinDepth_ = 0.2f;
  this->rangeMaxDepth_ = 10.0f;
}

/////////////////////////////////////////////////
RealSensePlugin::~RealSensePlugin() {}

/////////////////////////////////////////////////
void RealSensePlugin::Load(physics::ModelPtr _model, sdf::ElementPtr _sdf) {
  // Output the name of the model
  std::cout
      << std::endl
      << "RealSensePlugin: The realsense_camera plugin is attach to model "
      << _model->GetName() << std::endl;

  if (!_sdf) {
    std::cerr << "RealSensePlugin: null SDF for model " << _model->GetName()
              << std::endl;
    return;
  }

  cameraParamsMap_.clear();
  cameraParamsMap_[COLOR_CAMERA_NAME] = CameraParams();
  cameraParamsMap_[DEPTH_CAMERA_NAME] = CameraParams();
  cameraParamsMap_[IRED1_CAMERA_NAME] = CameraParams();
  cameraParamsMap_[IRED2_CAMERA_NAME] = CameraParams();

  if (_sdf->HasElement("depthUpdateRate"))
    _sdf->Get<double>("depthUpdateRate", depthUpdateRate_).first;
  if (_sdf->HasElement("colorUpdateRate"))
    _sdf->Get<double>("colorUpdateRate", colorUpdateRate_).first;
  if (_sdf->HasElement("infraredUpdateRate"))
    _sdf->Get<double>("infraredUpdateRate", infraredUpdateRate_).first;
  if (_sdf->HasElement("depthTopicName"))
    cameraParamsMap_[DEPTH_CAMERA_NAME].topic_name = _sdf->Get<std::string>("depthTopicName");
  if (_sdf->HasElement("depthCameraInfoTopicName"))
    cameraParamsMap_[DEPTH_CAMERA_NAME].camera_info_topic_name =
        _sdf->Get<std::string>("depthCameraInfoTopicName");
  if (_sdf->HasElement("colorTopicName"))
    cameraParamsMap_[COLOR_CAMERA_NAME].topic_name = _sdf->Get<std::string>("colorTopicName");
  if (_sdf->HasElement("colorCameraInfoTopicName"))
    cameraParamsMap_[COLOR_CAMERA_NAME].camera_info_topic_name =
        _sdf->Get<std::string>("colorCameraInfoTopicName");
  if (_sdf->HasElement("infrared1TopicName"))
    cameraParamsMap_[IRED1_CAMERA_NAME].topic_name = _sdf->Get<std::string>("infrared1TopicName");
  if (_sdf->HasElement("infrared1CameraInfoTopicName"))
    cameraParamsMap_[IRED1_CAMERA_NAME].camera_info_topic_name =
        _sdf->Get<std::string>("infrared1CameraInfoTopicName");
  if (_sdf->HasElement("infrared2TopicName"))
    cameraParamsMap_[IRED2_CAMERA_NAME].topic_name = _sdf->Get<std::string>("infrared2TopicName");
  if (_sdf->HasElement("infrared2CameraInfoTopicName"))
    cameraParamsMap_[IRED2_CAMERA_NAME].camera_info_topic_name =
        _sdf->Get<std::string>("infrared2CameraInfoTopicName");
  if (_sdf->HasElement("colorOpticalframeName"))
    cameraParamsMap_[COLOR_CAMERA_NAME].optical_frame =
        _sdf->Get<std::string>("colorOpticalframeName");
  if (_sdf->HasElement("depthOpticalframeName"))
    cameraParamsMap_[DEPTH_CAMERA_NAME].optical_frame =
        _sdf->Get<std::string>("depthOpticalframeName");
  if (_sdf->HasElement("infrared1OpticalframeName"))
    cameraParamsMap_[IRED1_CAMERA_NAME].optical_frame =
        _sdf->Get<std::string>("infrared1OpticalframeName");
  if (_sdf->HasElement("infrared2OpticalframeName"))
    cameraParamsMap_[IRED2_CAMERA_NAME].optical_frame =
        _sdf->Get<std::string>("infrared2OpticalframeName");
  if (_sdf->HasElement("rangeMinDepth"))
    _sdf->Get<float>("rangeMinDepth", rangeMinDepth_).first;
  if (_sdf->HasElement("rangeMaxDepth"))
    _sdf->Get<float>("rangeMaxDepth", rangeMaxDepth_).first;
  if (_sdf->HasElement("pointCloud"))
    _sdf->Get<bool>("pointCloud", pointCloud_).first;
  if (_sdf->HasElement("pointCloudTopicName"))
    pointCloudTopic_ = _sdf->Get<std::string>("pointCloudTopicName");
  if (_sdf->HasElement("pointCloudCutoff"))
    _sdf->Get<double>("pointCloudCutoff", pointCloudCutOff_).first;
  if (_sdf->HasElement("pointCloudCutoffMax"))
    _sdf->Get<double>("pointCloudCutoffMax", pointCloudCutOffMax_).first;
  if (_sdf->HasElement("prefix"))
    this->prefix = _sdf->Get<std::string>("prefix");
  if (_sdf->HasElement("initializationDelaySec"))
    _sdf->Get<double>("initializationDelaySec", initializationDelaySec_).first;
  if (_sdf->HasElement("sensorSearchTimeoutSec"))
    _sdf->Get<double>("sensorSearchTimeoutSec", sensorSearchTimeoutSec_).first;
  if (sensorSearchTimeoutSec_ < 1.0) sensorSearchTimeoutSec_ = 1.0;
  if (_sdf->HasElement("sensorRetryIntervalSec"))
    _sdf->Get<double>("sensorRetryIntervalSec", sensorRetryIntervalSec_).first;
  if (sensorRetryIntervalSec_ < 0.1) sensorRetryIntervalSec_ = 0.1;
  std::cout << "RealSensePlugin: config model=" << _model->GetName()
            << ", prefix=" << this->prefix
            << ", init_delay=" << initializationDelaySec_
            << "s, search_timeout=" << sensorSearchTimeoutSec_ << "s"
            << ", color_rate=" << colorUpdateRate_
            << ", depth_rate=" << depthUpdateRate_
            << ", point_cloud=" << (pointCloud_ ? "true" : "false")
            << std::endl;

  // Store a pointer to the this model
  this->rsModel = _model;

  // Store a pointer to the world
  this->world = this->rsModel->GetWorld();

  // Always keep update callback alive so we can retry sensor binding later.
  if (!this->updateConnection) {
    this->updateConnection = event::Events::ConnectWorldUpdateBegin(
        boost::bind(&RealSensePlugin::OnUpdate, this));
  }

  // Sensors Manager
  sensors::SensorManager *smanager = sensors::SensorManager::Instance();
  const std::string model_name = _model->GetName();
  const std::string depth_sensor_name = prefix + DEPTH_CAMERA_NAME;
  const std::string ir1_sensor_name = prefix + IRED1_CAMERA_NAME;
  const std::string ir2_sensor_name = prefix + IRED2_CAMERA_NAME;
  const std::string color_sensor_name = prefix + COLOR_CAMERA_NAME;

  if (initializationDelaySec_ > 1e-3) {
    std::cout << "RealSensePlugin: delaying sensor initialization by "
              << initializationDelaySec_ << " seconds for model "
              << model_name << std::endl;
    std::this_thread::sleep_for(std::chrono::milliseconds(
        static_cast<int>(initializationDelaySec_ * 1000.0)));
  }

  auto scopedNameEndsWith = [](const std::string &scoped,
                               const std::string &suffix) -> bool {
    return scoped.size() >= suffix.size() &&
           scoped.compare(scoped.size() - suffix.size(), suffix.size(), suffix) == 0;
  };

  auto matchesSensorName = [&](const sensors::SensorPtr &_sensor,
                               const std::string &_target_name) -> bool {
    if (!_sensor) {
      return false;
    }
    const std::string sensor_name = _sensor->Name();
    const std::string scoped_name = _sensor->ScopedName();
    if (sensor_name == _target_name || scopedNameEndsWith(scoped_name, _target_name)) {
      return true;
    }
    return scoped_name.find("::" + _target_name) != std::string::npos;
  };

  auto belongsToModel = [&](const sensors::SensorPtr &_sensor) -> bool {
    if (!_sensor) {
      return false;
    }
    return _sensor->ParentName().find(model_name) != std::string::npos ||
           _sensor->ScopedName().find(model_name + "::") != std::string::npos;
  };

  auto findDepthSensorByScan =
      [&](const std::string &_target_name, bool _restrict_to_model)
      -> sensors::DepthCameraSensorPtr {
    const auto sensors = smanager->GetSensors();
    for (const auto &sensor : sensors) {
      if ((_restrict_to_model && !belongsToModel(sensor)) ||
          !matchesSensorName(sensor, _target_name)) {
        continue;
      }
      auto depth = std::dynamic_pointer_cast<sensors::DepthCameraSensor>(sensor);
      if (depth) {
        return depth;
      }
    }
    return sensors::DepthCameraSensorPtr();
  };

  auto findCameraSensorByScan =
      [&](const std::string &_target_name, bool _restrict_to_model)
      -> sensors::CameraSensorPtr {
    const auto sensors = smanager->GetSensors();
    for (const auto &sensor : sensors) {
      if ((_restrict_to_model && !belongsToModel(sensor)) ||
          !matchesSensorName(sensor, _target_name)) {
        continue;
      }
      auto cam = std::dynamic_pointer_cast<sensors::CameraSensor>(sensor);
      if (cam) {
        return cam;
      }
    }
    return sensors::CameraSensorPtr();
  };

  auto findCameraSensorByRole =
      [&](const std::string &_role, bool _restrict_to_model)
      -> sensors::CameraSensorPtr {
    const auto sensors = smanager->GetSensors();
    for (const auto &sensor : sensors) {
      if ((_restrict_to_model && !belongsToModel(sensor))) {
        continue;
      }
      auto cam = std::dynamic_pointer_cast<sensors::CameraSensor>(sensor);
      if (!cam) {
        continue;
      }
      const std::string n = sensor->Name();
      const std::string s = sensor->ScopedName();
      if ((n.find(prefix) != std::string::npos || s.find(prefix) != std::string::npos) &&
          (n.find(_role) != std::string::npos || s.find(_role) != std::string::npos)) {
        return cam;
      }
    }
    return sensors::CameraSensorPtr();
  };

  auto findDepthSensorByRole =
      [&](bool _restrict_to_model) -> sensors::DepthCameraSensorPtr {
    const auto sensors = smanager->GetSensors();
    for (const auto &sensor : sensors) {
      if ((_restrict_to_model && !belongsToModel(sensor))) {
        continue;
      }
      auto depth = std::dynamic_pointer_cast<sensors::DepthCameraSensor>(sensor);
      if (!depth) {
        continue;
      }
      const std::string n = sensor->Name();
      const std::string s = sensor->ScopedName();
      if ((n.find(prefix) != std::string::npos || s.find(prefix) != std::string::npos) &&
          (n.find("depth") != std::string::npos || s.find("depth") != std::string::npos)) {
        return depth;
      }
    }
    return sensors::DepthCameraSensorPtr();
  };

  // Sensor registration can lag model/plugin loading on heavier worlds.
  // Retry for a short window instead of failing immediately.
  sensors::DepthCameraSensorPtr depth_sensor;
  sensors::CameraSensorPtr ir1_sensor;
  sensors::CameraSensorPtr ir2_sensor;
  sensors::CameraSensorPtr color_sensor;
  const bool require_depth = pointCloud_ || depthUpdateRate_ > 0.0;
  // Heavy worlds can delay sensor registration substantially.
  // Retry until timeout instead of a fixed iteration count.
  const auto search_start = std::chrono::steady_clock::now();
  auto last_wait_log = search_start;
  while (true) {
    depth_sensor = std::dynamic_pointer_cast<sensors::DepthCameraSensor>(
        smanager->GetSensor(depth_sensor_name));
    ir1_sensor = std::dynamic_pointer_cast<sensors::CameraSensor>(
        smanager->GetSensor(ir1_sensor_name));
    ir2_sensor = std::dynamic_pointer_cast<sensors::CameraSensor>(
        smanager->GetSensor(ir2_sensor_name));
    color_sensor = std::dynamic_pointer_cast<sensors::CameraSensor>(
        smanager->GetSensor(color_sensor_name));
    if (!depth_sensor) {
      depth_sensor = findDepthSensorByScan(depth_sensor_name, true);
    }
    if (!depth_sensor) {
      depth_sensor = findDepthSensorByScan(depth_sensor_name, false);
    }
    if (!depth_sensor) {
      depth_sensor = findDepthSensorByRole(true);
    }
    if (!depth_sensor) {
      depth_sensor = findDepthSensorByRole(false);
    }
    if (!ir1_sensor) {
      ir1_sensor = findCameraSensorByScan(ir1_sensor_name, true);
    }
    if (!ir1_sensor) {
      ir1_sensor = findCameraSensorByScan(ir1_sensor_name, false);
    }
    if (!ir1_sensor) {
      ir1_sensor = findCameraSensorByRole("ired1", true);
    }
    if (!ir1_sensor) {
      ir1_sensor = findCameraSensorByRole("ired1", false);
    }
    if (!ir2_sensor) {
      ir2_sensor = findCameraSensorByScan(ir2_sensor_name, true);
    }
    if (!ir2_sensor) {
      ir2_sensor = findCameraSensorByScan(ir2_sensor_name, false);
    }
    if (!ir2_sensor) {
      ir2_sensor = findCameraSensorByRole("ired2", true);
    }
    if (!ir2_sensor) {
      ir2_sensor = findCameraSensorByRole("ired2", false);
    }
    if (!color_sensor) {
      color_sensor = findCameraSensorByScan(color_sensor_name, true);
    }
    if (!color_sensor) {
      color_sensor = findCameraSensorByScan(color_sensor_name, false);
    }
    if (!color_sensor) {
      color_sensor = findCameraSensorByRole("color", true);
    }
    if (!color_sensor) {
      color_sensor = findCameraSensorByRole("color", false);
    }
    if (color_sensor && (!require_depth || depth_sensor)) {
      break;
    }
    const auto now = std::chrono::steady_clock::now();
    const double waited_sec =
        std::chrono::duration_cast<std::chrono::duration<double>>(now - search_start).count();
    if (waited_sec >= sensorSearchTimeoutSec_) {
      break;
    }
    const double since_last_log =
        std::chrono::duration_cast<std::chrono::duration<double>>(now - last_wait_log).count();
    if (since_last_log >= 5.0) {
      std::cout << "RealSensePlugin: waiting for sensors with prefix '" << prefix
                << "' in model '" << model_name << "' (" << waited_sec << "s / "
                << sensorSearchTimeoutSec_ << "s)" << std::endl;
      last_wait_log = now;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }

  if (!color_sensor || (require_depth && !depth_sensor)) {
    std::cerr << "RealSensePlugin: failed to find required sensors with prefix '"
              << prefix << "' in model '" << model_name << "'" << std::endl;
    const auto sensors = smanager->GetSensors();
    std::cerr << "RealSensePlugin: available sensors for model '" << model_name
              << "':" << std::endl;
    for (const auto &sensor : sensors) {
      if (!belongsToModel(sensor)) {
        continue;
      }
      std::cerr << "  - name='" << sensor->Name() << "', scoped='"
                << sensor->ScopedName() << "'" << std::endl;
    }
    std::cerr << "RealSensePlugin: matching sensors across all models for prefix '"
              << prefix << "':" << std::endl;
    for (const auto &sensor : sensors) {
      if (!matchesSensorName(sensor, depth_sensor_name) &&
          !matchesSensorName(sensor, ir1_sensor_name) &&
          !matchesSensorName(sensor, ir2_sensor_name) &&
          !matchesSensorName(sensor, color_sensor_name)) {
        continue;
      }
      std::cerr << "  - name='" << sensor->Name() << "', scoped='"
                << sensor->ScopedName() << "'" << std::endl;
    }
    std::cerr << "RealSensePlugin: defer initialization and retry every "
              << sensorRetryIntervalSec_ << "s in OnUpdate()." << std::endl;
    this->depthCam = nullptr;
    this->ired1Cam = nullptr;
    this->ired2Cam = nullptr;
    this->colorCam = nullptr;
    this->streamsInitialized_ = false;
    return;
  }

  this->depthCam = depth_sensor ? depth_sensor->DepthCamera() : nullptr;
  this->ired1Cam = ir1_sensor ? ir1_sensor->Camera() : nullptr;
  this->ired2Cam = ir2_sensor ? ir2_sensor->Camera() : nullptr;
  this->colorCam = color_sensor ? color_sensor->Camera() : nullptr;

  // Check if camera renderers have been found successfuly
  if (require_depth && !this->depthCam) {
    std::cerr << "RealSensePlugin: Depth Camera has not been found"
              << std::endl;
    return;
  }
  if (!this->colorCam) {
    std::cerr << "RealSensePlugin: Color Camera has not been found"
              << std::endl;
    return;
  }

  SetupStreams();
}

void RealSensePlugin::SetupStreams() {
  if (streamsInitialized_) {
    return;
  }
  const bool require_depth = pointCloud_ || depthUpdateRate_ > 0.0;
  if (!this->colorCam || (require_depth && !this->depthCam)) {
    return;
  }
  // Resize Depth Map dimensions
  if (this->depthCam) {
    try {
      this->depthMap.resize(this->depthCam->ImageWidth() *
                            this->depthCam->ImageHeight());
    } catch (std::bad_alloc &e) {
      std::cerr << "RealSensePlugin: depthMap allocation failed: " << e.what()
                << std::endl;
      return;
    }
  }
  if (!this->transportNode) {
    this->transportNode = transport::NodePtr(new transport::Node());
    this->transportNode->Init(this->world->Name());
  }
  std::string rsTopicRoot = "~/" + this->rsModel->GetName();

  if (this->depthCam && depthUpdateRate_ > 0.0 && !this->depthPub) {
    this->depthPub = this->transportNode->Advertise<msgs::ImageStamped>(
        rsTopicRoot + DEPTH_CAMERA_TOPIC, 1, depthUpdateRate_);
  }
  if (this->ired1Cam && infraredUpdateRate_ > 0.0 && !this->ired1Pub) {
    this->ired1Pub = this->transportNode->Advertise<msgs::ImageStamped>(
        rsTopicRoot + IRED1_CAMERA_TOPIC, 1, infraredUpdateRate_);
  }
  if (this->ired2Cam && infraredUpdateRate_ > 0.0 && !this->ired2Pub) {
    this->ired2Pub = this->transportNode->Advertise<msgs::ImageStamped>(
        rsTopicRoot + IRED2_CAMERA_TOPIC, 1, infraredUpdateRate_);
  }
  if (this->colorCam && colorUpdateRate_ > 0.0 && !this->colorPub) {
    this->colorPub = this->transportNode->Advertise<msgs::ImageStamped>(
        rsTopicRoot + COLOR_CAMERA_TOPIC, 1, colorUpdateRate_);
  }

  if (this->depthCam && depthUpdateRate_ > 0.0 && !this->newDepthFrameConn) {
    this->newDepthFrameConn = this->depthCam->ConnectNewDepthFrame(
        std::bind(&RealSensePlugin::OnNewDepthFrame, this));
  }
  if (this->ired1Cam && infraredUpdateRate_ > 0.0 && !this->newIred1FrameConn) {
    this->newIred1FrameConn = this->ired1Cam->ConnectNewImageFrame(std::bind(
        &RealSensePlugin::OnNewFrame, this, this->ired1Cam, this->ired1Pub));
  }
  if (this->ired2Cam && infraredUpdateRate_ > 0.0 && !this->newIred2FrameConn) {
    this->newIred2FrameConn = this->ired2Cam->ConnectNewImageFrame(std::bind(
        &RealSensePlugin::OnNewFrame, this, this->ired2Cam, this->ired2Pub));
  }
  if (this->colorCam && colorUpdateRate_ > 0.0 && !this->newColorFrameConn) {
    this->newColorFrameConn = this->colorCam->ConnectNewImageFrame(std::bind(
        &RealSensePlugin::OnNewFrame, this, this->colorCam, this->colorPub));
  }
  streamsInitialized_ = true;
  std::cout << "RealSensePlugin: streams initialized for model "
            << this->rsModel->GetName() << std::endl;
}

/////////////////////////////////////////////////
void RealSensePlugin::OnNewFrame(const rendering::CameraPtr cam,
                                 const transport::PublisherPtr pub) {
  msgs::ImageStamped msg;

  // Set Simulation Time
  msgs::Set(msg.mutable_time(), this->world->SimTime());

  // Set Image Dimensions
  msg.mutable_image()->set_width(cam->ImageWidth());
  msg.mutable_image()->set_height(cam->ImageHeight());

  // Set Image Pixel Format
  msg.mutable_image()->set_pixel_format(
      common::Image::ConvertPixelFormat(cam->ImageFormat()));

  // Set Image Data
  msg.mutable_image()->set_step(cam->ImageWidth() * cam->ImageDepth());
  msg.mutable_image()->set_data(cam->ImageData(),
                                cam->ImageDepth() * cam->ImageWidth() *
                                    cam->ImageHeight());

  // Publish realsense infrared stream
  pub->Publish(msg);
}

/////////////////////////////////////////////////
void RealSensePlugin::OnNewDepthFrame() {
  // Get Depth Map dimensions
  unsigned int imageSize =
      this->depthCam->ImageWidth() * this->depthCam->ImageHeight();

  // Instantiate message
  msgs::ImageStamped msg;

  // Convert Float depth data to RealSense depth data
  const float *depthDataFloat = this->depthCam->DepthData();
  for (unsigned int i = 0; i < imageSize; ++i) {
    // Check clipping and overflow
    if (depthDataFloat[i] < rangeMinDepth_ ||
        depthDataFloat[i] > rangeMaxDepth_ ||
        depthDataFloat[i] > DEPTH_SCALE_M * UINT16_MAX ||
        depthDataFloat[i] < 0) {
      this->depthMap[i] = 0;
    } else {
      this->depthMap[i] = (uint16_t)(depthDataFloat[i] / DEPTH_SCALE_M);
    }
  }

  // Pack realsense scaled depth map
  msgs::Set(msg.mutable_time(), this->world->SimTime());
  msg.mutable_image()->set_width(this->depthCam->ImageWidth());
  msg.mutable_image()->set_height(this->depthCam->ImageHeight());
  msg.mutable_image()->set_pixel_format(common::Image::L_INT16);
  msg.mutable_image()->set_step(this->depthCam->ImageWidth() *
                                this->depthCam->ImageDepth());
  msg.mutable_image()->set_data(this->depthMap.data(),
                                sizeof(*this->depthMap.data()) * imageSize);

  // Publish realsense scaled depth map
  this->depthPub->Publish(msg);
}

/////////////////////////////////////////////////
void RealSensePlugin::OnUpdate() {
  if (streamsInitialized_ || !this->world || !this->rsModel) {
    return;
  }
  const double now = this->world->SimTime().Double();
  if (now < nextRetrySimTimeSec_) {
    return;
  }
  nextRetrySimTimeSec_ = now + sensorRetryIntervalSec_;

  sensors::SensorManager *smanager = sensors::SensorManager::Instance();
  const std::string model_name = this->rsModel->GetName();
  auto belongsToModel = [&](const sensors::SensorPtr &_sensor) -> bool {
    if (!_sensor) return false;
    return _sensor->ParentName().find(model_name) != std::string::npos ||
           _sensor->ScopedName().find(model_name + "::") != std::string::npos;
  };
  auto hasToken = [](const std::string &a, const std::string &b, const std::string &t) -> bool {
    return a.find(t) != std::string::npos || b.find(t) != std::string::npos;
  };

  auto sensors = smanager->GetSensors();
  for (const auto &sensor : sensors) {
    if (!belongsToModel(sensor)) {
      continue;
    }
    const std::string n = sensor->Name();
    const std::string s = sensor->ScopedName();
    if (!hasToken(n, s, this->prefix)) {
      continue;
    }
    if (!this->depthCam) {
      auto depth = std::dynamic_pointer_cast<sensors::DepthCameraSensor>(sensor);
      if (depth && hasToken(n, s, "depth")) {
        this->depthCam = depth->DepthCamera();
      }
    }
    if (!this->colorCam) {
      auto cam = std::dynamic_pointer_cast<sensors::CameraSensor>(sensor);
      if (cam && hasToken(n, s, "color")) {
        this->colorCam = cam->Camera();
      }
    }
    if (!this->ired1Cam) {
      auto cam = std::dynamic_pointer_cast<sensors::CameraSensor>(sensor);
      if (cam && hasToken(n, s, "ired1")) {
        this->ired1Cam = cam->Camera();
      }
    }
    if (!this->ired2Cam) {
      auto cam = std::dynamic_pointer_cast<sensors::CameraSensor>(sensor);
      if (cam && hasToken(n, s, "ired2")) {
        this->ired2Cam = cam->Camera();
      }
    }
  }
  const bool require_depth = pointCloud_ || depthUpdateRate_ > 0.0;
  if (!this->colorCam || (require_depth && !this->depthCam)) {
    std::cout << "RealSensePlugin: retry waiting model=" << model_name
              << " prefix=" << this->prefix
              << " color=" << (this->colorCam ? "ok" : "missing")
              << " depth=" << (this->depthCam ? "ok" : "missing")
              << std::endl;
    return;
  }
  SetupStreams();
}
