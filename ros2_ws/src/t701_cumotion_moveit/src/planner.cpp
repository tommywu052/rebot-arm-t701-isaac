#include <moveit/planning_interface/planning_interface.h>
#include <moveit/planning_scene/planning_scene.h>
#include <moveit/robot_trajectory/robot_trajectory.h>
#include <moveit/robot_state/attached_body.h>
#include <geometric_shapes/shapes.h>
#include <pluginlib/class_list_macros.hpp>
#include <nlohmann/json.hpp>
#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <stdexcept>

using json = nlohmann::json;
namespace t701 {
json rpc(const json& request) {
  const char* address = std::getenv("T701_CUMOTION_HOST");
  if (!address) throw std::runtime_error("T701_CUMOTION_HOST is unset");
  int fd = socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) throw std::runtime_error("Cannot create cuMotion socket");
  struct Close { int fd; ~Close(){ close(fd); } } close_socket{fd};
  timeval timeout{30, 0};
  setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
  setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));
  sockaddr_in endpoint{};
  endpoint.sin_family = AF_INET;
  endpoint.sin_port = htons(18704);
  inet_pton(AF_INET, address, &endpoint.sin_addr);
  if (connect(fd, reinterpret_cast<sockaddr*>(&endpoint), sizeof(endpoint)))
    throw std::runtime_error("Independent cuMotion service unavailable");
  std::string payload = request.dump() + "\n";
  size_t sent = 0;
  while (sent < payload.size()) {
    auto count = send(fd, payload.data()+sent, payload.size()-sent, MSG_NOSIGNAL);
    if (count <= 0) throw std::runtime_error("cuMotion socket send failed");
    sent += count;
  }
  std::string response;
  char buffer[4096];
  while (response.find('\n') == std::string::npos) {
    auto count = recv(fd, buffer, sizeof(buffer), 0);
    if (count <= 0 || response.size() > 16*1024*1024) throw std::runtime_error("cuMotion receive failed");
    response.append(buffer, count);
  }
  auto result = json::parse(response);
  if (!result.at("ok").get<bool>()) throw std::runtime_error(result.at("error").get<std::string>());
  return result.at("result");
}

class Context : public planning_interface::PlanningContext {
 public:
  Context(const moveit::core::RobotModelConstPtr& model, const std::string& group)
    : PlanningContext("t701_standalone_cumotion", group), model_(model) {}
  bool solve(planning_interface::MotionPlanResponse& result) override {
    auto began = std::chrono::steady_clock::now();
    result.error_code_.val = moveit_msgs::msg::MoveItErrorCodes::PLANNING_FAILED;
    try {
      const auto* group = model_->getJointModelGroup(group_);
      const auto& names = group->getVariableNames();
      moveit::core::RobotState start(planning_scene_->getCurrentState());
      start.setVariablePositions(request_.start_state.joint_state.name, request_.start_state.joint_state.position);
      start.update();
      std::vector<double> q, target;
      for (const auto& name : names) {
        q.push_back(start.getVariablePosition(name));
        bool found = false;
        for (const auto& constraint : request_.goal_constraints.at(0).joint_constraints) {
          if (constraint.joint_name == name) { target.push_back(constraint.position); found = true; break; }
        }
        if (!found) throw std::runtime_error("cuMotion adapter requires complete joint targets");
      }
      std::vector<double> lower,upper;
      for (const auto& name:names) {
        const auto& bounds=model_->getVariableBounds(name);
        double lo=bounds.min_position_,hi=bounds.max_position_;
        for (const auto& constraint:request_.path_constraints.joint_constraints) {
          if (constraint.joint_name==name) {
            lo=std::max(lo,constraint.position-constraint.tolerance_below);
            hi=std::min(hi,constraint.position+constraint.tolerance_above);
          }
        }
        lower.push_back(lo);upper.push_back(hi);
      }
      if (!planning_scene_->isStateValid(start, request_.path_constraints, group_))
        throw std::runtime_error("Invalid cuMotion start state");
      moveit::core::RobotState goal(start);
      goal.setJointGroupPositions(group, target);
      goal.update();
      if (!planning_scene_->isStateValid(goal, request_.path_constraints, group_))
        throw std::runtime_error("Invalid cuMotion target state");
      json obstacles = json::array();
      for (const auto& id : planning_scene_->getWorld()->getObjectIds()) {
        auto object = planning_scene_->getWorld()->getObject(id);
        for (size_t i=0; i<object->shapes_.size(); ++i) {
          if (object->shapes_[i]->type != shapes::BOX) throw std::runtime_error("Unsupported world shape");
          const auto* box = static_cast<const shapes::Box*>(object->shapes_[i].get());
          const auto& pose = object->global_shape_poses_[i];
          json rotation = json::array();
          for (int r=0; r<3; ++r) rotation.push_back({pose.linear()(r,0), pose.linear()(r,1), pose.linear()(r,2)});
          obstacles.push_back({{"id", id}, {"size", {box->size[0], box->size[1], box->size[2]}},
            {"position", {pose.translation().x(), pose.translation().y(), pose.translation().z()}}, {"rotation", rotation}});
        }
      }
      std::vector<const moveit::core::AttachedBody*> attached;
      start.getAttachedBodies(attached);
      json payloads = json::array();
      for (const auto* body : attached) payloads.push_back(body->getName());
      static std::atomic<unsigned long> sequence{0};
      auto native = rpc({{"op","plan"}, {"id",++sequence}, {"start",q}, {"target",target},
                         {"obstacles",obstacles}, {"attached_payloads",payloads},
                         {"position_lower",lower},{"position_upper",upper}});
      if (!native.at("success").get<bool>()) throw std::runtime_error("Native cuMotion: " + native.at("status").get<std::string>());
      auto points = native.at("path").get<std::vector<std::vector<double>>>();
      auto trajectory = std::make_shared<robot_trajectory::RobotTrajectory>(model_, group_);
      std::vector<double> previous = q;
      for (size_t i=0; i<points.size(); ++i) {
        if (points[i].size()!=names.size()) throw std::runtime_error("cuMotion dimension mismatch");
        double distance=0;
        for (size_t j=0; j<names.size(); ++j) distance=std::max(distance,std::abs(points[i][j]-previous[j]));
        int samples=std::max(1,static_cast<int>(std::ceil(distance/.003)));
        for (int k=1; k<=samples; ++k) {
          if (terminated_) throw std::runtime_error("Planning terminated");
          std::vector<double> current(names.size());
          for (size_t j=0; j<names.size(); ++j) current[j]=previous[j]+(points[i][j]-previous[j])*k/samples;
          moveit::core::RobotState state(start);
          state.setJointGroupPositions(group, current);
          state.update();
          if (!planning_scene_->isStateValid(state, request_.path_constraints, group_))
            throw std::runtime_error("cuMotion path rejected by full-mesh MoveIt validation");
          trajectory->addSuffixWayPoint(state, .01);
        }
        previous=points[i];
      }
      result.trajectory_=trajectory;
      result.error_code_.val=moveit_msgs::msg::MoveItErrorCodes::SUCCESS;
    } catch (const std::exception& error) {
      RCLCPP_ERROR(rclcpp::get_logger("t701_cumotion_adapter"), "%s", error.what());
    }
    result.planning_time_=std::chrono::duration<double>(std::chrono::steady_clock::now()-began).count();
    return result.error_code_.val == moveit_msgs::msg::MoveItErrorCodes::SUCCESS;
  }
  bool solve(planning_interface::MotionPlanDetailedResponse& detailed) override {
    planning_interface::MotionPlanResponse simple;
    bool success=solve(simple);
    detailed.error_code_=simple.error_code_;
    detailed.trajectory_.push_back(simple.trajectory_);
    detailed.processing_time_.push_back(simple.planning_time_);
    detailed.description_.push_back("Independent NVIDIA cuMotion GPU + MoveIt mesh validation");
    return success;
  }
  bool terminate() override { terminated_=true; return true; }
  void clear() override { terminated_=false; }
 private:
  moveit::core::RobotModelConstPtr model_;
  std::atomic<bool> terminated_{false};
};

class StandalonePlanner : public planning_interface::PlannerManager {
 public:
  bool initialize(const moveit::core::RobotModelConstPtr& model, const rclcpp::Node::SharedPtr&, const std::string&) override {
    model_=model; return true;
  }
  std::string getDescription() const override { return "NVIDIA cuMotion standalone GPU (T701 project adapter)"; }
  void getPlanningAlgorithms(std::vector<std::string>& algorithms) const override { algorithms={"TrajectoryOptimizer"}; }
  void setPlannerConfigurations(const planning_interface::PlannerConfigurationMap& settings) override { config_settings_=settings; }
  bool canServiceRequest(const planning_interface::MotionPlanRequest& request) const override {
    return request.group_name=="both_arms" && !request.goal_constraints.empty() &&
           request.goal_constraints[0].joint_constraints.size()==14;
  }
  planning_interface::PlanningContextPtr getPlanningContext(const planning_scene::PlanningSceneConstPtr& scene,
      const planning_interface::MotionPlanRequest& request, moveit_msgs::msg::MoveItErrorCodes& error) const override {
    if (!canServiceRequest(request)) { error.val=moveit_msgs::msg::MoveItErrorCodes::INVALID_GROUP_NAME; return {}; }
    auto context=std::make_shared<Context>(model_,request.group_name);
    context->setPlanningScene(scene);
    context->setMotionPlanRequest(request);
    error.val=moveit_msgs::msg::MoveItErrorCodes::SUCCESS;
    return context;
  }
 private:
  moveit::core::RobotModelConstPtr model_;
};
}
PLUGINLIB_EXPORT_CLASS(t701::StandalonePlanner, planning_interface::PlannerManager)
