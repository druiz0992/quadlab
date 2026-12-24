// RobotlabBodyWrench: hold the newest force and torque on a link.
//
// Python computes body drag and wing forces and publishes them once per
// period. Gazebo's own ApplyLinkWrench keeps every persistent message it
// ever received and adds them all up in each step, so a flight gets slower
// and slower. This plugin keeps only the newest message per link.
//
// Topic /robotlab/body_wrench, gz.msgs.EntityWrench: entity.name is the
// scoped link name (drone::base_link); force (N) and torque (N m) are in
// world axes and act at the link origin in every step until the next
// message. force_offset is ignored. With the lockstep plugin a message sent
// before the grant acts from the first step of the period.

#include <iostream>
#include <map>
#include <mutex>
#include <string>

#include <gz/msgs/entity_wrench.pb.h>
#include <gz/math/Vector3.hh>
#include <gz/plugin/Register.hh>
#include <gz/sim/Link.hh>
#include <gz/sim/System.hh>
#include <gz/sim/Util.hh>
#include <gz/sim/components/Link.hh>
#include <gz/transport/Node.hh>

namespace robotlab
{
class BodyWrench : public gz::sim::System,
                   public gz::sim::ISystemConfigure,
                   public gz::sim::ISystemPreUpdate
{
public:
  void Configure(const gz::sim::Entity &,
                 const std::shared_ptr<const sdf::Element> &,
                 gz::sim::EntityComponentManager &,
                 gz::sim::EventManager &) override
  {
    this->node.Subscribe("/robotlab/body_wrench", &BodyWrench::OnWrench, this);
  }

  void PreUpdate(const gz::sim::UpdateInfo &_info,
                 gz::sim::EntityComponentManager &_ecm) override
  {
    if (_info.paused)
      return;
    std::lock_guard<std::mutex> lock(this->mutex);
    for (auto &[name, held] : this->wrenches)
    {
      if (held.link == gz::sim::kNullEntity)
        held.link = FindLink(name, _ecm);
      if (held.link != gz::sim::kNullEntity)
        gz::sim::Link(held.link).AddWorldWrench(_ecm, held.force, held.torque);
      else if (!held.reported)
      {
        std::cerr << "[robotlab::BodyWrench] no link " << name << std::endl;
        held.reported = true;
      }
    }
  }

private:
  struct Held
  {
    gz::math::Vector3d force;
    gz::math::Vector3d torque;
    gz::sim::Entity link{gz::sim::kNullEntity};
    bool reported{false};
  };

  static gz::sim::Entity FindLink(const std::string &_name,
                                  const gz::sim::EntityComponentManager &_ecm)
  {
    for (const auto entity : gz::sim::entitiesFromScopedName(_name, _ecm))
      if (_ecm.Component<gz::sim::components::Link>(entity) != nullptr)
        return entity;
    return gz::sim::kNullEntity;
  }

  void OnWrench(const gz::msgs::EntityWrench &_msg)
  {
    std::lock_guard<std::mutex> lock(this->mutex);
    Held &held = this->wrenches[_msg.entity().name()];
    const auto &wrench = _msg.wrench();
    held.force.Set(wrench.force().x(), wrench.force().y(), wrench.force().z());
    held.torque.Set(wrench.torque().x(), wrench.torque().y(),
                    wrench.torque().z());
  }

  gz::transport::Node node;
  std::mutex mutex;
  std::map<std::string, Held> wrenches;
};
}  // namespace robotlab

GZ_ADD_PLUGIN(robotlab::BodyWrench, gz::sim::System,
              robotlab::BodyWrench::ISystemConfigure,
              robotlab::BodyWrench::ISystemPreUpdate)
GZ_ADD_PLUGIN_ALIAS(robotlab::BodyWrench, "robotlab::BodyWrench")
