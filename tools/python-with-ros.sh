#!/bin/bash
# Python of this project with Gazebo's paths loaded, for the VS Code debugger
# (.vscode/launch.json). In a terminal, load both by hand (docs/11_commands.md).
project="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ros=/opt/ros/jazzy/setup.bash
# Loading ROS again would only repeat the paths.
if [ -z "$ROS_DISTRO" ] && [ -f "$ros" ]; then
  source "$ros"
fi
exec "$project/.venv/bin/python" "$@"
