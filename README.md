# Welcome to Psychic! [ICRA 2026 submission!]

This is a teleoperation intent inferencing ROS Package.
We focus on using structured ML to approximate and predict how operators' want to move in real-time.
The benefit of our strategy is the light weight framework that allows for a probablisitic approach in approximating where and how an operator is navigating toward an inferred goal. This is the first of a larger suite of open-source intent inference tools for teleoperation, shared control, and model-based control (RL and MPC frameworks) which will be rolling out in collaboration with Intelligent Robotics and Systems Lab at Colorado School of Mines, and my future lab coming soon.

If you use our package or find it helpful, please cite us below! The more people that know of this work the more we can continue to prioritize support for the community with these open-source package/tools! 

[Bowman, M., & Zhang, X. (2025). Human Motion Intent Inferencing in Teleoperation Through a SINDy Paradigm. In 2026 IEEE International Conference on Robotics and Automation (ICRA) (pp. 1902-1909). IEEE.](https://ieeexplore.ieee.org/abstract/document/11696246) 
or access to the [preprint is arXiv preprint arXiv:2511.08377.](https://arxiv.org/abs/2511.08377)

Also we would strongly encourage supporting the community over at [pySINDy](https://pysindy.readthedocs.io/en/latest/#) for their amazing opensource tools. 

## Stay tuned and coming soon:
0) tutorial and guide on how to use the ROS topics.
1) ROS package improvements and new approaches for outputing model-based approximations.
2) Examples for use in Model-Based Control
3) Extensions for rotational information
4) Custom candidate and domain knowledge for SINDy library
5) Exploring "Jumpy" vs "Diffusive" operator behavior.
6) Extensions to inter-dependent dimensions in motion.

## dependencies and installation needed:
we rely on the following packages (config and yaml files for conda environments will be available soon):
pysindy, sklearn, math, numpy,

1) Please install dependencies with: pip install package_name
2) for pysindy we use:
```bash
pip install git+https://github.com/dynamicslab/pysindy.git@a064736
```
4) this version requires we use scikit:
```bash
 pip install scikit-learn==1.7.0
```
5) Afterwards use the following command in your catkin_ws/src/ folder:
```bash
git clone https://github.com/namwob44/Psychic
```
6) then perform:
``` bash
catkin_make -DCMAKE_POLICY_VERSION_MINIMUM=3.5
```

## running the nodes and topics we expect and use:
use the following line to run our example node, custom with a single csv trial from an experiment.
```bash
roslaunch psychic_ros psychic_example.launch
```


