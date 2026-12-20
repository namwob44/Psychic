# Psychic (ICRA 2026): SINDy jump-drift-diffusion intent inference, ROS 1 Noetic package.
#
# ROS Noetic comes from RoboStack (conda-forge) with Python 3.11, because the pinned
# pysindy commit (a064736) needs numpy>=2 (Python >= 3.9) and scikit-learn 1.7.0 needs
# Python >= 3.10, and CMakeLists.txt asks for CMake >= 4.1.2; Ubuntu's ros:noetic has
# Python 3.8 and CMake 3.16. CPU only.
#
# Build:
#   docker build --progress=plain -t osrr/namwob44__psychic:demo .
# Run the headless demo (authors' launch on the bundled trial + offline evaluation):
#   docker run --rm osrr/namwob44__psychic:demo
# Environment: DEMO_PASSES [1] passes of the bundled trajectory through the ROS node;
#   DEMO_OUT [temporary dir] output folder; DEMO_SKIP_ROS / DEMO_SKIP_OFFLINE [0].
FROM mambaorg/micromamba:1.5.10-jammy

ARG MAMBA_DOCKERFILE_ACTIVATE=1
RUN micromamba install -y -n base -c robostack-staging -c conda-forge \
        python=3.11 ros-noetic-ros-core ros-noetic-geometry-msgs ros-noetic-nav-msgs \
        ros-noetic-sensor-msgs ros-noetic-std-msgs ros-noetic-catkin \
        cmake=4.1 make cxx-compiler c-compiler git pip \
    && micromamba clean -a -y

# Versions from the README; numpy>=2 is required by that pysindy commit (pure-Python rospy
# and sensor_msgs.point_cloud2 work with it).
RUN pip install --no-cache-dir \
        "git+https://github.com/dynamicslab/pysindy.git@a0647363d2148c5bcd4fa266feee7c620d9a58af" \
        scikit-learn==1.7.0 "numpy>=2,<2.3" scipy pandas matplotlib

ENV CATKIN_WS=/home/mambauser/catkin_ws
COPY --chown=mambauser:mambauser psychic_ros ${CATKIN_WS}/src/psychic_ros
COPY --chown=mambauser:mambauser docker ${CATKIN_WS}/src/psychic_demo_files
WORKDIR ${CATKIN_WS}
RUN bash -c "\
        catkin_make -j3 -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DPYTHON_EXECUTABLE=/opt/conda/bin/python"

ENV MPLBACKEND=Agg ROSCONSOLE_STDOUT_LINE_BUFFERED=1 PYTHONUNBUFFERED=1 MAKEFLAGS=-j3
USER mambauser
ENTRYPOINT ["/usr/local/bin/_entrypoint.sh"]
CMD ["bash", "/home/mambauser/catkin_ws/src/psychic_demo_files/demo/run_demo.bash"]
