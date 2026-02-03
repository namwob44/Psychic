
import os
import csv

from pathlib import Path
import pandas as pd
import numpy as np

from psychic.read_traj_files import GetTrajectoryData
import rospy
from geometry_msgs.msg import PointStamped, PoseStamped
from std_msgs.msg import Float32MultiArray, MultiArrayDimension
from nav_msgs.msg import Path, OccupancyGrid



class psychic_test_node(object):
	def __init__(self):
		# setup early ros params needed for the Psychic class
		rospy.init_node("psychic_data_repeater_node")

		self.pub_hand_features = rospy.Publisher("hand_features", PoseStamped, queue_size=1)
		self.pub_known_targets = rospy.Publisher("seen_goals", Float32MultiArray,queue_size=1)
		self.reset_param = False #rospy.get_param("/psychic_infer_node/reset_pose_vector",False)
		print(os.path.dirname(os.path.realpath(__file__)))
		filter_directory = os.path.dirname(os.path.realpath(__file__)) + "/../src/psychic/test_subject_data/"
		# Get a trajectory to try out!
		filter_splits = GetTrajectoryData(base_path=filter_directory,threshold=5)
		filter_splits.process_folders()
		seg1, _, _ = filter_splits.results['subject_data']['WE_Trial2.csv']
		_,idx_to_use = np.unique(seg1[:,:3],axis=0,return_index=True)
		self.goal_mat = seg1[np.sort(idx_to_use),:3]
		print(self.goal_mat)
		self.current_pose = seg1[:,3:6]
		self.counter = 0
		self.traj_counter = 0
		self.counter_max = seg1.shape[0]
		print(self.counter_max)
		self.timer = rospy.Timer(rospy.Duration(0.05), self.publish_outputs)

	def make_point_msg(self,point,time_val):
		msg = PoseStamped()
		msg.header.stamp = time_val
		msg.header.frame_id= "map"
		msg.pose.position.x = float(point[0])
		msg.pose.position.y = float(point[1])
		msg.pose.position.z = float(point[2])
		msg.pose.orientation.w = 1.0
		return msg

	def make_goal_float_msg(self,data,now):
		seen_goals_msg = Float32MultiArray()
		rows, cols = data.shape
		seen_goals_msg.layout.dim = [
		MultiArrayDimension(label="rows", size=rows, stride=rows * cols),
		MultiArrayDimension(label="cols", size=cols, stride=cols),
		]
		seen_goals_msg.layout.data_offset = 0
		seen_goals_msg.data = data.astype(np.float32).flatten().tolist()
		return seen_goals_msg

	def publish_outputs(self, event):
		now = rospy.Time.now()
		# we are going to force a looping of the two goal trajectory we use in the paper, with de-identified subject info.
		if self.counter < self.counter_max:
			p1 = self.current_pose[self.counter,:]
			self.pub_hand_features.publish(self.make_point_msg(p1, now))
			self.counter=self.counter + 1
			rospy.set_param("/psychic_infer_node/reset_pose_vector",self.traj_counter)
		else:
			self.counter = 0
			self.traj_counter = self.traj_counter + 1
			rospy.set_param("/psychic_infer_node/reset_pose_vector",self.traj_counter)
			print("reset pose from data repeater")
		self.pub_known_targets.publish(self.make_goal_float_msg(self.goal_mat, now))


if __name__ == "__main__":
    try:
        ros_psych_test_node=psychic_test_node()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass