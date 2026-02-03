
from psychic.physical_sindy_intent_inference_ROS_class import Psychic
import rospy
from geometry_msgs.msg import PointStamped, PoseStamped
from std_msgs.msg import Float32MultiArray, Header
from nav_msgs.msg import Path, OccupancyGrid
from sensor_msgs.msg import PointCloud2, PointField
import sensor_msgs.point_cloud2 as pc2
import time


class Psychic_node(object):
	def __init__(self):
		# setup early ros params needed for the Psychic class
		rospy.init_node("psychic_infer_node")

		self.frame_id = rospy.get_param("~frame_id","map")
		self.grid_resolution = rospy.get_param("~grid_resolution",0.02)
		self.prediction_horizon = rospy.get_param("~prediction_horizon",2)
		self.reachability_horizon = rospy.get_param("~reachability_horizon",4)
		self.work_space_limits = rospy.get_param("~bounds",{"x": [-0.1, 0.7], "y": [-0.7, 0.1], "z": [-0.1, 0.7]})
		self.last_traj = 0
		# Now we run the main class with the parameters we need.
		self.psychic_sindy = Psychic(self.frame_id,self.grid_resolution,self.prediction_horizon,self.reachability_horizon,self.work_space_limits)

		# TODO adding rotational aspect
		self.pub_detect_goal = rospy.Publisher("~goal_detection",PoseStamped,queue_size=10)
		self.pub_disco_goal = rospy.Publisher("~goal_discovery",PoseStamped,queue_size=10)

		# TODO better msgs than sensor_msgs/PointCloud2? I kinda want them to stack maps so it is only 1 message getting sent...

		self.pub_reach_pred_maps = rospy.Publisher("~probability_maps",PointCloud2,queue_size=1,latch=True)

		self.pub_predict_traj_disco = rospy.Publisher("~predicted_trajectory_disc",Path,queue_size=1,latch=True)
		self.pub_predict_traj_det = rospy.Publisher("~predicted_trajectory_det",Path,queue_size=1,latch=True)
		#self.pub_KM_terms = rospy.Publisher("predicted_KM_terms",Float32MultiArray,queue_size=1,latch=True)
		#self.pub_dynamic_equations = rospy.Publisher("predicted_dynamic_eqs",Float32MultiArray,queue_size=1,latch=True)
		#self.pub_dynamics_forward_1step = rospy.Publisher("predicted_dynamic_1step",Float32MultiArray,queue_size=1,latch=True)

		self.sub_hand_features = rospy.Subscriber("hand_features", PoseStamped, self.pose_human_hand_cb, queue_size=10)
		self.sub_known_targets = rospy.Subscriber("seen_goals", Float32MultiArray, self.seen_goals_cb, queue_size=10)

		# This is a dirty way to get forced asychronous looping. 
		# Might need to change this or let them be adjustabe in the future with rosparams.
		# Might be better as server calls or action_lib commands. 
		# Not sure, need to decide after deployment/system integration with prior stuff.

		self.timer_goal = rospy.Timer(rospy.Duration(0.05), self.publish_goals)
		self.timer_models = rospy.Timer(rospy.Duration(0.5), self.fit_models)
		self.timer_disc_map = rospy.Timer(rospy.Duration(0.01), self.build_disc_maps)
		self.timer_det_map = rospy.Timer(rospy.Duration(0.01), self.build_det_maps)
		self.timer_maps = rospy.Timer(rospy.Duration(0.1), self.publish_maps)
		self.timer_MAP_traj = rospy.Timer(rospy.Duration(0.1), self.publish_map_traj)
		# this one is only needed for the demo

	# call back for hand pose data
	# in the future full system setup add the reset param as a button in rqt_config
	def pose_human_hand_cb(self,msg):
		check=rospy.get_param("/psychic_infer_node/reset_pose_vector",0)
		if check != self.last_traj:
			self.psychic_sindy.reset_pose_vectors()
			self.last_traj = check
			print("Reset pose with trajectory")

		self.psychic_sindy.update_pose_vector(msg)
	
	# call back for identified goals
	def seen_goals_cb(self,msg):
		check=rospy.get_param("~/reset_goal_vector",False)
		if check == True:
			self.psychic_sindy.reset_goals()

		self.psychic_sindy.update_identified_goals(msg)

	# main publisher for goal states of a person based on seen/known goals
	# basically just "get" commands, then convert to ROS msgs, then publish.
	def publish_goals(self, event):
		now = rospy.Time.now()

		p1 = self.psychic_sindy.get_detection_goal()
		p2 = self.psychic_sindy.get_discovery_goal()

		self.pub_detect_goal.publish(self.make_point_msg(p1, now))
		self.pub_disco_goal.publish(self.make_point_msg(p2, now))
	
	# converts a single numpy array to ROS msgs
	def make_point_msg(self,point,time_val):
		msg = PoseStamped()
		msg.header.stamp = time_val 
		msg.header.frame_id = self.frame_id
		msg.pose.position.x = float(point[0])
		msg.pose.position.y = float(point[1])
		msg.pose.position.z = float(point[2])
		msg.pose.orientation.w = 1.0
		return msg
	
	# "get" commands then converts the points to a PointCloud2 msg for each method to then 
	def publish_maps(self,event):
		now = rospy.Time.now()
		self.make_maps_a_point_cloud_msg_and_publish(self.psychic_sindy.get_reachability_and_prediction_maps_as_points_list(),now)

	# converts a list of points that has x,y,z locations, and different goal methods to a single ROS msgs
	def make_maps_a_point_cloud_msg_and_publish(self,points,time_val):
		fields = [
			PointField('x',  0,  PointField.FLOAT32, 1),
			PointField('y',  4,  PointField.FLOAT32, 1),
			PointField('z',  8,  PointField.FLOAT32, 1),
			PointField('Reachability_det', 12, PointField.FLOAT32, 1),
			PointField('Reachability_disc', 16, PointField.FLOAT32, 1),
			PointField('Prediction_det', 20, PointField.FLOAT32, 1),
			PointField('Prediction_disc', 24, PointField.FLOAT32, 1),
		]

		msg = pc2.create_cloud(
    		header=Header(frame_id="map",stamp=time_val),
    		fields=fields,
    		points=points
		)

		self.pub_reach_pred_maps.publish(msg)

	# This is the publisher for taking the max voxel for each increment along the entire time dimension for the reachability sets.
	def publish_map_traj(self,event):
		now = rospy.Time.now().to_sec()
		disc_traj,det_traj=self.psychic_sindy.get_predicted_trajectory_from_maps()
		self.pub_predict_traj_disco.publish(self.make_trajectory_path_msg(disc_traj,now))
		self.pub_predict_traj_det.publish(self.make_trajectory_path_msg(det_traj,now))

	def make_trajectory_path_msg(self,traj,time_val):
		path = Path()
		path.header.stamp = rospy.Time.from_sec(float(time_val))
		path.header.frame_id =self.frame_id
		poses = []
		for x,y,z,t in traj:
			ps = PoseStamped()
			ps.header.frame_id = self.frame_id
			ps.header.stamp = rospy.Time.from_sec(float(time_val+t)) 
			ps.pose.position.x = float(x)
			ps.pose.position.y = float(y)
			ps.pose.position.z = float(z)
			ps.pose.orientation.w = 1.0  # identity orientation
			poses.append(ps)
		path.poses = poses
		return path
	
	# these three are required to ensure we asynchronously:
	# 1) model fit the sindy regression,
	# 2) build the reachability set for discovery mode
	# 3) build the reachability set for detection mode 

	def fit_models(self,event):
		self.psychic_sindy.run_psychic_model_fit()
	
	def build_disc_maps(self,event):
		self.psychic_sindy.run_psychic_reachability_set_disc()
		
	def build_det_maps(self,event):
		self.psychic_sindy.run_psychic_reachability_set_det()
		
	

if __name__ == "__main__":
    try:
        ros_psych_node=Psychic_node()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass