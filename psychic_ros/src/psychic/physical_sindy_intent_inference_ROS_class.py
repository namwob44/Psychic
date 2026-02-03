import numpy as np
import math
from math import factorial
import time
import pysindy as ps
from pysindy.feature_library import CustomLibrary#, GeneralizedLibrary, IdentityLibrary, PolynomialLibrary

from scipy.stats import norm
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
import scipy.signal as sig
from scipy.special import erf
from scipy.stats import skew

from sklearn.mixture import GaussianMixture
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.pyplot as plt

import rospy
from std_msgs.msg import Float32MultiArray
from geometry_msgs.msg import PoseStamped 
from threading import Lock
from concurrent.futures import ThreadPoolExecutor
import os
from dataclasses import dataclass
from typing import Optional
# We are introducing SINDY library to this we will need to use their docs. 
# They recommend we use TrappingSR3 optimizer since we want energy preserving models?
# I think we will try to GeneralizedLibrary first before we try to do like WeakPDELibrary or spatial based ones.
# Our shit is independent motions so I think we might be able to get away without more complex models
# Rotation is ignored for now since we have to introduce constraints on rotation bounds, comfort, and manipulability.
# We might be able to just do all 3 in parallel since I am assuming motion is decoupled.
# I think it will speed up optimization since I am cutting matrices down a ton!



""" TODO:
	1) grab equations, and forward step them toward goals.
"""

# some helper data structs and scalars for the in house jump-drift-diffusion pdf calcs.

_INV_SQRT_2PI = np.float32(1.0 / np.sqrt(2.0 * np.pi))
@dataclass
class PsychicGoalState:
	stamp: float=np.nan
	D1: np.ndarray=None
	D2: np.ndarray=None
	M2: np.ndarray=None
	lambda_jump: np.ndarray=None
	g_mid: np.ndarray=None
	g_closest: np.ndarray=None
	dim_goals: np.ndarray=None

@dataclass
class PsychicModelState:
	stamp: float=np.nan
	dim_goals: np.ndarray=None
	drift_model_det: Optional[ps.SINDy] = None
	drift_model_det_coefficients: Optional[np.ndarray] = None
	drift_model_det_feature_names: Optional[list[str]] = None
	drift_model_disc: Optional[ps.SINDy] = None
	drift_model_disc_coefficients: Optional[np.ndarray] = None
	drift_model_disc_feature_names: Optional[list[str]] = None
	diff_model_det: Optional[ps.SINDy] = None
	diff_model_det_coefficients: Optional[np.ndarray] = None
	diff_model_det_feature_names: Optional[list[str]] = None
	diff_model_disc: Optional[ps.SINDy] = None
	diff_model_disc_coefficients: Optional[np.ndarray] = None
	diff_model_disc_feature_names: Optional[list[str]] = None
	jump_model_det: Optional[ps.SINDy] = None
	jump_model_det_coefficients: Optional[np.ndarray] = None
	jump_model_det_feature_names: Optional[list[str]] = None
	jump_model_disc: Optional[ps.SINDy] = None
	jump_model_disc_coefficients: Optional[np.ndarray] = None
	jump_model_disc_feature_names: Optional[list[str]] = None
	jump_diff_model_det: Optional[ps.SINDy] = None
	jump_diff_model_det_coefficients: Optional[np.ndarray] = None
	jump_diff_model_det_feature_names: Optional[list[str]] = None
	jump_diff_model_disc: Optional[ps.SINDy] = None
	jump_diff_model_disc_coefficients: Optional[np.ndarray] = None
	jump_diff_model_disc_feature_names: Optional[list[str]] = None

# Main class
class Psychic:

	def __init__(self,frame_id,grid_resolution,prediction_horizon,reachability_horizon,work_space_bounds):
		# leave frame_id for future things, not used right now...
		self.frame_id  = frame_id


		# let's build our meshes for the workspace.
		self.grid_resolution = grid_resolution

		x_grid_size = math.ceil((np.max(work_space_bounds["x"])-np.min(work_space_bounds["x"]))/grid_resolution)
		y_grid_size = math.ceil((np.max(work_space_bounds["y"])-np.min(work_space_bounds["y"]))/grid_resolution)
		z_grid_size = math.ceil((np.max(work_space_bounds["z"])-np.min(work_space_bounds["z"]))/grid_resolution)
		dt_grid_size = math.ceil(reachability_horizon/0.1)
		dt_grid_line = np.linspace(0.000001,reachability_horizon,dt_grid_size)

		self.X_mesh,self.Y_mesh,self.Z_mesh,self.dt_mesh = np.meshgrid(np.linspace(work_space_bounds["x"][0],work_space_bounds["x"][1],x_grid_size),
			np.linspace(work_space_bounds["y"][0],work_space_bounds["y"][1],y_grid_size),
			np.linspace(work_space_bounds["z"][0],work_space_bounds["z"][1],z_grid_size),
			dt_grid_line,indexing = "ij")

		# time to find the closest point in the reachability for the prediction cut.
		self.prediction_horizon_idx=np.argmin(np.abs(dt_grid_line-prediction_horizon))

		# thresholds to ignore some voxels when displaying
		self.log_threshold = np.log(1/((float(x_grid_size*dt_grid_size*z_grid_size*y_grid_size))**3))
		self.reshape_size_voxel = (x_grid_size,y_grid_size,z_grid_size)
		
		# main variables we want to store in class
		self.Sindy_prob_over_dimensions_det = np.ones((x_grid_size,y_grid_size,z_grid_size,len(dt_grid_line)),dtype=np.float32)
		self.Sindy_prob_over_dimensions_disc = np.ones((x_grid_size,y_grid_size,z_grid_size,len(dt_grid_line)),dtype=np.float32)
		self.known_goals = []
		self.known_goal_set = set()
		self.Xt_rows = []     # list of [x, y, z]
		self.t_vector = []   # list of t
		self.g_det =[0,0,0]
		self.g_disc =[0,0.2,0]
		# helpful locks to limit some run time disconnected data.
		self.poselock = Lock()
		self.goallock = Lock()
		self.modellock = Lock()
		self.maplock = Lock()
		self.dim_state = [PsychicGoalState() for _ in range(3)]  # x,y,z
		self.model_state = [PsychicModelState() for _ in range(3)]  # x,y,z

		self.pool = ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 1))


	# get hand pose data and append it 
	# finds goals from the trajectory each time we get new data.
	# TODO: Add rotational info soon
	def update_pose_vector(self,msg):
		t = msg.header.stamp.to_sec()   
		x = msg.pose.position.x
		y = msg.pose.position.y
		z = msg.pose.position.z
		with self.poselock:
			self.Xt_rows.append([x, y, z])
			self.t_vector.append(t)

		# in the find goals, I take a rolling window of size 5... 
		# warning might pop if it don't got stuff in it
		start_time = time.perf_counter()
		if len(self.Xt_rows)>5:
			self.find_goals()
	
	# We assume some other thing is publishing known or identified goals in our scenario.
	def update_identified_goals(self,msg):

		arr = np.array(msg.data, dtype=np.float32)
		arr = arr.reshape(msg.layout.dim[0].size,msg.layout.dim[1].size)
		with self.goallock:
			for row in arr:
				key = tuple(np.round(row, 3))   # stable equality for floats
				if key not in self.known_goal_set:
					self.known_goal_set.add(key)
					self.known_goals.append(key)
			
	# this is a helpful function in case people want to reset for pose vectors and goals for whatever reason.
	def reset_pose_vectors(self):
		with self.poselock:
			self.Xt_rows = []    # list of [x, y, z]
			self.t_vector = []   # list of t
			self.dim_state = [PsychicGoalState() for _ in range(3)]  # x,y,z
			self.g_det =[0,0,0]
			self.g_disc =[0,0,0]
		with self.maplock:
			self.Sindy_prob_over_dimensions_det = np.ones(self.Sindy_prob_over_dimensions_det.shape,dtype=np.float32)
			self.Sindy_prob_over_dimensions_disc= np.ones(self.Sindy_prob_over_dimensions_disc.shape,dtype=np.float32)

	# in case people want to reset known or identified goals for a task
	# example reset "pick" goals for "place" goals.
	def reset_goals(self):
		with self.goallock:
			self.known_goals = []
			self.known_goal_set = set()
	# get functions for the latest detection and discovery goals only
	def get_detection_goal(self):
		return self.g_det

	def get_discovery_goal(self):
		return self.g_disc

	# this function will grab our current probability maps, log transform them and then perform a threshold cut off 
	# Afterwards we mask all points and drop the ones that not involved in any of the 4 maps.
	# we then build a list of points from the voxel and grids to send out as a point cloud message.
	def get_reachability_and_prediction_maps_as_points_list(self):
	
		with self.maplock:
			with np.errstate(divide="ignore", invalid="ignore"):
				Sindy_prediction_heatmap_det = np.log(self.Sindy_prob_over_dimensions_det[:,:,:,self.prediction_horizon_idx].reshape(self.reshape_size_voxel))
			Sindy_prediction_heatmap_det = np.ma.masked_where((~np.isfinite(Sindy_prediction_heatmap_det))|(Sindy_prediction_heatmap_det < self.log_threshold), Sindy_prediction_heatmap_det)
			with np.errstate(divide="ignore", invalid="ignore"):
				Sindy_prediction_heatmap_disc = np.log(self.Sindy_prob_over_dimensions_disc[:,:,:,self.prediction_horizon_idx].reshape(self.reshape_size_voxel))
			Sindy_prediction_heatmap_disc = np.ma.masked_where((~np.isfinite(Sindy_prediction_heatmap_disc))|(Sindy_prediction_heatmap_disc < self.log_threshold), Sindy_prediction_heatmap_disc)

			with np.errstate(divide="ignore", invalid="ignore"):
				Sindy_reachability_heatmap_det = np.log(np.nanmax(self.Sindy_prob_over_dimensions_det[:,:,:,:],axis=-1).reshape(self.reshape_size_voxel))
			Sindy_reachability_heatmap_det = np.ma.masked_where((~np.isfinite(Sindy_reachability_heatmap_det))|(Sindy_reachability_heatmap_det < self.log_threshold), Sindy_reachability_heatmap_det)
			with np.errstate(divide="ignore", invalid="ignore"):
				Sindy_reachability_heatmap_disc = np.log(np.nanmax(self.Sindy_prob_over_dimensions_disc[:,:,:,:],axis=-1).reshape(self.reshape_size_voxel))
			Sindy_reachability_heatmap_disc = np.ma.masked_where((~np.isfinite(Sindy_reachability_heatmap_disc))|(Sindy_reachability_heatmap_disc < self.log_threshold), Sindy_reachability_heatmap_disc)

		mask = (
			Sindy_reachability_heatmap_det.mask |
			Sindy_reachability_heatmap_disc.mask |
			Sindy_prediction_heatmap_det.mask |
			Sindy_prediction_heatmap_disc.mask
		)

		valid = ~mask

		X_mesh=self.X_mesh[...,0] 
		Y_mesh=self.Y_mesh[...,0]
		Z_mesh=self.Z_mesh[...,0]

		points = list(zip(
			X_mesh[valid].ravel(),Y_mesh[valid].ravel(),Z_mesh[valid].ravel(),
			Sindy_reachability_heatmap_det[valid].ravel(),
			Sindy_reachability_heatmap_disc[valid].ravel(),
			Sindy_prediction_heatmap_det[valid].ravel(),
			Sindy_prediction_heatmap_disc[valid].ravel()
			))
		return points

	# this function takes the top heatmap voxels for each slice of time.
	# this is then used as the trajectory 
	def get_predicted_trajectory_from_maps(self):
		with self.maplock:
			with np.errstate(divide="ignore", invalid="ignore"):
				Sindy_reachability_heatmap_det = np.log(self.Sindy_prob_over_dimensions_det)
			with np.errstate(divide="ignore", invalid="ignore"):
				Sindy_reachability_heatmap_disc = np.log(self.Sindy_prob_over_dimensions_disc)
		nx,ny,nz,ndt = Sindy_reachability_heatmap_det.shape
		det_flat = Sindy_reachability_heatmap_det.reshape(nx * ny * nz, ndt)
		det_ix,det_iy,det_iz = np.unravel_index(np.nanargmax(det_flat,axis=0),(nx,ny,nz))
		nx,ny,nz,ndt = Sindy_reachability_heatmap_disc.shape
		disc_flat = Sindy_reachability_heatmap_disc.reshape(nx * ny * nz, ndt)
		disc_ix,disc_iy,disc_iz = np.unravel_index(np.nanargmax(disc_flat,axis=0),(nx,ny,nz))

		X_mesh=self.X_mesh[...,0] 
		Y_mesh=self.Y_mesh[...,0]
		Z_mesh=self.Z_mesh[...,0]

		det_traj = np.vstack([X_mesh[det_ix,det_iy,det_iz],Y_mesh[det_ix,det_iy,det_iz],Z_mesh[det_ix,det_iy,det_iz],self.dt_mesh[0,0,0,:]]).T
		disc_traj = np.vstack([X_mesh[disc_ix,disc_iy,disc_iz],Y_mesh[disc_ix,disc_iy,disc_iz],Z_mesh[disc_ix,disc_iy,disc_iz],self.dt_mesh[0,0,0,:]]).T


		return disc_traj,det_traj


	def get_predicted_dynamic_1step(self):

		return

	# This function does the KM coefficients, then get's the dispersion of the trajectories.
	# afterwards we are using the gating scheme to determine the latest discovery and detection goal
	def find_goals(self):

		with self.poselock:

			Xt_mat = np.asarray(self.Xt_rows)
			t_list = np.asarray(self.t_vector)
			t = t_list - np.min(t_list)
			dt = np.diff(t)
		
		for dim_iter in range(Xt_mat.shape[1]):
			Xt = Xt_mat[:,dim_iter]
			dim_goals = np.unique(np.asarray(self.known_goals)[:,dim_iter])
			dX,D1,D2,M2,M4,M6,sigma2_xi,lambda_jump,mu_J,lam_mu = self.get_KM_coefficients(Xt,t)
			
			S_set, S_move, S_jump, u_D, w_jump, w_k,_ = self.get_dispersion_and_movement_of_trajectory(dX,D1,Xt,dim_goals,lam_mu,lambda_jump)
			g_mid, _, g_closest = self.filling_in_goal_vector(Xt,dt,dim_goals,S_set,S_jump,w_jump,w_k,hi=0.7,lo=0.2,min_dwell_sec=0.25,break_on_jump=True,jump_hi=0.48)
			
			st = self.dim_state[dim_iter]
			st.stamp = t_list[-1]
			st.g_mid = np.asarray(g_mid,dtype=np.float32).copy()
			st.g_closest =  np.asarray(g_closest,dtype=np.float32).copy()
			st.D1 = np.asarray(D1,dtype=np.float32).copy()
			st.D2 = np.asarray(D2,dtype=np.float32).copy()
			st.M2 = np.asarray(M2,dtype=np.float32).copy()
			st.lambda_jump = np.asarray(lambda_jump,dtype=np.float32).copy()
			st.dim_goals = dim_goals
			
			self.g_disc[dim_iter] = g_mid[-1] # this gets published in my node from a get function
			self.g_det[dim_iter] = g_closest[-1] # this gets published in my node from a get function
		
	# the psychic model takes all the KM coefficients and uses them for SINDy.
	# each component of the KM is fit to it's own model to approximate the functional form of the jump-drift-diffusion model.
	def run_psychic_model_fit(self):
		with self.poselock:
			Xt_mat = np.asarray(self.Xt_rows)
			t_list = self.t_vector
			# since we have rolling window of 5 data points needed this is check will save a warning
			if Xt_mat.shape[0] < 6:
				return
			state_snapshot = [self.dim_state[i] for i in range(Xt_mat.shape[1])]
			state_snapshot = [PsychicGoalState(
				stamp=s.stamp,
				g_mid=(None if s.g_mid is None else s.g_mid.copy()),
				g_closest=(None if s.g_closest is None else s.g_closest.copy()),
				D1=(None if s.D1 is None else s.D1.copy()),
				D2=(None if s.D2 is None else s.D2.copy()),
				M2=(None if s.M2 is None else s.M2.copy()),
				lambda_jump=(None if s.lambda_jump is None else s.lambda_jump.copy()),
				dim_goals=(None if s.dim_goals is None else s.dim_goals.copy())
				)
				for s in state_snapshot
			]
		t = t_list - np.min(t_list)

		for dim_iter in range(Xt_mat.shape[1]):
			Xt = Xt_mat[:, dim_iter]
			# Get local variables from snapshot
			s = state_snapshot[dim_iter]
			if s.g_closest is None:
				continue
			g_closest = s.g_closest
			g_mid = s.g_mid
			dim_goals = s.dim_goals
			N = min(len(Xt) - 1, len(g_closest), len(t) - 1)
			if N <= 2:
				continue

			# prep for model SINDy model fits
			X_reg = Xt[:N].reshape(-1, 1)          # corresponds to Xt[:-1]
			U_reg_det = g_closest[:N].reshape(-1, 1)   # corresponds to g_closest aligned with t[1:]
			t_reg = t[1:N+1]
			U_reg_disc = g_mid[:N].reshape(-1, 1)   # corresponds to g_closest aligned with t[1:]

			drift_model_det, diff_model_det, jump_model_det, jump_diff_model_det, U_est_det = self.run_multiparameter_regression(
				X_reg=X_reg,
				U_reg=U_reg_det,
				t_reg=t_reg,
				D1=s.D1,
				D2_corr=s.D2,
				lambda_jump=s.lambda_jump,
				D2_full=s.M2,
				threshold=1e-3
        	)
			drift_model_disc, diff_model_disc, jump_model_disc, jump_diff_model_disc, U_est_disc = self.run_multiparameter_regression(
				X_reg=X_reg,
				U_reg=U_reg_disc,
				t_reg=t_reg,
				D1=s.D1,
				D2_corr=s.D2,
				lambda_jump=s.lambda_jump,
				D2_full=s.M2,
				threshold=1e-3
        	)
			with self.modellock:
				ms = self.model_state[dim_iter]
				ms.stamp = t_list[-1]
				ms.dim_goals = dim_goals
				ms.drift_model_det = drift_model_det
				ms.drift_model_det_coefficients = drift_model_det.coefficients()
				#ms.drift_model_det_feature_names = drift_model_det.get_feature_names()
				ms.drift_model_disc = drift_model_disc
				ms.drift_model_disc_coefficients = drift_model_disc.coefficients()
				#ms.drift_model_disc_feature_names= drift_model_disc.get_feature_names()
				ms.diff_model_det = diff_model_det
				ms.diff_model_det_coefficients = diff_model_det.coefficients()
				#ms.diff_model_det_feature_names = diff_model_det.get_feature_names()
				ms.diff_model_disc = diff_model_disc
				ms.diff_model_disc_coefficients = diff_model_disc.coefficients()
				#ms.diff_model_disc_feature_names = diff_model_disc.feature_names()
				ms.jump_model_det = jump_model_det 
				ms.jump_model_det_coefficients = jump_model_det.coefficients()
				#ms.jump_model_det_feature_names = jump_model_det.get_feature_names()
				ms.jump_model_disc = jump_model_disc
				ms.jump_model_disc_coefficients = jump_model_disc.coefficients()
				#ms.jump_model_disc_feature_names = jump_model_disc.get_feature_names()
				ms.jump_diff_model_det = jump_diff_model_det
				ms.jump_diff_model_det_coefficients = jump_diff_model_det.coefficients()
				#ms.jump_diff_model_det_feature_names = jump_diff_model_det.get_feature_names()
				ms.jump_diff_model_disc = jump_diff_model_disc
				ms.jump_diff_model_disc_coefficients = jump_diff_model_disc.coefficients()
				#ms.jump_diff_model_disc_feature_names = jump_diff_model_disc.get_feature_names()



	def run_psychic_reachability_set_det(self):

		Sindy_prob_over_dimensions_det = np.ones(self.Sindy_prob_over_dimensions_det.shape,np.float32)
		dt_line = self.dt_mesh[0, 0, 0, :].astype(np.float32)  # (80,)
		with self.poselock:
			Xt_mat = np.asarray(self.Xt_rows)
			t_list = self.t_vector
			if Xt_mat.shape[0] < 6:
				return
			x0_arr = Xt_mat[-1,:]

		with self.modellock:
			model_snapshot = [self.model_state[i] for i in range(Xt_mat.shape[1])]
			model_snapshot = [PsychicModelState(
				stamp=ms.stamp,
				dim_goals=(None if ms.dim_goals is None else ms.dim_goals.copy()),
				drift_model_det=ms.drift_model_det,
				diff_model_det=ms.diff_model_det,
				jump_model_det=ms.jump_model_det,
				jump_diff_model_det=ms.jump_diff_model_det,
				)
				for ms in model_snapshot
			]

		for dim_iter in range(Xt_mat.shape[1]):

			ms = model_snapshot[dim_iter]
			if ms.dim_goals is None:
				continue

			if dim_iter==0:
				temp_axis = self.X_mesh[:, 0, 0, 0].astype(np.float32)   # (80,)
			elif dim_iter==1:
				temp_axis = self.Y_mesh[0, :, 0, 0].astype(np.float32)   # (80,)
			else:
				temp_axis = self.Z_mesh[0, 0, :, 0].astype(np.float32)   # (80,)

			temp_axis_2D_mesh,DT_2D_mesh =np.meshgrid(temp_axis,dt_line, indexing="ij")
			
			_,likes_grid_sindy_x0_det = self.goal_posterior_from_sindy_grid(x0_arr[dim_iter],temp_axis_2D_mesh, DT_2D_mesh, ms.dim_goals,model_drift=ms.drift_model_det,model_diff=ms.diff_model_det,model_jump=ms.jump_model_det,model_jump_var=ms.jump_diff_model_det,mu_jump_fn=None,max_terms=5, tail_tol=1e-38, min_var=3e-3,diffusion_is_variance_rate=True,executor=self.pool)
			likes_grid_sindy_sum_det = likes_grid_sindy_x0_det.sum(axis=0).reshape(temp_axis_2D_mesh.shape)/likes_grid_sindy_x0_det.sum(axis=0).sum()
			if dim_iter==0:
				Sindy_prob_over_dimensions_det *= likes_grid_sindy_sum_det[:,None,None,:]
			elif dim_iter==1:
				Sindy_prob_over_dimensions_det *= likes_grid_sindy_sum_det[None,:,None,:]
			else:
				Sindy_prob_over_dimensions_det *= likes_grid_sindy_sum_det[None,None,:,:]

		with self.maplock:
			self.Sindy_prob_over_dimensions_det = Sindy_prob_over_dimensions_det

	def run_psychic_reachability_set_disc(self):
		Sindy_prob_over_dimensions_disc = np.ones(self.Sindy_prob_over_dimensions_disc.shape,dtype=np.float32)
		dt_line = self.dt_mesh[0, 0, 0, :].astype(np.float32)  # (80,)

		with self.poselock:
			Xt_mat = np.asarray(self.Xt_rows)
			t_list = self.t_vector
			if Xt_mat.shape[0] < 6:
				return
			x0_arr = Xt_mat[-1,:]

		with self.modellock:
			model_snapshot = [self.model_state[i] for i in range(Xt_mat.shape[1])]
			model_snapshot = [PsychicModelState(
				stamp=ms.stamp,
				dim_goals=(None if ms.dim_goals is None else ms.dim_goals.copy()),
				drift_model_disc=ms.drift_model_disc,
				diff_model_disc=ms.diff_model_disc,
				jump_model_disc=ms.jump_model_disc,
				jump_diff_model_disc=ms.jump_diff_model_disc,
				)
				for ms in model_snapshot
			]

		for dim_iter in range(Xt_mat.shape[1]):
			ms = model_snapshot[dim_iter]
			if ms.dim_goals is None:
				continue

			if dim_iter==0:
				temp_axis = self.X_mesh[:, 0, 0, 0].astype(np.float32)   # (80,)
			elif dim_iter==1:
				temp_axis = self.Y_mesh[0, :, 0, 0].astype(np.float32)   # (80,)
			else:
				temp_axis = self.Z_mesh[0, 0, :, 0].astype(np.float32)   # (80,)

			temp_axis_2D_mesh,DT_2D_mesh =np.meshgrid(temp_axis,dt_line, indexing="ij")

			_,likes_grid_sindy_x0_disc = self.goal_posterior_from_sindy_grid(x0_arr[dim_iter],temp_axis_2D_mesh, DT_2D_mesh, ms.dim_goals,model_drift=ms.drift_model_disc,model_diff=ms.diff_model_disc,model_jump=ms.jump_model_disc,model_jump_var=ms.jump_diff_model_disc,mu_jump_fn=None,max_terms=5, tail_tol=1e-38, min_var=3e-3,diffusion_is_variance_rate=True,executor=self.pool)
			likes_grid_sindy_sum_disc = likes_grid_sindy_x0_disc.sum(axis=0).reshape(temp_axis_2D_mesh.shape)/likes_grid_sindy_x0_disc.sum(axis=0).sum()
			if dim_iter==0:
				Sindy_prob_over_dimensions_disc *= likes_grid_sindy_sum_disc[:,None,None,:]
			elif dim_iter==1:
				Sindy_prob_over_dimensions_disc *= likes_grid_sindy_sum_disc[None,:,None,:]
			else:
				Sindy_prob_over_dimensions_disc *= likes_grid_sindy_sum_disc[None,None,:,:]
		

		with self.maplock:
			self.Sindy_prob_over_dimensions_disc = Sindy_prob_over_dimensions_disc
	










	def run_psychic(self):

		with self.poselock:
			Xt_mat = np.asarray(self.Xt_rows)
			t_list = self.t_vector
			if Xt_mat.shape[0] < 6:
				return
			state_snapshot = [self.dim_state[i] for i in range(Xt_mat.shape[1])]
			state_snapshot = [PsychicGoalState(
				stamp=s.stamp,
				g_mid=(None if s.g_mid is None else s.g_mid.copy()),
				g_closest=(None if s.g_closest is None else s.g_closest.copy()),
				D1=(None if s.D1 is None else s.D1.copy()),
				D2=(None if s.D2 is None else s.D2.copy()),
				M2=(None if s.M2 is None else s.M2.copy()),
				lambda_jump=(None if s.lambda_jump is None else s.lambda_jump.copy()),
				dim_goals=(None if s.dim_goals is None else s.dim_goals.copy())
				)
				for s in state_snapshot
			]
		# since we have rolling window of 5 data points needed this is check will save a warning
		
		t = t_list - np.min(t_list)

					
		Sindy_prob_over_dimensions_det = np.ones(self.Sindy_prob_over_dimensions_det.shape)
		Sindy_prob_over_dimensions_disc = np.ones(self.Sindy_prob_over_dimensions_disc.shape)
		dt_line = self.dt_mesh[0, 0, 0, :].astype(np.float32)  # (80,)

		for dim_iter in range(Xt_mat.shape[1]):
			Xt = Xt_mat[:, dim_iter]

			s = state_snapshot[dim_iter]
			if s.g_closest is None:
				continue

			# Get local variables from snapshot
			# if Xt is length N, dt is N-1, and typically g_closest is N-1 (or N)
			# we need prior
			g_closest = s.g_closest
			g_mid = s.g_mid
			
			N = min(len(Xt) - 1, len(g_closest), len(t) - 1)
			if N <= 2:
				continue

			# prep for model SINDy model fits
			X_reg = Xt[:N].reshape(-1, 1)          # corresponds to Xt[:-1]
			U_reg_det = g_closest[:N].reshape(-1, 1)   # corresponds to g_closest aligned with t[1:]
			t_reg = t[1:N+1]
			U_reg_disc = g_mid[:N].reshape(-1, 1)   # corresponds to g_closest aligned with t[1:]

			drift_model_det, diff_model_det, jump_model_det, jump_diff_model_det, U_est_det = self.run_multiparameter_regression(
				X_reg=X_reg,
				U_reg=U_reg_det,
				t_reg=t_reg,
				D1=s.D1,
				D2_corr=s.D2,
				lambda_jump=s.lambda_jump,
				D2_full=s.M2,
				threshold=1e-3
        	)
			drift_model_disc, diff_model_disc, jump_model_disc, jump_diff_model_disc, U_est_disc = self.run_multiparameter_regression(
				X_reg=X_reg,
				U_reg=U_reg_disc,
				t_reg=t_reg,
				D1=s.D1,
				D2_corr=s.D2,
				lambda_jump=s.lambda_jump,
				D2_full=s.M2,
				threshold=1e-3
        	)
        	# ok we now are gonna do reachability maps.
			# This x0_arr might be unnecessary convoluted will double check after it is running...
			x0_arr = float(Xt[-1])
			dim_goals = s.dim_goals
			priors = np.ones(len(dim_goals))/len(dim_goals) # or set manually?

			if dim_iter==0:
				temp_axis = self.X_mesh[:, 0, 0, 0].astype(np.float32)   # (80,)

			elif dim_iter==1:
				temp_axis = self.Y_mesh[0, :, 0, 0].astype(np.float32)   # (80,)

			else:
				temp_axis = self.Z_mesh[0, 0, :, 0].astype(np.float32)   # (80,)

			temp_axis_2D_mesh,DT_2D_mesh =np.meshgrid(temp_axis,dt_line, indexing="ij")
			

			_,likes_grid_sindy_x0_det = self.goal_posterior_from_sindy_grid(x0_arr,temp_axis_2D_mesh, DT_2D_mesh, dim_goals,priors,model_drift=drift_model_det,model_diff=diff_model_det,model_jump=jump_model_det,model_jump_var=jump_diff_model_det,mu_jump_fn=None,max_terms=5, tail_tol=1e-38, min_var=3e-3,diffusion_is_variance_rate=True,executor=self.pool)
			likes_grid_sindy_sum_det = likes_grid_sindy_x0_det.sum(axis=0).reshape(temp_axis_2D_mesh.shape)/likes_grid_sindy_x0_det.sum(axis=0).sum()
			if dim_iter==0:
				Sindy_prob_over_dimensions_det *= likes_grid_sindy_sum_det[:,None,None,:]
			elif dim_iter==1:
				Sindy_prob_over_dimensions_det *= likes_grid_sindy_sum_det[None,:,None,:]
			else:
				Sindy_prob_over_dimensions_det *= likes_grid_sindy_sum_det[None,None,:,:]
			

			_,likes_grid_sindy_x0_disc = self.goal_posterior_from_sindy_grid(x0_arr,temp_axis_2D_mesh, DT_2D_mesh, dim_goals,priors,model_drift=drift_model_disc,model_diff=diff_model_disc,model_jump=jump_model_disc,model_jump_var=jump_diff_model_disc,mu_jump_fn=None,max_terms=5, tail_tol=1e-38, min_var=3e-3,diffusion_is_variance_rate=True,executor=self.pool)
			likes_grid_sindy_sum_disc = likes_grid_sindy_x0_disc.sum(axis=0).reshape(temp_axis_2D_mesh.shape)/likes_grid_sindy_x0_disc.sum(axis=0).sum()
			Sindy_prob_over_dimensions_disc[:,:,:,:] *= likes_grid_sindy_sum_disc
			if dim_iter==0:
				Sindy_prob_over_dimensions_disc *= likes_grid_sindy_sum_disc[:,None,None,:]
			elif dim_iter==1:
				Sindy_prob_over_dimensions_disc *= likes_grid_sindy_sum_disc[None,:,None,:]
			else:
				Sindy_prob_over_dimensions_disc *= likes_grid_sindy_sum_disc[None,None,:,:]
			
		
		# ok we now need to filter Reachability sets, and also obtain the predictability sets
		with self.maplock:
			self.Sindy_prob_over_dimensions_det = Sindy_prob_over_dimensions_det
			self.Sindy_prob_over_dimensions_disc = Sindy_prob_over_dimensions_disc



			# likes_sindy_det_onestep = self.pdf_one_step_from_sindy(x_arr, 
			# 						temp_grid.flatten(),
			# 						float(dt_next),
			# 						model_drift=drift_model_det, 
			# 						model_diff=diff_model_det, 
			# 						model_jump=jump_model_det,
			# 						u_candidate=g_det,
			# 						model_jump_var=jump_diff_model_det,
			# 						mu_jump_fn=None
			# 						)
			# likes_grid_sindy_sum_onestep = likes_sindy_det_onestep.sum(axis=0).reshape(len(temp_grid),1)/likes_sindy_det_onestep.sum(axis=0).sum()
			# likes_grid_sindy_sum_onestep = np.where(likes_grid_sindy_sum_onestep < (1/(float(len(temp_grid)))), 0, likes_grid_sindy_sum_onestep)
			# sindy_best_state_det[time_iter+1] = temp_grid.flatten()[np.argmax(likes_grid_sindy_sum_onestep)]


			# likes_sindy_disc_onestep = self.pdf_one_step_from_sindy(x_arr, 
			# 		temp_grid.flatten(),
			# 		float(dt_next),
			# 		model_drift=drift_model_disc, 
			# 		model_diff=diff_model_disc, 
			# 		model_jump=jump_model_disc,
			# 		u_candidate=g_disc,
			# 		model_jump_var=jump_diff_model_disc,
			# 		mu_jump_fn=None
			# )

			# likes_grid_sindy_sum_onestep = likes_sindy_disc_onestep.sum(axis=0).reshape(len(temp_grid),1)/likes_sindy_disc_onestep.sum(axis=0).sum()
			# likes_grid_sindy_sum_onestep = np.where(likes_grid_sindy_sum_onestep < (1/(float(len(temp_grid)))), 0, likes_grid_sindy_sum_onestep)
			# sindy_best_state_disc[time_iter+1] = temp_grid.flatten()[np.argmax(likes_grid_sindy_sum_onestep)]

			

	# this function calculated the KM coefficients directly.
	def get_KM_coefficients(self,Xt,t):
		dt_sindy= np.diff(t)
		# Get trajectory info for SINDy
		dX = np.diff(Xt, axis=0)    
		D1 = dX / dt_sindy                	  # drift estimates m/s
		M2 = dX**2 / dt_sindy				  # variance estimates diffusion + jumps  m^2/s
		M4 = dX**4 / dt_sindy       		  # needed for jump calc <- this is kurotosis estimate technically units m^4/s
		M6 = dX**6 / dt_sindy             	  # needed for jump calc <- this is hyper-kurotosis estimate technically m^6/s
		with np.errstate(divide="ignore", invalid="ignore"):
			sigma2_xi = M6 / (5.0 * M4)			  # jump variance units are m^2  
			lambda_jump = M4 / (3.0 * sigma2_xi**2) # jump rate s^-1
		sigma2_xi = np.nan_to_num(sigma2_xi)
		lambda_jump = np.nan_to_num(lambda_jump)

		D2 = 0.5*(M2 - lambda_jump*sigma2_xi) # this gets us diffusion only!

		# (M2-2*D2)/lamda_jump= sig2_jump
		mu_J = np.sqrt(np.maximum(sigma2_xi, 0.0)) * np.sqrt(2.0/np.pi)  # E|J| [m]
		lam_mu = lambda_jump * mu_J   		  # [m/s]

		return dX,D1,D2,M2,M4,M6,sigma2_xi,lambda_jump,mu_J,lam_mu


	# this function performs the dispersion calculation we would see in eye-gaze based strategies.
	# we add some additional changes like ensuring we use a median motion rather than mean, then perform Empirical CDF for Outlier Detection (ECOD)
	# Once we have outliers detected on jumps, we perform weighted gating strategies to best determine the motion of the trajectory.
	def get_dispersion_and_movement_of_trajectory(self,dX,D1,Xt,known_goals,lam_mu,lambda_jump):

		eps = 1e-12
		Window_dispersion =max(5, int(round(0.02*len(dX))))  # Window for actions to be used. take either 5 time steps, or 2% of data for window. probably can reduce to like 1second or 0.5seconds?
		abs_deviation = np.abs(dX)							  # magnitude of change, don't care about the direction yet.
		mean_window_abs  = self.rolling_mean(abs_deviation, Window_dispersion)
		var_window_abs  = self.rolling_var(abs_deviation, Window_dispersion)
		R = var_window_abs / (mean_window_abs + eps)       # dimensionless this was inspired by coefficient of dispersion which is sigma^2/mean
		
		theta_settled = np.median(R) 
		#slope_settled = 1.4826 * self.mad_nan(R)
		slope_settled = 1.5 * self.mad_nan(R)

		S_set   = 0.5 * (1 + erf((theta_settled - R) / (np.sqrt(2)*slope_settled)))
		S_move  = 1.0 - S_set
		
		v0   = np.nanmedian(np.abs(D1)) + eps 	   # Deliberate median drift motion. Need this to ask if an action is out of norm
		u_D  = np.tanh(D1 / v0)                    # bounded directional drift I think could work


		S_jump,losses = self.Get_robust_outliers_v2(lambda_jump)
		# only allow jumps while moving? not sure that makes sense
		#S_jump = S_jump * S_move 
	
		w_jump = S_jump * lam_mu * u_D             # single regressor for jump-driven goal motion [m/s]
		

		# Let's get nearest goal to our X trajectory
		if len(known_goals) > 1:
			ell = np.median(np.diff(np.sort(known_goals))) + eps
		else:
			ell = np.nanmedian(np.abs(np.diff(Xt))) + eps

		# Softmax weights w_k(t) based on proximity of x to g_k
		d2   = ((Xt[:-1, None] - known_goals[None, :]) / ell)**2
		Wexp = np.exp(-0.5 * d2)
		w_k  = Wexp / (np.sum(Wexp, axis=1, keepdims=True) + eps)  


		return S_set,S_move,S_jump,u_D,w_jump,w_k,losses

	
	# Robust goal fill inspired by eye gaze stuff.
	def filling_in_goal_vector(self,Xt,dt_sindy,known_goals,S_set,S_jump=None,w_jump=None,w_k=None,hi=0.5,lo=0.3,min_dwell_sec=0.2,break_on_jump=True,jump_hi=0.95):
		"""
		Xt:          position series (N,)
		dt_sindy:    time steps (N-1,)
		known_goals: array-like of known goal positions [m]
		S_set:       settled gate in [0,1] (length N-1, aligned with midpoints)
		S_jump:      jump gate in [0,1] (length N-1) or None
		hi, lo:      enter/exit thresholds for settled
		min_dwell_sec: minimum time in settled before locking goal
		"""
		eps = 1e-12
		x_mid = Xt[:-1]                     # length N-1
		g_mid = np.empty_like(x_mid)
		g_closest = np.empty_like(x_mid)

		# dwell length in samples
		dt_med = float(np.nanmedian(dt_sindy)) if dt_sindy.size else 0.0
		N_set = max(1, int(round(min_dwell_sec / max(dt_med, eps))))
	
		last = x_mid[0]
		run = 0
		saw_set = False
		same_last=last

		for i in range(len(x_mid)):
			# hysteresis on S_set
			
			if break_on_jump and (S_jump is not None) and (S_jump[i] >= jump_hi):
				run = 0
				temp_goals = np.append(np.asarray(known_goals),last)
				if np.any(np.sign((np.asarray(temp_goals) - x_mid[i])*(w_jump[i]))>0):

					temp_goals=temp_goals[np.sign((np.asarray(temp_goals) - x_mid[i])*(w_jump[i]))>0]
					check_known = temp_goals
					next_predicted_spot = x_mid[i] + w_jump[i]*dt_sindy[i]

					last = check_known[np.argmin(np.abs(np.asarray(check_known)-next_predicted_spot))]
				else:
					last = x_mid[i]

			elif S_set[i] >= hi:
				run = min(run + 1, N_set)
			elif S_set[i] <= lo:
				run = 0
			
			# let's keep the settle THEN adjust for Jumps?
			if run >= N_set:
				last = x_mid[i]
				saw_set = True
			#Jumps are likely moving to other known goal so anticipate the direction of where the goal is
			# fallback if never detected settled point? Snap to nearest known goal?
			if not saw_set:
				if known_goals is not None and len(known_goals) > 0:
					last = known_goals[np.argmin(np.abs(np.asarray(known_goals) - x_mid[i]))]
				else:
					last = x_mid[i]
			g_mid[i] = last 
			g_closest[i] = known_goals[np.argmin(np.abs(np.asarray(known_goals)-g_mid[i]))]
		# goal derivative on midpoints
		g_dot = np.diff(np.r_[g_mid[0], g_mid]) / (dt_sindy + eps)  # [m/s]
	
		return g_mid, g_dot,g_closest

	# this is the main driver for the sindy regression powered by pysindy.
	# We define libraries for each term of the drift, diffusion, jump, jump diff
	def run_multiparameter_regression(self,X_reg,U_reg,t_reg,D1,D2_corr,lambda_jump,D2_full,threshold=1e-4):

		drift_libraries = [
		lambda x,u: (u-x),
		lambda x,u: x,
		lambda x,u: u,
		lambda x,u: x**2,
		lambda x,u: (u-x)**2
		]
		drift_names = [
		lambda x,u: "(u-x)",
		lambda x,u: "x",
		lambda x,u: "u",
		lambda x,u: "x^2",
		lambda x,u: "(u-x)^2"]
		drift_lib = CustomLibrary(library_functions=drift_libraries,
		function_names=drift_names,
		include_bias=False)

		diff_libraries = [
		lambda x: 1,
		lambda x: x,
		lambda x: x**2,
		lambda x: x**3,
		lambda x: x**4,
		]
		
		diff_names = [
		lambda x: "",
		lambda x: "x",
		lambda x: "x^2",
		lambda x: "x^3",
		lambda x: "x^4"]
		diff_lib = CustomLibrary(library_functions=diff_libraries,
		function_names=diff_names,
		include_bias=False)

		jump_libraries = [
		lambda x: 1,
		lambda x: x,
		lambda x: x**2,
		lambda x: x**3,
		lambda x: x**4,
		]

		
		jump_names = [
		lambda x: "",
		lambda x: "x",
		lambda x: "x^2",
		lambda x: "x^3",
		lambda x: "x^4"]
		jump_lib = CustomLibrary(library_functions=jump_libraries,
		function_names=jump_names,
		include_bias=False)

		jump_diff_libraries = [
		lambda x: 1,
		lambda x: x,
		lambda x: x**2,
		lambda x: x**3,
		lambda x: x**4,
		]

		
		jump_diff_names = [
		lambda x: "",
		lambda x: "x",
		lambda x: "x^2",
		lambda x: "x^3",
		lambda x: "x^4"]
		jump_diff_lib = CustomLibrary(library_functions=jump_diff_libraries,
		function_names=jump_diff_names,
		include_bias=False)

		# update this one? since testing, lets just use simple 1 right now
		#sindy_opt = ps.STLSQ(threshold=threshold)
		#sindy_opt = ps.optimizers.sbr.SBR(num_warmup=100,
		#	num_samples=2000,
		#	mcmc_kwargs={"seed": 2813308004,
		#	"num_chains": 20})
		ssr_optimizer = ps.optimizers.SSR(alpha=0.05, criteria="model_residual")

		sindy_opt2 =  ps.STLSQ(threshold=1e-5)
		#ps.SSR(alpha=1e-6,criteria="model_residual")
		#sindy_opt = ps.SR3()

		drift_model = ps.SINDy(optimizer=ps.optimizers.SSR(alpha=0.05, criteria="model_residual"),
			feature_library=drift_lib,
			feature_names=["x","u"],
			discrete_time=False)
		
		drift_model.fit(x=X_reg,u=U_reg,t=t_reg, x_dot=D1.reshape(-1,1))

		diff_model = ps.SINDy(optimizer=ps.optimizers.SSR(alpha=0.05, criteria="model_residual"),
			feature_library=diff_lib,
			feature_names=["x"],
			discrete_time=False)

		diff_model.fit(x=X_reg,t=t_reg, x_dot=D2_corr.reshape(-1,1))

		jump_model = ps.SINDy(optimizer=ps.optimizers.SSR(alpha=0.05, criteria="model_residual"),
			feature_library=jump_lib,
			feature_names=["x"],
			discrete_time=True)
		jump_model.fit(x=X_reg,t=t_reg, x_dot=lambda_jump.reshape(-1,1))

		jump_diff_model = ps.SINDy(optimizer=ps.optimizers.SSR(alpha=0.05, criteria="model_residual"),
			feature_library=jump_diff_lib,
			feature_names=["x"],
			discrete_time=False)
		jump_diff_model.fit(x=X_reg,t=t_reg, x_dot=D2_full.reshape(-1,1))

		#print("Finished fit for KM terms:")
		#drift_model.print()
		#diff_model.print()
		#jump_model.print()
		#jump_diff_model.print()

		#drift_model.print()
		#drift_coef = drift_model.coefficients()  # shape (n_features, 1)
		#diff_model.print()
		#diff_coef = diff_model.coefficients()  # shape (n_features, 1)
		#diff_model.print()
		#jump_coef = jump_model.coefficients()  # shape (n_features, 1)
		#jump_diff_model.print()
		#jump_diff_coef = jump_diff_model.coefficients()  # shape (n_features, 1)
		
		# This is not needed for a while but might be helpful later for retraining things
		#U_est=self.Update_goal_from_reruns(drift_model,X_reg,U_reg,D1,t_reg)
		U_est = 1
		return drift_model, diff_model, jump_model, jump_diff_model, U_est

	# this function was an inner loop goal refinement idea when I wanted to approximate the g_dot.
	# This might be helpful later for control side if someone wants to predict where goals might move next?
	# This was paused for now as goals in my testing were either 1 or 2 known goals, so it doesn't move as much
	def Update_goal_from_reruns(self,model,X_reg,U_reg,D1,t_reg):
		# Ok let's update U_estimated
		"""
		First we fit data to for current U whole trajectory to start?
		Update U with estimated mean reversion term
		dX = sigma*(U-X) + junk
		then re-arrange to solve for U --> U = dX/sigma + X
		then re plug in measured U to model again to update it.

		Idk what we do with updated U just yet:
		if known discrete goals A,B, “snap” to nearest with smoothing afterward?
		# U_new = np.where(np.abs(U_new - A) < np.abs(U_new - B), A, B)
		# U_new = sig.medfilt(U_new, 7)  # smooth assignments
		"""
		U_est = U_reg.copy()
		for _ in range(5):
			model.fit(x=X_reg,u=U_est,t=t_reg,x_dot=D1.reshape(-1,1))
			#Theta = drift_model.feature_library.transform(X_reg, u=U_est.reshape(-1,1))
			w = model.coefficients().ravel()  # (n_features,)
			names = model.get_feature_names()
			idx = {n:i for i,n in enumerate(names)}

			#k_err = names.index("(u-x)")
			#lam = w[k_err] if abs(w[k_err])>1e-9 else 1e-9
			lam = w[idx["(u-x)"]] if "(u-x)" in idx else 0.0
			gx = 0.0
			if "x" in idx: gx += w[idx["x"]] * X_reg.ravel()
			if "x^2" in idx: gx += w[idx["x^2"]] * (X_reg.ravel()**2)

			U_new = (X_reg.ravel() + (D1-gx)/lam)
			#U_new = (X_reg.ravel() + (D1)/lam)

			U_est = np.clip(U_new,np.min(X_reg),np.max(X_reg))

			# if smooth is not None and smooth >1:
			#	U_est = sig.medfilt(U_est,kernel_size=smooth)

		return U_est


	# this function is helpful for future work if needed for estimating how are goal states are changing for MPC related work.
	# currently unused, but here for now. 
	def goal_regression(self,Ux,Us,Um,Uj,Uw,g_mid,g_dot,t):
		# dg/dt = kappa_s * S_set *(x-g) + v_goal*S_move*U_direction + c_jump* S_jump * lambda_jump *U_direction + kappa_k * w_known*(g_known -g)
		# dg/dt = coeff_a * Ux - coeff_b * Us + coeff_c * Um + coeff_d * w_jump + coeff_efg * Uw_efg
		# basically this function says what is driving goal ODE  dg/dt
		#     Library terms:
		#       1) S_set * (x - g)
		#       2) S_move * u_D
		#       3) S_jump * lambda * mu_J * u_D
		#       4) For each known goal k: S_move * w_k * (g_k - g)
		# -------------------------
		# Build control matrix U_goal with columns we’ll reference inside the library
		# Column order: [x, S_set, S_move, u_D, w_jump, w_k(0..K-1)]
		#U_goal = np.column_stack([Ux, Us, Um, Uj, Uw])

		U_goal = np.column_stack([Ux, Us, Um, Uj, *Uw])

		if len(Uw)==4:
			u_names = ["Sset*x", "Sset", "Smove*uD", "w_jump","Smove*w0","Smove*w1","Smove*w2","Smove*w3"]# + [f"Smove*w{k}" for k in range(Uw.shape[1])]

			#--- libraries: [1, g] for state; identity for inputs; auto-cross terms ---
			goal_funcs = [lambda x,Ux,Us,Um,Uj,Uw0,Uw1,Uw2,Uw3: Ux,
						lambda x,Ux,Us,Um,Uj,Uw0,Uw1,Uw2,Uw3: Us,
						lambda x,Ux,Us,Um,Uj,Uw0,Uw1,Uw2,Uw3: Um,
						lambda x,Ux,Us,Um,Uj,Uw0,Uw1,Uw2,Uw3: Uj,
						lambda x,Ux,Us,Um,Uj,Uw0,Uw1,Uw2,Uw3: Uw0,
						lambda x,Ux,Us,Um,Uj,Uw0,Uw1,Uw2,Uw3: Uw1,
						lambda x,Ux,Us,Um,Uj,Uw0,Uw1,Uw2,Uw3: Uw2,
						lambda x,Ux,Us,Um,Uj,Uw0,Uw1,Uw2,Uw3: Uw3,
						lambda x,Ux,Us,Um,Uj,Uw0,Uw1,Uw2,Uw3: x*Us,
						lambda x,Ux,Us,Um,Uj,Uw0,Uw1,Uw2,Uw3: x*Uw0,
						lambda x,Ux,Us,Um,Uj,Uw0,Uw1,Uw2,Uw3: x*Uw1,
						lambda x,Ux,Us,Um,Uj,Uw0,Uw1,Uw2,Uw3: x*Uw2,
						lambda x,Ux,Us,Um,Uj,Uw0,Uw1,Uw2,Uw3: x*Uw3]
			goal_func_names = [lambda x,Ux,Us,Um,Uj,Uw0,Uw1,Uw2,Uw3: "Sset*x",
						lambda x,Ux,Us,Um,Uj,Uw0,Uw1,Uw2,Uw3: "Sset",
						lambda x,Ux,Us,Um,Uj,Uw0,Uw1,Uw2,Uw3: "Smove*uD",
						lambda x,Ux,Us,Um,Uj,Uw0,Uw1,Uw2,Uw3: "w_jump",
						lambda x,Ux,Us,Um,Uj,Uw0,Uw1,Uw2,Uw3: "Smove*w0",
						lambda x,Ux,Us,Um,Uj,Uw0,Uw1,Uw2,Uw3: "Smove*w1",
						lambda x,Ux,Us,Um,Uj,Uw0,Uw1,Uw2,Uw3: "Smove*w2",
						lambda x,Ux,Us,Um,Uj,Uw0,Uw1,Uw2,Uw3: "Smove*w3",
						lambda x,Ux,Us,Um,Uj,Uw0,Uw1,Uw2,Uw3: "g*Sset",
						lambda x,Ux,Us,Um,Uj,Uw0,Uw1,Uw2,Uw3: "(-g*Smove*w0)",
						lambda x,Ux,Us,Um,Uj,Uw0,Uw1,Uw2,Uw3: "(-g*Smove*w1)",
						lambda x,Ux,Us,Um,Uj,Uw0,Uw1,Uw2,Uw3: "(-g*Smove*w2)",
						lambda x,Ux,Us,Um,Uj,Uw0,Uw1,Uw2,Uw3: "(-g*Smove*w3)"]
		elif len(Uw)==3:
			u_names = ["Sset*x", "Sset", "Smove*uD", "w_jump","Smove*w0","Smove*w1","Smove*w2"]# + [f"Smove*w{k}" for k in range(Uw.shape[1])]

			#--- libraries: [1, g] for state; identity for inputs; auto-cross terms ---
			goal_funcs = [lambda x,Ux,Us,Um,Uj,Uw0,Uw1,Uw2: Ux,
						lambda x,Ux,Us,Um,Uj,Uw0,Uw1,Uw2: Us,
						lambda x,Ux,Us,Um,Uj,Uw0,Uw1,Uw2: Um,
						lambda x,Ux,Us,Um,Uj,Uw0,Uw1,Uw2: Uj,
						lambda x,Ux,Us,Um,Uj,Uw0,Uw1,Uw2: Uw0,
						lambda x,Ux,Us,Um,Uj,Uw0,Uw1,Uw2: Uw1,
						lambda x,Ux,Us,Um,Uj,Uw0,Uw1,Uw2: Uw2,
						lambda x,Ux,Us,Um,Uj,Uw0,Uw1,Uw2: x*Us,
						lambda x,Ux,Us,Um,Uj,Uw0,Uw1,Uw2: x*Uw0,
						lambda x,Ux,Us,Um,Uj,Uw0,Uw1,Uw2: x*Uw1,
						lambda x,Ux,Us,Um,Uj,Uw0,Uw1,Uw2: x*Uw2]
			goal_func_names = [lambda x,Ux,Us,Um,Uj,Uw0,Uw1,Uw2: "Sset*x",
						lambda x,Ux,Us,Um,Uj,Uw0,Uw1,Uw2: "Sset",
						lambda x,Ux,Us,Um,Uj,Uw0,Uw1,Uw2: "Smove*uD",
						lambda x,Ux,Us,Um,Uj,Uw0,Uw1,Uw2: "w_jump",
						lambda x,Ux,Us,Um,Uj,Uw0,Uw1,Uw2: "Smove*w0",
						lambda x,Ux,Us,Um,Uj,Uw0,Uw1,Uw2: "Smove*w1",
						lambda x,Ux,Us,Um,Uj,Uw0,Uw1,Uw2: "Smove*w2",
						lambda x,Ux,Us,Um,Uj,Uw0,Uw1,Uw2: "g*Sset",
						lambda x,Ux,Us,Um,Uj,Uw0,Uw1,Uw2: "(-g*Smove*w0)",
						lambda x,Ux,Us,Um,Uj,Uw0,Uw1,Uw2: "(-g*Smove*w1)",
						lambda x,Ux,Us,Um,Uj,Uw0,Uw1,Uw2: "(-g*Smove*w2)"]
		elif len(Uw)==2:
			u_names = ["Sset*x", "Sset", "Smove*uD", "w_jump","Smove*w0","Smove*w1"]# + [f"Smove*w{k}" for k in range(Uw.shape[1])]

			#--- libraries: [1, g] for state; identity for inputs; auto-cross terms ---
			goal_funcs = [lambda x,Ux,Us,Um,Uj,Uw0,Uw1: Ux,
						lambda x,Ux,Us,Um,Uj,Uw0,Uw1: Us,
						lambda x,Ux,Us,Um,Uj,Uw0,Uw1: Um,
						lambda x,Ux,Us,Um,Uj,Uw0,Uw1: Uj,
						lambda x,Ux,Us,Um,Uj,Uw0,Uw1: Uw0,
						lambda x,Ux,Us,Um,Uj,Uw0,Uw1: Uw1,
						lambda x,Ux,Us,Um,Uj,Uw0,Uw1: x*Us,
						lambda x,Ux,Us,Um,Uj,Uw0,Uw1,: x*Uw0,
						lambda x,Ux,Us,Um,Uj,Uw0,Uw1: x*Uw1]
			goal_func_names = [lambda x,Ux,Us,Um,Uj,Uw0,Uw1: "Sset*x",
						lambda x,Ux,Us,Um,Uj,Uw0,Uw1: "Sset",
						lambda x,Ux,Us,Um,Uj,Uw0,Uw1: "Smove*uD",
						lambda x,Ux,Us,Um,Uj,Uw0,Uw1: "w_jump",
						lambda x,Ux,Us,Um,Uj,Uw0,Uw1: "Smove*w0",
						lambda x,Ux,Us,Um,Uj,Uw0,Uw1: "Smove*w1",
						lambda x,Ux,Us,Um,Uj,Uw0,Uw1: "g*Sset",
						lambda x,Ux,Us,Um,Uj,Uw0,Uw1: "(-g*Smove*w0)",
						lambda x,Ux,Us,Um,Uj,Uw0,Uw1: "(-g*Smove*w1)"]
		else:
			u_names = ["Sset*x", "Sset", "Smove*uD", "w_jump","Smove*w0"]# + [f"Smove*w{k}" for k in range(Uw.shape[1])]

			#--- libraries: [1, g] for state; identity for inputs; auto-cross terms ---
			goal_funcs = [lambda x,Ux,Us,Um,Uj,Uw0: Ux,
						lambda x,Ux,Us,Um,Uj,Uw0: Us,
						lambda x,Ux,Us,Um,Uj,Uw0: Um,
						lambda x,Ux,Us,Um,Uj,Uw0: Uj,
						lambda x,Ux,Us,Um,Uj,Uw0: Uw0,
						lambda x,Ux,Us,Um,Uj,Uw0: x*Us,
						lambda x,Ux,Us,Um,Uj,Uw0,: x*Uw0]
			goal_func_names = [lambda x,Ux,Us,Um,Uj,Uw0: "Sset*x",
						lambda x,Ux,Us,Um,Uj,Uw0: "Sset",
						lambda x,Ux,Us,Um,Uj,Uw0: "Smove*uD",
						lambda x,Ux,Us,Um,Uj,Uw0: "w_jump",
						lambda x,Ux,Us,Um,Uj,Uw0: "Smove*w0",
						lambda x,Ux,Us,Um,Uj,Uw0: "g*Sset",
						lambda x,Ux,Us,Um,Uj,Uw0: "(-g*Smove*w0)"]
		
		goal_lib = ps.CustomLibrary(library_functions=goal_funcs,function_names=goal_func_names)


		#sindy_opt = ps.optimizers.sbr.SBR(
		#	num_warmup=10, num_samples=100,
		#	mcmc_kwargs={"seed": 2813308004, "num_chains": 10}
		#)
		#sindy_opt = ps.STLSQ(threshold=5e-4)

		goal_model = ps.SINDy(
			optimizer= ps.optimizers.SSR(alpha=0.05, criteria="model_residual"),
			feature_library=goal_lib,
			feature_names=["g"]+u_names,
			discrete_time=False,
		)

		goal_model.fit(
			x=g_mid.reshape(-1, 1),        # state: g
			u=U_goal,                      # inputs: [S_set*x, S_set, S_move*u_D, w_jump, S_move*w_k...]
			t=t[1:],                       # leftover, but not needed since x_dot given
			x_dot=g_dot.reshape(-1, 1),    # target derivative
		)

		goal_model.print()

		return goal_model

	# Computes N(x | loc, var) with var clamped by min_var
	def norm_pdf_np(self,x, loc, var, min_var):
		var = np.maximum(var, min_var)
		inv_s = 1.0 / np.sqrt(var)
		z = (x - loc) * inv_s
		return _INV_SQRT_2PI * inv_s * np.exp(-0.5 * z * z)
	
	# parallel workers for the estimating the jump-drift-diffusion probability.
	def dens_for_k_chunked(self,
		X_mesh, DT_mesh, lamdt,
		x0,D2, diffusion_is_variance_rate, min_var,
		b, mu_jump, sig2_jump,
		max_terms=5,
		chunk=8):
		# Output type float32 to reduce memory
		X_mesh  = np.asarray(X_mesh,  dtype=np.float32)
		DT_mesh = np.asarray(DT_mesh, dtype=np.float32)
		lamdt   = np.asarray(lamdt,   dtype=np.float32)

		x0 = np.float32(x0)
		D2 = np.float32(D2)
		min_var = np.float32(min_var)
		sig2_jump = np.float32(sig2_jump)
		# scalar multiplier for continuous variance over delta_t
		rate = D2 if diffusion_is_variance_rate else np.float32(2.0) * D2

		out = np.empty_like(X_mesh, dtype=np.float32)

		# Iterate chunks along last axis (can choose any axis)
		for s in range(0, X_mesh.shape[-1], chunk):
			e = min(s + chunk, X_mesh.shape[-1])

			Xc = X_mesh[..., s:e]
			DTc = DT_mesh[..., s:e]
			lamdt_c = lamdt[..., s:e]

			mean0 = x0 + np.float32(b) * DTc
			sigma2_cont_c = np.maximum(rate * DTc, min_var)

			# Poisson weights, computed recursively (array-valued because lamdt is array)
			w = np.exp(-lamdt_c).astype(np.float32, copy=False)  # i=0 weight

			# i=0 term
			dens = w * self.norm_pdf_np(Xc, mean0, sigma2_cont_c, min_var)

			# i=1..max_terms-1
			# Avoid cumw/tail check because max_terms is small and fixed.
			for i in range(1, max_terms):
				w = w * (lamdt_c / np.float32(i))
				loc_i = mean0 + np.float32(i) * mu_jump
				var_i = sigma2_cont_c + np.float32(i) * sig2_jump
				dens += w * self.norm_pdf_np(Xc, loc_i, var_i, min_var)

			out[..., s:e] = dens.astype(np.float32, copy=False)

		return out
	
	# Median absolute deviation that handles nans
	def mad_nan(self,x):
		x = np.asarray(x, dtype=np.float32)
		med = np.nanmedian(x)
		return float(np.nanmedian(np.abs(x - med)))

	# standard normal CDF
	def Phi(self,z):  
		return 0.5 * (1.0 + erf(z / np.sqrt(2.0)))

	# from eye gaze inspired work, we usually rolling window the points for the next 2 functions
	def rolling_mean(self,x, w):
		k = np.ones(w, dtype=float) / w
		return np.convolve(x, k, mode='same')

	def rolling_var(self,x, w):
		m  = self.rolling_mean(x, w)
		m2 = self.rolling_mean(x**2, w)
		return np.maximum(m2 - m**2, 0.0)

	# This is the ECOD algorith with a bit of a twist. 
	# normally ECOD ends with outlier_score_neglog, however,
	# we found an additional filter of a huber loss allows for better selection.
	# afterwards, we say exceptional points are jumps if they are beyond a tukey rule.
	def Get_robust_outliers_v2(self,data):
		x = np.asarray(data,dtype=np.float32)
		n = x.size
		if n==0:
			return np.array([], dtype=np.float32), np.array([], dtype=np.float32)
		if n==1:
			return np.array([0.0], dtype=np.float32), np.array([0.0], dtype=np.float32)

		xs = np.sort(x)
		# LEFT ECDF and RIGHT ECDF fast function
		left = np.searchsorted(xs, x, side="right") / n
		right = (n - np.searchsorted(xs, x, side="left")) / n

		skew_meas = skew(x)
		outlier_score = right if skew_meas > 0 else left
		eps = np.finfo(np.float32).tiny
		outlier_score = np.clip(outlier_score,eps,1.0)
		outlier_score_neglog = -np.log(outlier_score)
		med = np.median(outlier_score_neglog)
		mad_value = self.mad_nan(outlier_score_neglog)  # assumed scalar
		delta = 1.5 * mad_value
		r = outlier_score_neglog - med
		ar = np.abs(r)
		# huber losses will make it more robust: 0.5 r^2 for |r|<=delta, else delta*(|r|-0.5*delta)
		losses = np.where(ar <= delta, 0.5 * r * r, delta * (ar - 0.5 * delta))

		# Tukey cutoff for outlier points?
		p97_5 = np.percentile(losses, 97.5)
		q75, q25 = np.percentile(losses, [75, 25])
		outlier_cutoff_val = p97_5 + 1.5 * (q75 - q25)

		true_jumps = (losses >= outlier_cutoff_val).astype(np.float32)
		return true_jumps,losses



	def pdf_one_step_from_sindy(self,x0, xt, dt,
		model_drift,              # SINDy model: b(x,u)  (continuous-time)
		model_diff,               # SINDy model: D2(x)   (variance rate of diffusion)
		model_jump,               # SINDy model: lambda(x) (jump intensity)
		u_candidate=None,         # scalar goal used as 'u' when evaluating drift
		model_jump_var=None,      # optional SINDy model: sigma^2_xi(x)
		mu_jump_fn=None,          # optional callable (x0,u)->mu_xi ; default 0
		max_terms=5,             # max Poisson mixture terms
		tail_tol=1e-10,           # stop when remaining tail mass < tail_tol
		min_var=1e-12,            # guard against numerics
		diffusion_is_variance_rate=True  # True if model_diff predicts variance rate
		):
		"""
		Return p( X_{t+dt}=xt | X_t=x0, u=u_candidate ) under
		a jump-diffusion with drift b, diffusion D2, intensity lambda,
		and Gaussian jump sizes.
		"""
		# --- Evaluate local coefficients at x0 (and u) ---
		x_arr = x0#np.array([[x0]], dtype=float)

		# drift b(x,u)
		if u_candidate is None:
			b = float(model_drift.predict(x_arr))  # if your drift was fit without u
		else:
			b = float(model_drift.predict(x_arr, u=np.array([[float(u_candidate)]], dtype=np.float32)))

		# diffusion variance over dt
		D2 = float(model_diff.predict(x_arr))  # ≈ variance rate (σ^2) by our convention
		sigma2_cont = (D2 if diffusion_is_variance_rate else 2.0*D2) * dt
		sigma2_cont = max(sigma2_cont, min_var)

		# jump intensity and jump-size variance/mean
		lam = max(0.0, float(model_jump.predict(x_arr)))
		if model_jump_var is not None:
			sig2_jump = max(min_var, float(model_jump_var.predict(x_arr)))
		else:
			sig2_jump = 0.0  # no extra jump variance model supplied
		mu_jump = 0.0 if mu_jump_fn is None else float(mu_jump_fn.predict(x_arr))

		# --- Compound-Poisson + diffusion mixture ---
		try:
			lam = 1/(3*lam/25)
		except Exception as e:
			lam = 1/(3*np.finfo(np.float32).smallest_normal/25)

		lamdt = lam * dt
		mean0 = x0 + b * dt

		# Recurrence for Poisson weights to avoid factorial overflow
		weight = np.exp(-lamdt)  # i = 0
		dens = weight * norm.pdf(xt, loc=mean0, scale=np.sqrt(sigma2_cont))

		cumw = weight
		for i in range(1, max_terms):
			weight *= lamdt / i
			loc_i   = mean0
			var_i   = sigma2_cont
			if sig2_jump > 0.0:
				loc_i += i * mu_jump
				var_i += i * sig2_jump
			dens += weight * norm.pdf(xt, loc=loc_i, scale=np.sqrt(max(var_i, min_var)))
			cumw += weight
			if (1.0 - cumw) < tail_tol:
				break

		return dens


	def goal_posterior_from_sindy(self,x0, xt, dt, goals, goal_priors,model_drift, model_diff, model_jump,model_jump_var=None, mu_jump_fn=None):
		# likelihood for each goal
		likes = np.array([
			self.pdf_one_step_from_sindy(
				x0, xt, dt,
				model_drift, model_diff, model_jump,
				u_candidate=g,
				model_jump_var=model_jump_var,
				mu_jump_fn=mu_jump_fn
			)
			for g in goals
		])

		# Bayes rule
		numer = likes * np.asarray(goal_priors, dtype=float)
		denom = numer.sum()
		post  = numer / denom if denom > 0 else np.full_like(numer, 1.0/len(numer))
		return post, likes
	
	
	# Initially I thought it ade sense to get posterior, but it is really likelihood
	# Likelihood p(x | x0, dt, g_k) per grid cell we want then later we start marginalizing.
	# Computes p(g | X_{t+dt}=x) for every (x, dt) on a mesh.
	def goal_posterior_from_sindy_grid(self,x0,X_mesh, DT_mesh,goals,model_drift, model_diff, model_jump,model_jump_var=None, mu_jump_fn=None,max_terms=5, tail_tol=1e-10, min_var=1e-12,diffusion_is_variance_rate=False,executor=None):
		"""
		State at time t x0 : float
		X_mesh : ndarray, shape (nx, ndt)
		DT_mesh : ndarray, same shape as X_mesh
		goals : array-like, shape (K,)
		model_* : SINDy models as used elsewhere.

		output is likes : ndarray, shape (K, nx, ndt)
		"""
		X_mesh = np.asarray(X_mesh, dtype=np.float32)
		DT_mesh = np.asarray(DT_mesh, dtype=np.float32)

		if X_mesh.shape != DT_mesh.shape:
			raise ValueError("X_mesh and DT_mesh must have identical shape.")
		grid_shape = X_mesh.shape

		K = len(goals)
		
		# Coefficients at x0 (do once)
		x_arr = np.array([[float(x0)]], dtype=np.float32)

		# Diffusion variance over dt
		D2 = float(model_diff.predict(x_arr)[0,0]) 
		# we used to do this here, but it is actually faster in the parallel workers so, we do it there now... 
		# sigma2_cont = (D2 if diffusion_is_variance_rate else 2.0 * D2) * DT_mesh 
		# sigma2_cont = np.maximum(sigma2_cont, min_var) # Jump intensity and jump-size variance/mean 
		

		# jump intensity over dt 
		lam = np.maximum(0.0, float(model_jump.predict(x_arr)[0,0])) 

		# x^4/dt /(3*(x^2/5)^2)
		# x^4/dt * 1/(3*(x^4)/25)
		#lamda_jump = 1/dt * 25/(3)
		try:
			lam = 1/(3*lam/25)
		except Exception as e:
			lam = 1/(3*np.finfo(np.float32).smallest_normal/25)

		lamdt = (lam) * DT_mesh 

		# Diffusion+Jump variance over dt 
		if model_jump_var is not None: 
			sig2_jump = np.maximum(min_var, (float((model_jump_var.predict(x_arr)[0,0])-2.0*D2)/lam)) 
		else: 
			sig2_jump = 0.0 

		# Goal-dependent drift and jump mean 
		b_per_goal = np.empty(K, dtype=float) 
		mu_jump_per_goal = np.empty(K, dtype=float) 
		for k, g in enumerate(goals): 
			try: 
				b_per_goal[k] = float(model_drift.predict(x_arr, u=np.array([[float(g)]], dtype=np.float32))[0,0]) 
			except TypeError: 
				b_per_goal[k] = float(model_drift.predict(x_arr)[0,0]) 
				#mu_jump_per_goal[k] = 0.0 
			#mu_jump_per_goal[k] = 0.0 if mu_jump_fn is None else np.sqrt(np.maximum(sig2_jump, 0.0)) * np.sqrt(2.0/np.pi) # E|J| [m] 
			mu_jump_per_goal[k] = np.sqrt(sig2_jump) * np.sqrt(2.0/np.pi) # E|J| [m] 
		
		likes = np.empty((K,) + grid_shape, dtype=np.float32) 
		
		# Likelihood on the grid for each goal 
		
		x0 = np.float32(x0)

		def worker(k):
			dens = self.dens_for_k_chunked(
			X_mesh, DT_mesh, lamdt,
			x0, D2, diffusion_is_variance_rate, min_var,
			b_per_goal[k], mu_jump_per_goal[k], sig2_jump,
			max_terms=max_terms,
			chunk=8)
			return k, dens

		executor = executor or self.pool
		for k, dens in executor.map(worker, range(K)):
			likes[k, ...] = dens

		
		return None, likes
	
	
	def simulate_jdd(self,t, x0, g0,drift_model, diff_model, jump_model, jump_diff_model,known_goals=None, goal_model=None,rng=None, stochastic=True,prediction_horizon=20):
		"""
		Simulate x and g forward on grid t using fitted SINDy models.
		If goal_model is None, g is held constant.
		"""
		eps = 1e-12
		rng = np.random.default_rng() if rng is None else rng

		t = np.asarray(t, float)
		x = np.empty_like(t)
		g = np.empty_like(t)
		x[0] = float(x0)
		g[0] = float(g0)

		# scales and helpers
		print(np.abs(drift_model.predict(x=np.c_[x0], u=np.c_[g0])) + eps)
		#v0 =  np.nanmedian(np.abs(drift_model.predict(x=np.c_[x0], u=np.c_[g0]))) + eps
		v0 =  np.abs(drift_model.predict(x=np.c_[x0], u=np.c_[g0])) + eps

		lam_floor = 1e-6
		# proximity scale
		if known_goals is not None and len(known_goals) > 1:
			ell = np.median(np.diff(np.sort(np.asarray(known_goals, float)))) + eps
		else:
			ell = 1.0

		for i in range(prediction_horizon):
			dt = t[i+1]-t[i]
			xi = np.array([[x[i]]])
			gi = np.array([[g[i]]])

			# KM pieces from models
			f  = float(drift_model.predict(x=xi, u=gi))               # D1
			B  = float(diff_model.predict(x=xi))                       # B
			S2 = float(jump_diff_model.predict(x=xi))                  # total 2nd-moment rate
			lam= max(float(jump_model.predict(x=xi)), 0.0)             # λ
			B  = max(B, 0.0)
			S2 = max(S2, 0.0)
			lam_eff = max(lam, lam_floor)
			sig2 = max(S2 - 2.0*B, 0.0) / lam_eff                      # σ_J^2
			sigJ = np.sqrt(sig2)

			# drift direction and jump “speed” for gates
			u_D = np.tanh(f / (v0 + eps))
			muJ = np.sqrt(2.0/np.pi)*sigJ
			lam_mu = lam * muJ
			S_set,S_move,S_jump,u_D,w_jump,w_k = self.get_dispersion_and_movement_of_trajectory(self,dX,f,x[:i],known_goals,lam_mu,lam)
			#S_set,S_move,S_jump,u_D,w_jump,w_k = psych_obj.get_dispersion_and_movement_of_trajectory(dX,f,Xt,unique_rows[:,0],lam_mu,lambda_jump)


			# movement/settled from simulated increments (short window)
			if i == 0:
				R = 0.0
			else:
				w = max(5, min(25, i))                                 # 5..25 samples
				dxw = np.abs(np.diff(x[max(0, i-w):i+1]))
				m_abs = dxw.mean() if dxw.size else 0.0
				v_abs = dxw.var()  if dxw.size else 0.0
				R = v_abs / (m_abs + eps)
			theta_s = 0.0  # center at 0 for sim (R small ⇒ settled)
			rho_s   = 1.0
			S_set  = 0.5*(1.0 + erf((theta_s - R)/np.sqrt(2.0)))
			S_move = 1.0 - S_set

			# jump gate proportional to jump vs drift magnitude
			v_floor = 0.1*(abs(f)+np.sqrt(S2)+eps)
			S_jump = (lam_mu)/(lam_mu + abs(f) + v_floor)
			S_jump *= S_move
			w_jump = S_jump * lam_mu * u_D                              # [m/s]

			# per-goal proximity weights
			if known_goals is not None and len(known_goals) > 0:
				gk = np.asarray(known_goals, float)
				wexp = np.exp(-0.5*((x[i]-gk)/ell)**2)
				wk = wexp / (wexp.sum() + eps)
			else:
				wk = np.zeros(0)

			# update g
			if goal_model is not None:
				# build U_goal = [Sset*x, Sset, Smove*uD, w_jump, Smove*wk...]
				U_goal = [S_set*x[i], S_set, S_move*u_D, w_jump]
				U_goal += list(S_move*wk)
				U_goal = np.column_stack(U_goal)
				
				gdot = float(goal_model.predict(x=gi, u=U_goal))
				g[i+1] = g[i] + dt*gdot
			else:
				g[i+1] = g[i]  # hold goal if no goal model

			# update x (Euler–Maruyama + compound Poisson)
			if stochastic:
				dW = rng.normal(0.0, np.sqrt(max(dt,0.0)))
				brown = np.sqrt(2.0*B)*dW
				Nj = rng.poisson(lam*max(dt,0.0))
				print(" the following are in loop: ")
				print(lam*dt)
				print(sigJ)
				print(Nj)

				jump_sum = rng.normal(0.0, sigJ, size=Nj).sum() if Nj>0 and sigJ>0 else 0.0
				print(jump_sum)
			else:
				brown = 0.0
				jump_sum = 0.0

			x[i+1] = x[i] + f*dt + brown + jump_sum

		return x, g










