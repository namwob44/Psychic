import numpy as np
import os
from pathlib import Path
import pandas as pd

class GetTrajectoryData:
	def __init__(self,base_path,threshold):
		self.threshold = threshold
		self.base_path = base_path
		self.results = {}
		self.single_results ={}

	def split_array(self,arr: np.ndarray):
		"""
		We have multiple runs/trajectories per trial file. There should be 3 trials per file.
		pump in the whole data frame, then the empty row, or if dt has exceeded 5 seconds, consider it the split of the runs.

		"""
		# last column is time, so straight diff is deltas
		diffs = np.diff(arr[:, -1])
		idx = np.where(np.abs(diffs) > self.threshold)[0]

		i1, i2 = idx[0], idx[1]
		seg1 = arr[0 : i1 + 1, :]
		seg2 = arr[i1 + 1 : i2 + 1, :]
		seg3 = arr[i2 + 1 :      , :]
		return seg1, seg2, seg3

	def process_single_goal_folders(self):
		base = Path(self.base_path)
		print(base)

		for folder in base.iterdir():
			if not folder.is_dir():
				continue
			folder_dict = {}
			for csv_path in folder.glob("*.csv"):
				# load into numpy array
				df = pd.read_csv(csv_path, engine='python',
				on_bad_lines='skip',    # drop any line that doesn’t match
				sep=','                 # explicitly comma-separated
				)
				arr = df.iloc[:, [0,1,2,3]].to_numpy()
				arr = np.column_stack( ([0.242321921]*np.ones((arr.shape[0],1)), -0.320629026*np.ones((arr.shape[0],1)),0.050643445*np.ones((arr.shape[0],1)),arr[:,1:], arr[:,0] ) )
				try:
					print(f"we trying file {csv_path.name} in '{folder.name}'")
					folder_dict[csv_path.name] = arr
				except ValueError as e:
					print(f"Skipping {csv_path.name} in '{folder.name}': {e}")
			if folder_dict:
				self.single_results[folder.name] = folder_dict

		return self.single_results
	def process_arbitration_folders(self):
		"""
		Walk through each subfolder in `base_path`, read all .csv files,
		arbitration paper doesn't have splits like Intent and WE-filter one. WE-filter has cleanest data.
		-------
		results is output as dict like: results[folder_name][csv_filename] = (seg1, seg2, seg3)
		"""
		base = Path(self.base_path)

		for folder in base.iterdir():
			if not folder.is_dir():
				continue
			folder_dict = {}
			for csv_path in folder.glob("*.csv"):
				# load into numpy array
				df = pd.read_csv(csv_path, engine='python',
				on_bad_lines='skip',    # drop any line that doesn’t match format?
				sep=','                
				)

				if "Standard" in csv_path.name:
					cols = [0,1,2, 20, 21, 22, -1]
					print(f"Reading Standard Dataset Trajectories")
				elif "Component" in csv_path.name:
					cols = [0,1,2, 18, 19, 20, -1]
					print(f"Reading Component Dataset Trajectories")
				else:
					cols = [0,1,2, 12, 13, 14, -1]
					print(f"Reading WE-Filter and MDA Dataset Trajectories")
					#if "filter_data" in base_path:

				arr = df.iloc[:, cols].to_numpy()
				try:
					print(f"we trying file {csv_path.name} in '{folder.name}'")
					folder_dict[csv_path.name] = arr
				except ValueError as e:
					print(f"Skipping {csv_path.name} in '{folder.name}': {e}")
			if folder_dict:
				self.results[folder.name] = folder_dict

		return self.results
	def process_folders(self):
		"""
		Just a copy of above function cause processing was weird for the paper versions.
		We can actually split the data automatically in the WE-filter paper, so it makes it easier.
		Walk through each subfolder in `base_path`, read all .csv files,
		-------
		results : results is output as dict like: results[folder_name][csv_filename] = (seg1, seg2, seg3)

		"""
		base = Path(self.base_path)

		for folder in base.iterdir():
			if not folder.is_dir():
				continue
			folder_dict = {}
			for csv_path in folder.glob("*.csv"):
				df = pd.read_csv(csv_path, engine='python',
				on_bad_lines='skip',    
				sep=','                
				)

				if "Standard" in csv_path.name:
					cols = [0,1,2, 20, 21, 22, -1]
					print(f"Reading Standard Dataset Trajectories")
				elif "Component" in csv_path.name:
					cols = [0,1,2, 18, 19, 20, -1]
					print(f"Reading Component Dataset Trajectories")
				else:
					cols = [0,1,2, 12, 13, 14, -1]
					print(f"Reading WE-Filter and MDA Dataset Trajectories")
					#if "filter_data" in base_path:

				arr = df.iloc[:, cols].to_numpy()
				try:
					print(f"we trying folder {csv_path.name} in '{folder.name}'")
					# HEre is the main difference in this function vs the other one.
					segs = self.split_array(arr)
					folder_dict[csv_path.name] = segs
				except ValueError as e:
					print(f"Skipping {csv_path.name} in '{folder.name}': {e}")

			if folder_dict:
				self.results[folder.name] = folder_dict

		return self.results
	

