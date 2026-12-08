import functools
import numpy as np
from utilities.Settings import Settings
import platform
from utilities.state_utilities import *
import time  # Import time module
from numba import jit


class LidarHelper:
    def __init__(self):

        # General information about lidar

        self.covered_angle_deg = Settings.LIDAR_COVERED_ANGLE_DEG
        self.covered_angle_rad = np.deg2rad(self.covered_angle_deg)
        
        self.num_scans_total = Settings.LIDAR_NUM_SCANS
        self.all_lidar_indices = np.arange(self.num_scans_total)

        self.all_angles_rad = np.linspace(
            -self.covered_angle_rad/2.0,
            self.covered_angle_rad/2.0,
            self.num_scans_total
        )

        if Settings.LIDAR_PROCESSED_ANGLE_DEG == 'max':
            self.processed_angle_deg = self.covered_angle_deg
        else:
            self.processed_angle_deg = Settings.LIDAR_PROCESSED_ANGLE_DEG

        self.num_scan_indices_within_processed_angle = 2*np.ceil(0.5*self.num_scans_total*(self.processed_angle_deg/self.covered_angle_deg))

        half_unprocessed_indices = (self.num_scans_total-self.num_scan_indices_within_processed_angle)/2
        self.scan_indices_within_processed_angle = np.arange(self.num_scans_total)[int(np.ceil(half_unprocessed_indices)):self.num_scans_total-int(np.floor(half_unprocessed_indices))]

        self.processed_number_of_scans = None
        self.decimation = None

        if Settings.LIDAR_MODE == 'decimation':
            self.decimation = Settings.LIDAR_DECIMATION
            self.processed_scan_indices = self.scan_indices_within_processed_angle[::self.decimation]
        elif Settings.LIDAR_MODE == 'custom indices':
            self.processed_scan_indices = self.get_custom_processed_scan_indices()
            self.decimation = self.num_scans_total/len(self.processed_scan_indices)
        else:
            raise NotImplementedError


        # Initialize data
        self.processed_number_of_scans = len(self.processed_scan_indices)
        self.processed_angles_rad = self.all_angles_rad[self.processed_scan_indices]
        
        self.all_lidar_ranges = np.zeros(self.num_scans_total, dtype=np.float32)
        self.processed_ranges = np.zeros_like(self.processed_scan_indices, dtype=np.float32)

        self.processed_points_relative_to_car = np.zeros((self.processed_number_of_scans, 2), dtype=np.float32)
        self.processed_points_map_coordinates = np.zeros((self.processed_number_of_scans, 2), dtype=np.float32)
        
        self.all_points_relative_to_car = None
        self.all_points_map_coordinates = None

        # CORRUPT LIDAR
        self.max_corrupted_ratio = Settings.LIDAR_MAX_CORRUPTED_RATIO
        self.max_number_of_corrupted_indices = int(np.floor(self.max_corrupted_ratio*self.processed_number_of_scans))
        self.corrupted_indices_of_processed_ranges = None

        self.lidar_names = None

    def reset(self):
        self.all_lidar_ranges = None
        self.processed_ranges = None
        self.processed_points_relative_to_car = None
        self.processed_points_map_coordinates = None
        self.all_points_relative_to_car = None
        self.all_points_map_coordinates = None
        self.corrupted_indices_of_processed_ranges = None
        self.lidar_names = None

    # Call on every state update
    def update_ranges(self, all_lidar_ranges, car_state = None):
        self.all_lidar_ranges = all_lidar_ranges
        self.processed_ranges = all_lidar_ranges[self.processed_scan_indices]
        self.processed_points_relative_to_car = get_points_from_ranges(self.processed_ranges, self.processed_angles_rad)
        # self.all_points_relative_to_car = get_points_from_ranges(all_lidar_ranges, self.all_angles_rad)
        
        if car_state is not None:
            self.processed_points_map_coordinates = transform_points_from_car_to_global(car_state, self.processed_points_relative_to_car)
            # self.all_points_map_coordinates = transform_points_from_car_to_global(car_state, self.all_points_relative_to_car)
            
        if Settings.LIDAR_PLOT_SCANS:
            self.plot_lidar_data()

    

            
    def indices_from_pandas(self, data):
        lidar_col = [col for col in data if col.startswith('LIDAR')]
        processed_scan_indices = [int(lidar_col[i][len('LIDAR_'):]) for i in range(len(lidar_col))]
        return processed_scan_indices

    # Get names for processed data only
    def get_processed_ranges_names(self):
        self.lidar_names = ['LIDAR_' + str(i).zfill(4) for i in self.processed_scan_indices]
        return self.lidar_names
    
    # Get names for all lidar data (large)
    def get_all_lidar_ranges_names(self):
        self.lidar_names = ['LIDAR_' + str(i).zfill(4) for i in self.all_lidar_indices]
        return self.lidar_names
    
    # For training purposes
    def corrupt_lidar_set_indices(self):
        number_of_corrupted_indices = np.random.randint(0, self.max_number_of_corrupted_indices+1)
        self.corrupted_indices_of_processed_ranges = np.random.choice(np.arange(self.processed_number_of_scans), (number_of_corrupted_indices,), replace=False)

    def corrupt_datafile(self, data):

        lidar_indices = self.indices_from_pandas(data)
        self.reinitialized_LIDAR_with_custom_processed_scan_indices(lidar_indices)
        lidar_col = self.get_processed_ranges_names()

        df_data_lidar = data.loc[:, lidar_col]
        df_data_lidar[df_data_lidar > 10.0] = 0.0
        for k in range(len(df_data_lidar)):
            self.corrupt_lidar_set_indices()
            df_data_lidar.iloc[k, self.corrupted_indices_of_processed_ranges] = 0.0

        # count = (df_data_lidar == 0.0).sum() See how many scans are corrupted

        data.loc[:, lidar_col] = df_data_lidar
        return data

    def reinitialized_LIDAR_with_custom_processed_scan_indices(self, processed_scan_indices):
        self.processed_scan_indices = processed_scan_indices

        self.processed_number_of_scans = len(self.processed_scan_indices)
        self.processed_angles_rad = self.all_angles_rad[self.processed_scan_indices]
        self.processed_ranges = None

        self.processed_points_relative_to_car = np.zeros((self.processed_number_of_scans, 2), dtype=np.float32)
        self.processed_points_map_coordinates = np.zeros((self.processed_number_of_scans, 2), dtype=np.float32)

    def plot_lidar_data(self):
        from matplotlib import pyplot as plt
        import matplotlib

        if platform.system() == 'Darwin':
            matplotlib.use('MacOSX')
        if self.processed_ranges is not None:
            plt.clf()
            plt.ion()
            plt.plot(self.processed_ranges)
            plt.show()
            time.sleep(0.01)  # Pause for 1 second to allow the plot to render



#Move jit functions out of the class
@jit(nopython=True)
def get_points_from_ranges(ranges, angles_rad):
    p1 = ranges * np.cos(angles_rad)
    p2 = ranges * np.sin(angles_rad)
    return np.stack((p1, p2), axis=1)

def get_lidar_offset_x() -> float:
    """Lidar x offset in the car frame [m]: ``lidar_x`` of the controller's car file
    (Settings.CONTROLLER_CAR_PARAMETER_FILE). The simulated lidar uses ``lidar_x`` of
    the simulated car's file (utilities/lidar_simulator.py).
    """
    return _lidar_x_from_car_file(Settings.CONTROLLER_CAR_PARAMETER_FILE)


@functools.lru_cache(maxsize=None)
def _lidar_x_from_car_file(car_parameter_file: str) -> float:
    from utilities.car_files.vehicle_parameters import VehicleParameters
    return float(VehicleParameters(car_parameter_file).lidar_x)


# @jit(nopython=True)
def transform_points_from_car_to_global(car_state, points_relative_to_car):
    car_x, car_y = car_state[POSE_X_IDX], car_state[POSE_Y_IDX]
    c, s = car_state[POSE_THETA_COS_IDX], car_state[POSE_THETA_SIN_IDX]
    points_dtype = points_relative_to_car.dtype
    R = np.array([[c, -s], [s, c]], dtype=points_dtype)
    
    # LIDAR offset in car coordinates
    lidar_offset = np.array([get_lidar_offset_x(), 0.0], dtype=points_dtype)
    
    # Adjust points relative to car by the LIDAR offset
    adjusted_points = points_relative_to_car + lidar_offset
    
    translation = np.array([car_x, car_y], dtype=points_dtype)
    return np.dot(adjusted_points, R.T) + translation


if __name__ == '__main__':
    import pandas as pd
    df = pd.read_csv('./ExperimentRecordings/F1TENTH_Blank-MPPI-1__2023-05-22_13-55-34.csv', comment='#')
    Lidar = LidarHelper()
    df_new = Lidar.corrupt_datafile(df)
    pass
