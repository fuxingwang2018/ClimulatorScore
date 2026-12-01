import xarray as xr
import stats_tools
import numpy as np
import sys
import pandas as pd
print("xarray:", xr.__version__)
print("pandas:", pd.__version__)

def get_data(experiment_dict, variables, unit_convert, time_idx_range):

    # common period for GAN and CNN: 2009-01-01 to 2009-12-28
    """
    index_range = {\
        'CNN':   [0, 1460], \
        'SRGAN': [0, 1460], \
        'SRGANCOR01': [0, 1460], \
        'SRGANCOR05': [0, 1460], \
        'HCLIM': [13152, 14612], \
        #'HCLIM': [14612, 16072], \
        }
    """

    var_name_modify = {\
        #'tas': {'CNN': 'test', 'CNN_WTNOROG': 'test', 'CNN_NTNOROG': 'test',}, \
        'tas': {'CNN': 'tas'}, \
        'hfls': {'CNN': 'test'}, \
        'mrsol': {'CNN': 'test'}, \
        #'pr': {'CNN': 'pr'}, \
        'pr': {'STRIDE': 'prcp', 'CNN': 'test', 'CNN_WT': 'test', 'CNN_NT': 'test', 'CNN_NPNOROG': 'test', 'CNN_WPNOROG': 'pr',}, \
        'snc': {'CNN': 'test'}, \
        }

    key_3km  =  " ".join(next(k for k in experiment_dict if '3km' in str(k)).split()[:2])
    print('key_3km:', key_3km) 
    if '12km' in experiment_dict.items():
        key_12km =  " ".join(next(k for k in experiment_dict if '12km' in str(k)).split()[:2])
        print('key_12km:', key_12km) 

    experiment_val = {}
    lon_dict, lat_dict = {}, {}
    for experiment_name_origin, file_name in experiment_dict.items():
        print('experiment_name_origin, file_name:', experiment_name_origin, file_name)
        method = experiment_name_origin.strip().split()[0]
        #ds = xr.open_dataset(file_name, decode_cf=False)
        ds = xr.open_dataset(file_name, decode_times=True, use_cftime=False)
        print('len variables', len(variables))
        if len(variables) > 1 and all(var in experiment_name_origin for var in variables):
            experiment_name = experiment_name_origin
        else:
            experiment_name = " ".join(experiment_name_origin.split()[:2])
            #experiment_val.setdefault(experiment_name, {})
        #experiment_val[experiment_name] = {}
        experiment_val.setdefault(experiment_name, {})
        
        lat_dict[experiment_name]= ds['lat'].values
        lon_dict[experiment_name]= ds['lon'].values
        print(ds.time.dtype)
        print(ds.time.attrs)

        #if experiment_name == 'CNN 3km':
        #    for var_name in variables:
        #        experiment_val[experiment_name][var_name] = ds[var_name_modify[var_name]['CNN']].values * unit_convert[var_name]  # Convert to mm/day for pr
        #        experiment_val[experiment_name][var_name] = experiment_val[experiment_name][var_name][index_range['CNN'][0]:index_range['CNN'][1]]
        #elif 'HCLIM 3km' in experiment_name_origin or 'HCLIM 12km' in experiment_name_origin:
        if len(variables) > 1 and all(var in experiment_name_origin for var in variables):
            for var_name in variables:
                #daily_ds = ds[var_name].resample(time='1D').mean()
                #experiment_val[experiment_name][var_name] = daily_ds.values * unit_convert[var_name]  # Convert to mm/day for pr
                experiment_val[experiment_name][var_name] = ds[var_name].values * unit_convert[var_name]  # Convert to mm/day for pr
                experiment_val[experiment_name][var_name] = experiment_val[experiment_name][var_name][time_idx_range[str(experiment_name)][var_name]['start_idx'][0]:time_idx_range[str(experiment_name)][var_name]['end_idx'][0]]
        else:
            var_name = experiment_name_origin.strip().split()[-1]
            print('var_name, experiment_name_origin, experiment_name', var_name, experiment_name_origin, experiment_name)
            if 'CNN' in experiment_name or 'STRIDE' in experiment_name:
                #daily_ds = ds[var_name_modify[var_name][method]].resample(time='1D').mean()
                #experiment_val[experiment_name][var_name] = daily_ds.values #* unit_convert[var_name]  # Convert to mm/day for pr
                experiment_val[experiment_name][var_name] = ds[var_name_modify[var_name][method]].values #* unit_convert[var_name]  # Convert to mm/day for pr
            else:
                #print('type of ds[var_name]', type(ds[var_name]))
                #print('type of ds[var_name].values', type(ds[var_name].values))
                #daily_ds = ds[var_name].resample(time='1D').mean()
                #experiment_val[experiment_name][var_name] = daily_ds.values * unit_convert[var_name]  # Convert to mm/day for pr
                experiment_val[experiment_name][var_name] = ds[var_name].values * unit_convert[var_name]  # Convert to mm/day for pr
                print('experiment_val before cut:', experiment_val[experiment_name][var_name].shape)
            experiment_val[experiment_name][var_name] = experiment_val[experiment_name][var_name][time_idx_range[str(experiment_name)][var_name]['start_idx'][0]:time_idx_range[str(experiment_name)][var_name]['end_idx'][0]]
            print('experiment_val:', experiment_val[experiment_name].keys())
        
            #if 'HCLIM 12km' in experiment_name:
            #for psd, keep original 12km, comment the following line
            if '12km' in experiment_name:
                experiment_val[experiment_name][var_name] = stats_tools.upsample_2d_array(experiment_val[experiment_name][var_name], upscale_factor = 4)


        experiment_val[experiment_name][var_name] = np.array(experiment_val[experiment_name][var_name]) 
        # for psd, convert negative precipitaiton to nan
        #if var_name == 'pr':
        #    arr = np.array(experiment_val[experiment_name][var_name], dtype=float)
        #    experiment_val[experiment_name][var_name] = np.where(arr >= 0, arr, np.nan)

        print('experiment_name:', experiment_name, var_name, experiment_val[experiment_name][var_name].shape) #, experiment_val[experiment_name][var_name])
        #print('experiment_name index:', experiment_val[experiment_name][var_name][0].shape)

        #print('experiment_val 12:', experiment_val['HCLIM 12km']) #, var_name, experiment_val[experiment_name][var_name].shape, experiment_val[experiment_name][var_name])
        #print('experiment_val 3:', experiment_val['HCLIM 3km']) #, var_name, experiment_val[experiment_name][var_name].shape, experiment_val[experiment_name][var_name])
        #if 'HCLIM 12km' in experiment_name:

        if '12km' in experiment_name:
            low_res_shape, high_res_shape = experiment_val[experiment_name][variables[0]].shape, experiment_val[key_3km][variables[0]].shape

        """
        #for key_hr, values_hr in var_high_res_adjusted_dict.items():
        #if 'HCLIM 12km' in experiment_name:
        if '12km' in experiment_name:
          for var_name in variables:
            residue_geo = []
            for i in range(len(low_res_shape)):
                print ('high_res_shape[i] % low_res_shape[i]', var_name, i, high_res_shape[i], low_res_shape[i])
                residue_geo.append(high_res_shape[i] % low_res_shape[i])
                if residue_geo[i] != 0:
                    print('Not divisible:', high_res_shape[i], low_res_shape[i], i, residue_geo[i])
                    if i == 2 and residue_geo[i] == 2:
                        experiment_val[key_3km][var_name] = experiment_val[key_3km][var_name][:, :, 1:-1] # remove the 1st and last elements
        """

    """
    lat = lat_dict[key_3km]
    lon = lon_dict[key_3km]
    """

    # 1. Work out, once, how many points to drop at each end of each spatial axis
    crop = {1: 0, 2: 0}   # axis -> points removed at each end (axis 0 = time, never cropped)
    for axis, (hr, lr) in enumerate(zip(high_res_shape, low_res_shape)):
        residue = hr % lr
        if residue == 0:
            continue
        print('Not divisible:', hr, lr, axis, residue)
        if axis not in crop:
            raise ValueError(f'Axis {axis} is not divisible ({hr} % {lr} = {residue}), cannot crop')
        if residue % 2:
            raise ValueError(f'Odd residue {residue} on axis {axis}: cannot crop symmetrically')
        crop[axis] = residue // 2

    # 2. Apply it once to every variable and to the coordinates
    if any(crop.values()) and any('12km' in name for name in experiment_dict):
        cy, cx = crop[1], crop[2]
        for var_name in variables:
            experiment_val[key_3km][var_name] = experiment_val[key_3km][var_name][:, trim(cy), trim(cx), ...]

        lat = crop_coord(lat_dict[key_3km], cy, cx, 'lat')
        lon = crop_coord(lon_dict[key_3km], cy, cx, 'lon')
    else:
        lat = lat_dict[key_3km]
        lon = lon_dict[key_3km]

    # Loop over nested dict
    #for experiment_name in experiment_val:
    #    for var_name in experiment_val[experiment_name]:
    #        arr = experiment_val[experiment_name][var_name]
    #        arr = np.where(np.abs(arr) > 1e10, np.nan, arr)  # replace too large/small with nan
    #        arr = np.where(np.abs(arr) < -1e10, np.nan, arr)  # replace too large/small with nan
    #        experiment_val[experiment_name][var_name] = arr

    return experiment_val, lat, lon


def trim(n):
    """Slice that removes n points from both ends (safe for n == 0)."""
    return slice(n, -n) if n else slice(None)


def crop_coord(coord, crop_y, crop_x, kind):
    """Crop a 1D (lat: y axis, lon: x axis) or 2D (y, x) coordinate array."""
    if coord.ndim == 2:
        return coord[trim(crop_y), trim(crop_x)]
    return coord[trim(crop_y if kind == 'lat' else crop_x)]


