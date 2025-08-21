#%% imports
import pickle
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import time
from config import *
from src.conv_fit.optimization import conv_fit
from src.data.data_generation import get_grid_data
from src.data.data_processing import estimate_sigma_ROI, background_condition
from src.visualisation import visualise_image_fit


# path to save data
path_str = 'outputs/'
create_directory(path_str=path_str+'GT/')


#%% 
################################################################################
################################ IN SILICO DATA ################################
################################################################################

# generate grid data with known ground truth for evaluation in silico

SNR_grid_data = 60 # SNR for grid data
gt_sigma = 1       # arbitrary
s0_grid_data = gt_sigma * SNR_grid_data

signals_grid, targets_grid, est_sigma_grid = get_grid_data(t=echo_times, r_arr=r_arr, f_F_arr=f_F_arr, f_F_single=f_F_single, S0=s0_grid_data, sigma=gt_sigma)

# save it for evaluation of experiments in other scripts
with open(path_str+'GT/grid_data.pickle', 'wb') as handle:
    pickle.dump([signals_grid, targets_grid, est_sigma_grid], handle, protocol=pickle.HIGHEST_PROTOCOL)



#%% 
###########################################################################################
################################ IN VIVO SUPERSAMPLED DATA ################################
###########################################################################################

# conventionally fit supersampled in vivo data to obtain pseudo-ground truths

################################ organise supersampled data ################################

# subject ID
subject_id = '005'
create_directory(path_str=path_str+subject_id+'/')

# get file paths to different repetitions of supersampled dataset
file_paths = [path_to_data+subject_id+'/CSE_'+subject_id+'_'+str(i).zfill(2)+'_cx_2av.npy' for i in range(1, 5)]

# to store supersampled data
data_all_reps = []

# loop through files corresponding to repetitions
for file_p in file_paths:
    data = np.load(file_p)
    # change order of axes to be (in-plane x, in-plane y, slice dim z, TE)
    # and take magnitude (stored in real channel)
    data_volume = np.real(np.transpose(data, (2,3,0,1)))
    # take a slice in the middle of the volume
    data_slice = data_volume[:,:,int(data_volume.shape[2]/2),:]
    data_all_reps.append(data_slice)

# concatenate all repetitions
supersampled_data = np.concatenate(data_all_reps, axis=2)
# repeat echo-times to match supersampled data dimensions
supersampled_echo_times = np.tile(echo_times, len(file_paths))


#%%
################################ estimate sigma in supersampled data ################################


# choose ROI

# width and height of square ROI
width = 12
height = 12
# position for muscle ROI (inverted because of imshow transpose)
yi_muscle = 50
xi_muscle = 138

# plot ROI

# create array for the ROI
roi_plot = np.zeros((data_all_reps[0].shape[0],data_all_reps[0].shape[1])) * np.nan
roi_plot[xi_muscle+1:xi_muscle+width+1, yi_muscle+1:yi_muscle+height+1] = 1

# plot the signal at TE2 (highest magnitude)
plt.figure()
im = plt.imshow(data_all_reps[0][:,:,1], cmap='gray', interpolation='none')
cbar = plt.colorbar(im, ax=plt.gca())
cbar.set_label('Signal [au]')
plt.title('TE2')
plt.imshow(roi_plot, cmap='Blues_r', alpha=0.5, interpolation='none')

# plot the ROI array over it 
cmap = plt.colormaps['Blues_r']
colors = cmap(np.linspace(0, 1, 10))
handles = [patches.Patch(color=colors[0], label='Muscle ROI')]
plt.legend(handles=handles)
plt.tight_layout();


# get signals in ROI
roi_signals = data_all_reps[0][xi_muscle+1:xi_muscle+width+1, yi_muscle+1:yi_muscle+height+1].reshape(-1, data_all_reps[0].shape[-1])

# estimate sigma in ROI
estimated_sigma_super = estimate_sigma_ROI(signals=roi_signals, t=echo_times, r_arr=r_arr, f_F_arr=f_F_arr, f_F_single=f_F_single)
print('Sigma in ROI = ', estimated_sigma_super)


#%% 
################################ conv. fit supersampled data ################################

# flatten data
supersampled_signal = supersampled_data.reshape(-1,supersampled_data.shape[-1])
# remove background
cond = background_condition(data=supersampled_signal, inferior_to=0, axis=1)
idx_to_delete = cond.nonzero()[0]
idx_to_keep = np.nonzero(cond == 0)[0]
supersampled_signal = np.delete(supersampled_signal, idx_to_delete, axis=0)

# perform conv. fitting
start = time.time()
out = conv_fit(signal=supersampled_signal, t=supersampled_echo_times, r_arr=r_arr, f_F_arr=f_F_arr, sigma=estimated_sigma_super)
end = time.time()
print('Time elapsed:', str(end - start), 'seconds')

# add removed background
outputs_supersampled = np.zeros((len(idx_to_delete) + len(idx_to_keep), out.shape[1]))
outputs_supersampled[idx_to_keep] = out
# reshape to image shape
outputs_supersampled = outputs_supersampled.reshape(supersampled_data.shape[0], supersampled_data.shape[1], 3)

# save results
with open(path_str+subject_id+'/'+'supersampled_cf.pickle', 'wb') as f:
    pickle.dump(outputs_supersampled, f)


#%% 
################################ visualise supersampled results ################################

with open(path_str+subject_id+'/'+'supersampled_cf.pickle', 'rb') as f:
    outputs_supersampled = pickle.load(f)

visualise_image_fit(outputs_supersampled, 'Pseudo-Ground Truth')

