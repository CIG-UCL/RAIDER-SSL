#%% imports
import pickle
import numpy as np
import time
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from config import *
from src.conv_fit.optimization import conv_fit
from src.data.data_processing import background_condition, estimate_sigma_ROI
from src.visualisation import visualise_image_fit, visualise_image_diff, plot_in_vivo_data
from src.deep_learning.supervised_fcns import net_SL_RAIDER, combine_predict_SL_RAIDER
from src.deep_learning.self_supervised_fcns import net_SSL, train_SSL_adapt, predict_SSL, combine_predict_SSL


# subject ID
subject_id = '005'
# path to save data
path_str = 'outputs/'+subject_id+'/'
create_directory(path_str=path_str)


#%%
########################################################################
################################ SET-UP ################################
########################################################################

################################ organise data ################################

##### load data #####
data = np.load(path_to_data+subject_id+'/CSE_'+subject_id+'_05_cx_1av.npy')
# change order of axes to be equivalent to previous data
# magnitude is stored in the real channel
data_volume = np.real(np.transpose(data, (2,3,0,1)))
# take a slice in the middle
data_slice = data_volume[:,:,int(data_volume.shape[2]/2),:]


##### organise train data - volume #####
# flatten train image
signal_volume = data_volume.reshape(-1, data_volume.shape[-1])
# remove background
cond_volume = background_condition(data=signal_volume, inferior_to=100, axis=1)
idx_to_delete_volume = cond_volume.nonzero()[0]
idx_to_keep_volume = np.nonzero(cond_volume == 0)[0]
signal_volume = np.delete(signal_volume, idx_to_delete_volume, axis=0)


##### organise test data - slice #####
# flatten test slice
signal_slice = data_slice.reshape(-1, data_slice.shape[-1])
# remove background
cond_slice = background_condition(data=signal_slice, inferior_to=100, axis=1)
idx_to_delete_slice = cond_slice.nonzero()[0]
idx_to_keep_slice = np.nonzero(cond_slice == 0)[0]
signal_slice = np.delete(signal_slice, idx_to_delete_slice, axis=0)
# plot it
thresholded_slice = np.zeros((len(idx_to_delete_slice) + len(idx_to_keep_slice),6)) * np.nan
thresholded_slice[idx_to_keep_slice] = signal_slice
thresholded_slice = thresholded_slice.reshape(data_slice.shape)
plot_in_vivo_data(slice_data=thresholded_slice, echo_times=echo_times)


def add_rm_background(outputs):
    '''
    Helper function to reintroduce removed background

    Input(s):
        outputs (np.array of shape (_,3) ): outputs of some method
    Output(s):
        new_outputs (np.array of shape (data_slice.shape[0], data_slice.shape[1],3) ): output in slice shape
    '''
    # create empty array of size (data_slice.shape[0]*data_slice.shape[1],3)
    new_outputs = np.zeros((len(idx_to_delete_slice) + len(idx_to_keep_slice), outputs.shape[1]))
    # add outputs to correct indices
    new_outputs[idx_to_keep_slice] = outputs
    # reshape to data_slice shape
    new_outputs = new_outputs.reshape(data_slice.shape[0], data_slice.shape[1], 3)

    return new_outputs


##### load Supersampled pseudo-GT #####
with open(path_str+'supersampled_cf.pickle', 'rb') as f:
    outputs_supersampled = pickle.load(f)
# remove background
idx_set_to_zero = background_condition(data=data_slice, inferior_to=100, axis=2)
outputs_supersampled[idx_set_to_zero] = 0
# visualise it
visualise_image_fit(outputs_supersampled, 'Pseudo-Ground Truth')


################################ estimate sigma in volume ################################

# choose ROI (in the slice)

# width and height of square ROI
width = 12
height = 12
# position for muscle ROI (inverted because of imshow transpose)
yi_muscle = 50
xi_muscle = 138


# plot ROI

# create array for the ROI
roi_plot = np.zeros((data_slice.shape[0],data_slice.shape[1])) * np.nan
roi_plot[xi_muscle+1:xi_muscle+width+1, yi_muscle+1:yi_muscle+height+1] = 1

# plot the signal at TE2 (highest magnitude)
plt.figure()
im = plt.imshow(data_slice[:,:,1], cmap='gray', interpolation='none')
cbar = plt.colorbar(im, ax=plt.gca())
cbar.set_label('Signal [au]')
plt.title('TE2')
plt.imshow(roi_plot, cmap='Blues_r', alpha=0.5, interpolation='none')

cmap = plt.colormaps['Blues_r']
colors = cmap(np.linspace(0, 1, 10))
handles = [patches.Patch(color=colors[0], label='Muscle ROI')]
plt.legend(handles=handles)
plt.tight_layout();


# get signals in ROI
roi_signals = data_slice[xi_muscle+1:xi_muscle+width+1, yi_muscle+1:yi_muscle+height+1].reshape(-1, data_slice.shape[-1])

# estimate sigma in ROI
estimated_sigma = estimate_sigma_ROI(signals=roi_signals, t=echo_times, r_arr=r_arr, f_F_arr=f_F_arr, f_F_single=f_F_single)
print('Sigma in ROI = ', estimated_sigma)



#%%
######################################################################################
################################ CONVENTIONAL FITTING ################################
######################################################################################

################################ perform conv. fitting ################################
start = time.time()
outputs = conv_fit(signal=signal_slice, t=echo_times, r_arr=r_arr, f_F_arr=f_F_arr, sigma=estimated_sigma)
end = time.time()
print('Time elapsed:', str(end - start),'seconds')

# add removed background
outputs_cf = add_rm_background(outputs)

# save results
with open(path_str+'cf.pickle', 'wb') as f:
    pickle.dump(outputs_cf, f)

#%%
################################ visualise conv. fitting results ################################
with open(path_str+'cf.pickle', 'wb') as f:
    pickle.dump(outputs_cf, f)

visualise_image_fit(outputs_cf, 'Conventional')

visualise_image_diff(im_output=outputs_cf, im_target=outputs_supersampled, title_str=r'$\Delta$Conventional')



#%%
#####################################################################################
################################ SUPERVISED LEARNING ################################
#####################################################################################

################################ infer SL results ################################

# load both networks
net_water = net_SL_RAIDER(input_features=len(echo_times), intermediate_features=len(echo_times), n_hidden=3, output_features=2,
                   echo_times=echo_times, f_F_single=f_F_single)
net_water.load_state_dict(torch.load('outputs/SL/water/model.pt'))
net_fat = net_SL_RAIDER(input_features=len(echo_times), intermediate_features=len(echo_times), n_hidden=3, output_features=2,
                 echo_times=echo_times, f_F_single=f_F_single)
net_fat.load_state_dict(torch.load('outputs/SL/fat/model.pt'))


# inference
start = time.time()
outputs, outputs_water_sl, outputs_fat_sl = combine_predict_SL_RAIDER(signal=signal_slice, t=echo_times,
                                                                  r_arr=r_arr, f_F_arr=f_F_arr,
                                                                  sigma=estimated_sigma,
                                                                  net_water=net_water, net_fat=net_fat)
end = time.time()
print('Time elapsed:', str(end - start),'seconds')

# add removed background
outputs_sl = add_rm_background(outputs)

# save results
with open(path_str+'sl.pickle', 'wb') as f:
    pickle.dump(outputs_sl, f)


#%%
################################ visualise SL results ################################

with open(path_str+'sl.pickle', 'wb') as f:
    pickle.dump(outputs_sl, f)

visualise_image_fit(outputs_sl, 'Supervised')

visualise_image_diff(im_output=outputs_sl, im_target=outputs_supersampled, title_str=r'$\Delta$Supervised')



#%%
##########################################################################################
################################ SELF-SUPERVISED LEARNING ################################
##########################################################################################

################################ train SSL without using a constraint ################################

train_SSL_adapt(constraint='entire',
                  path_str=path_str,
                  echo_times=echo_times,
                  train_hyperP=train_hyperP_BARBIERI,
                  boundary=boundary,
                  signal_to_fit = signal_volume,
                  sigma=estimated_sigma, 
                  r_arr=r_arr,
                  f_F_arr=f_F_arr)


##### load network #####
net = net_SSL(input_features=len(echo_times), intermediate_features=len(echo_times), n_hidden=3, output_features=3,
              echo_times=echo_times, r_arr=r_arr, f_F_arr=f_F_arr, boundary=boundary, constraint='entire')
net.load_state_dict(torch.load(path_str+'entire_constraint/model.pt'))


##### get predictions #####
_, out = predict_SSL(signal=signal_slice, net=net, sigma=estimated_sigma)

# add removed background
outputs_ssl_single = add_rm_background(out)

visualise_image_fit(im_output=outputs_ssl_single, title_str='Single\nNetwork')


#%%
################################ train SSL using 'water' constraint ################################

start = time.time()
train_SSL_adapt(constraint='water',
                  path_str=path_str,
                  echo_times=echo_times,
                  train_hyperP=train_hyperP_BARBIERI,
                  boundary=boundary,
                  signal_to_fit = signal_volume,
                  sigma=estimated_sigma, 
                  r_arr=r_arr,
                  f_F_arr=f_F_arr)
end = time.time()
print('Time elapsed:', str(end - start),'seconds')


#%%
################################ train SSL using 'fat' constraint ################################
start = time.time()
train_SSL_adapt(constraint='fat',
                  path_str=path_str,
                  echo_times=echo_times,
                  train_hyperP=train_hyperP_BARBIERI,
                  boundary=boundary,
                  signal_to_fit = signal_volume,
                  sigma=estimated_sigma, 
                  r_arr=r_arr,
                  f_F_arr=f_F_arr)
end = time.time()
print('Time elapsed:', str(end - start),'seconds')

#%% 
################################ infer SSL results ################################

# load both networks
net_water = net_SSL(input_features=len(echo_times), intermediate_features=len(echo_times), n_hidden=3, output_features=3,
                    echo_times=echo_times, r_arr=r_arr, f_F_arr=f_F_arr, boundary=boundary, constraint='water')
net_water.load_state_dict(torch.load(path_str+'water_constraint/model.pt'))
net_fat = net_SSL(input_features=len(echo_times), intermediate_features=len(echo_times), n_hidden=3, output_features=3,
                  echo_times=echo_times, r_arr=r_arr, f_F_arr=f_F_arr, boundary=boundary, constraint='fat')
net_fat.load_state_dict(torch.load(path_str+'fat_constraint/model.pt'))


# inference
start = time.time()
outputs, outputs_water_ssl, outputs_fat_ssl = combine_predict_SSL(signal=signal_slice, sigma=estimated_sigma,
                                                                  net_water=net_water, net_fat=net_fat)
end = time.time()
print('Time elapsed:', str(end - start),'seconds')


##### single network results #####
for out, title_str in zip([outputs_water_ssl, outputs_fat_ssl], ['Water\nNetwork', 'Fat\nNetwork']):
    # add removed background
    new_out = add_rm_background(out)
    # visualise results
    visualise_image_fit(im_output=new_out, title_str=title_str)


##### dual network results #####
# add removed background
outputs_ssl = add_rm_background(outputs)
# save results
with open(path_str+'ssl.pickle', 'wb') as f:
    pickle.dump(outputs_ssl, f)
# visualise results
visualise_image_fit(outputs_ssl, 'Self-Supervised')
visualise_image_diff(im_output=outputs_ssl, im_target=outputs_supersampled, title_str=r'$\Delta$Supervised')