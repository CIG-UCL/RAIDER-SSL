#%% imports
import pickle
import torch
from config import *
from src.deep_learning.supervised_fcns import net_SL_RAIDER, train_SL_RAIDER, combine_predict_SL_RAIDER
from src.visualisation import PDFF_plots, R2star_plots, learning_curve_SL


# path to save data
path_str = 'outputs/SL/'
create_directory(path_str=path_str)


#%% 
################################ set-up ################################
 

# arguments to generate training data
sigma = 1
s0_bound = [20*sigma, 120*sigma] # SNR from 20 to 120

# load simulate test data
signals_grid, targets_grid, est_sigma_grid = pickle.load(open('outputs/GT/grid_data.pickle', 'rb'))


#%%
################################ learn 'water' network ################################

# train the network
train_SL_RAIDER(space='water', path_str=path_str, echo_times=echo_times, train_hyperP=train_hyperP_RAIDER,
         s0_bound=s0_bound, R2star_bounds=R2star_bounds, boundary=boundary, sigma=sigma, 
         r_arr=r_arr, f_F_arr=f_F_arr, f_F_single = f_F_single)


# plot losses
train_losses, val_losses, train_param_losses, val_param_losses = pickle.load(open(path_str+'water/loss.pickle', 'rb'))
learning_curve_SL(title_str='Water Parameter Space', train_losses=train_losses, val_losses=val_losses,
                  train_param_losses=train_param_losses, val_param_losses=val_param_losses, idx=10)


#%%
################################ learn 'fat' network ################################

# train the network
train_SL_RAIDER(space='fat', path_str=path_str, echo_times=echo_times, train_hyperP=train_hyperP_RAIDER,
         s0_bound=s0_bound, R2star_bounds=R2star_bounds, boundary=boundary, sigma=sigma, 
         r_arr=r_arr, f_F_arr=f_F_arr, f_F_single = f_F_single)


# plot losses
train_losses, val_losses, train_param_losses, val_param_losses = pickle.load(open(path_str+'fat/loss.pickle', 'rb'))
learning_curve_SL(title_str='Fat Parameter Space', train_losses=train_losses, val_losses=val_losses,
                  train_param_losses=train_param_losses, val_param_losses=val_param_losses, idx=10)


#%%
################################ combine results from both networks ################################

# load both networks
net_water = net_SL_RAIDER(input_features=len(echo_times), intermediate_features=len(echo_times), n_hidden=3, output_features=2,
                   echo_times=echo_times, f_F_single=f_F_single)
net_water.load_state_dict(torch.load(path_str+'water/model.pt'))
net_fat = net_SL_RAIDER(input_features=len(echo_times), intermediate_features=len(echo_times), n_hidden=3, output_features=2,
                 echo_times=echo_times, f_F_single=f_F_single)
net_fat.load_state_dict(torch.load(path_str+'fat/model.pt'))


# inference on test data
# use estimated sigma rather than true sigma
# because we want to replicate in vivo scenario
# in which we do not know true sigma
outputs_grid, outputs_water, outputs_fat = combine_predict_SL_RAIDER(signal=signals_grid, t=echo_times,
                                                                     r_arr=r_arr, f_F_arr=f_F_arr, 
                                                                     sigma=est_sigma_grid,
                                                                     net_water=net_water, net_fat=net_fat)

# visualise dual network results
PDFF_plots(outputs=outputs_grid, targets=targets_grid, title_str='Supervised')
R2star_plots(outputs=outputs_grid, targets=targets_grid, title_str='Supervised')
# visualise 'water' network results
PDFF_plots(outputs=outputs_water, targets=targets_grid, title_str='Water Network')
R2star_plots(outputs=outputs_water, targets=targets_grid, title_str='Water Network')
# visualise 'fat' network results
PDFF_plots(outputs=outputs_fat, targets=targets_grid, title_str='Fat Network')
R2star_plots(outputs=outputs_fat, targets=targets_grid, title_str='Fat Network')