#%% imports
import torch
import pickle
from config import *
from src.deep_learning.self_supervised_fcns import net_SSL, train_SSL_adapt, predict_SSL, combine_predict_SSL
from src.visualisation import PDFF_plots, R2star_plots


# path to save data
path_str = 'outputs/SSL/'
create_directory(path_str=path_str)


#%% 
################################ set-up ################################

# load simulate test data
signals_grid, targets_grid, est_sigma_grid = pickle.load(open('outputs/GT/grid_data.pickle', 'rb'))


#%%
#################################################################################
################################ W/O CONSTRAINTS ################################
#################################################################################

################################ learn 'water' network without using a constraint ################################

# train the network using adaptation method
train_SSL_adapt(constraint='entire', path_str=path_str+'learn_water_', echo_times=echo_times, train_hyperP=train_hyperP_BARBIERI,
                boundary=boundary, signal_to_fit=signals_grid, sigma=est_sigma_grid, r_arr=r_arr, f_F_arr=f_F_arr, seed_n=100)


# load network
net_entire = net_SSL(input_features=len(echo_times), intermediate_features=len(echo_times), n_hidden=3, output_features=3,
                     echo_times=echo_times, r_arr=r_arr, f_F_arr=f_F_arr, boundary=boundary, constraint='entire')
net_entire.load_state_dict(torch.load(path_str+'learn_water_entire_constraint/model.pt'))

# inference on test data and visualise results
_, outputs_grid = predict_SSL(signal=signals_grid, net=net_entire, sigma=est_sigma_grid)
PDFF_plots(outputs=outputs_grid, targets=targets_grid, title_str='Single Network Only')
R2star_plots(outputs=outputs_grid, targets=targets_grid, title_str='Single Network Only')

#%%
################################ learn 'fat' network without using a constraint ################################

# train the network using adaptation method
train_SSL_adapt(constraint='entire', path_str=path_str+'learn_fat_', echo_times=echo_times, train_hyperP=train_hyperP_BARBIERI,
                boundary=boundary, signal_to_fit=signals_grid, sigma=est_sigma_grid, r_arr=r_arr, f_F_arr=f_F_arr,seed_n=98)


# load network
net_entire = net_SSL(input_features=len(echo_times), intermediate_features=len(echo_times), n_hidden=3, output_features=3,
                     echo_times=echo_times, r_arr=r_arr, f_F_arr=f_F_arr, boundary=boundary, constraint='entire')
net_entire.load_state_dict(torch.load(path_str+'learn_fat_entire_constraint/model.pt'))

# inference on test data and visualise results
_, outputs_grid = predict_SSL(signal=signals_grid, net=net_entire, sigma=est_sigma_grid)
PDFF_plots(outputs=outputs_grid, targets=targets_grid, title_str='Single Network Only')
R2star_plots(outputs=outputs_grid, targets=targets_grid, title_str='Single Network Only')


#%%
################################################################################
################################ W/ CONSTRAINTS ################################
################################################################################

################################ learn 'water' network using a constraint ################################
train_SSL_adapt(constraint='water', path_str=path_str, echo_times=echo_times, train_hyperP=train_hyperP_BARBIERI,
                boundary=boundary, signal_to_fit=signals_grid, sigma=est_sigma_grid, r_arr=r_arr, f_F_arr=f_F_arr)


#%%
################################ learn 'fat' network using a constraint ################################
train_SSL_adapt(constraint='fat', path_str=path_str, echo_times=echo_times, train_hyperP=train_hyperP_BARBIERI,
                boundary=boundary, signal_to_fit=signals_grid, sigma=est_sigma_grid, r_arr=r_arr, f_F_arr=f_F_arr)


#%%
################################ combine results from both networks ################################

# load both networks
net_water = net_SSL(input_features=len(echo_times), intermediate_features=len(echo_times), n_hidden=3, output_features=3,
                    echo_times=echo_times, r_arr=r_arr, f_F_arr=f_F_arr, boundary=boundary, constraint='water')
net_water.load_state_dict(torch.load(path_str+'water_constraint/model.pt'))
net_fat = net_SSL(input_features=len(echo_times), intermediate_features=len(echo_times), n_hidden=3, output_features=3,
                  echo_times=echo_times, r_arr=r_arr, f_F_arr=f_F_arr, boundary=boundary, constraint='fat')
net_fat.load_state_dict(torch.load(path_str+'fat_constraint/model.pt'))

# inference on test data
outputs_grid, outputs_water, outputs_fat = combine_predict_SSL(signal=signals_grid, sigma=est_sigma_grid,
                                                               net_water=net_water, net_fat=net_fat)

# visualise dual network results
PDFF_plots(outputs=outputs_grid, targets=targets_grid, title_str='Self-Supervised')
R2star_plots(outputs=outputs_grid, targets=targets_grid, title_str='Self-Supervised')
# visualise 'water' network results
PDFF_plots(outputs=outputs_water, targets=targets_grid, title_str='Water Network')
R2star_plots(outputs=outputs_water, targets=targets_grid, title_str='Water Network')
# visualise 'fat' network results
PDFF_plots(outputs=outputs_fat, targets=targets_grid, title_str='Fat Network')
R2star_plots(outputs=outputs_fat, targets=targets_grid, title_str='Fat Network')