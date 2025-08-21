#%% imports
import pickle
from config import *
from src.conv_fit.optimization import conv_fit
from src.visualisation import PDFF_plots, R2star_plots


# path to save data
path_str = 'outputs/CF/'
create_directory(path_str=path_str)


#%% 
################################ perform CF ################################

# load simulated data
signals_grid, targets_grid, est_sigma_grid = pickle.load(open('outputs/GT/grid_data.pickle', 'rb'))

# run conv. fitting
# use sigma estimated as in vivo
outputs_grid = conv_fit(signal=signals_grid, t=echo_times, r_arr=r_arr, f_F_arr=f_F_arr, sigma=est_sigma_grid)

# save results
with open(path_str+'grid_data_cf.pickle', 'wb') as handle:
    pickle.dump(outputs_grid, handle, protocol=pickle.HIGHEST_PROTOCOL)


#%%
################################ visualise results ################################

# load results
with open(path_str+'grid_data_cf.pickle', 'rb') as handle:
    outputs_grid = pickle.load(handle)

# visualise results
PDFF_plots(outputs=outputs_grid, targets=targets_grid, title_str='Conventional')
R2star_plots(outputs=outputs_grid, targets=targets_grid, title_str='Conventional')
