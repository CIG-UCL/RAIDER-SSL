import numpy as np
import torch

#set default dtype
torch.set_default_dtype(torch.float32)
#device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
#device = torch.device('cpu')


################################ HELPER FUNCTIONS ################################


import os
def create_directory(path_str):
    '''
    Function to create directories

    Input(s):
        path_str (string): path to directory
    '''
    try:
        os.makedirs(path_str)
    except FileExistsError:
        pass


################################ PATHS TO DATA ################################


from sys import platform
if platform == 'win32':
    init_path = 'D:/Data/'
elif platform == 'linux':
    init_path = '/scratch0/NOT_BACKED_UP/gminore/data/'
elif platform == 'darwin':
    init_path = '/Users/gminore/Documents/Data/'

path_to_data = init_path + 'CSE_MRI_LDH_2024/CSE/' #'CMBI Dixon Data/subjectData.mat'
path_phantom = init_path + 'PDFF_Phantom_Data/datasets/'
path_phantom_mask = init_path + 'Hernando ROIs/'



################################ FAT MODELS ################################


def get_frequency_shifts(B0, fat_shift, fat_amp):
    '''
    Calculate the frequency shift of each spectral fat component

    Input(s):s
        B0 (scalar): main magnetic field strength [T]
        fat_shift (np.array): relative shift of each spectral fat component wrt water [ppm]
        fat_amp (np.array): relative amplitude of each spectral fat component
    Output(s):
        fat_freq (np.array): frequency shift of each spectral fat component [kHz == ms^-1] for multi-peak model
        fat_freq_single (np.array): frequency shift of main fat peak [kHz == ms^-1] for single-peak model
    '''

    # gyromagnetic ratio of hydrogen - from https://physics.nist.gov/cgi-bin/cuu/Value?gammapbar
    gamma_bar = 42.5774784 * (10**6) # [Hz⋅T−1]

    # Larmor frequency of hydrogen
    larmor_freq = B0 * gamma_bar

    # calculate frequency shift of each spectral fat component
    fat_freq = fat_shift*larmor_freq
    fat_freq = fat_freq * (10**(-6)) # conversion due to ppm
    fat_freq = fat_freq / 1000       # from Hz to kHz 

    # use the largest peak for the single peak model
    fat_freq_single = fat_freq[np.argmax(fat_amp)]

    return fat_freq, fat_freq_single



##### IN VIVO ##### - from https://analyticalsciencejournals.onlinelibrary.wiley.com/doi/10.1002/nbm.1622

# main magnetic field strength [T]
B0 = 3
# relative shift of each spectral fat component wrt water [ppm]
fat_shift = np.array([-3.8, -3.4, -2.6, -1.95, -0.5, 0.6])
# relative amplitude of each spectral fat component
r_arr = np.array([0.088, 0.700, 0.120, 0.006, 0.039, 0.047])
# get frequency shift of each spectral fat component
f_F_arr, f_F_single = get_frequency_shifts(B0, fat_shift, r_arr)

# echo-times
# echo_times = np.array([1.172, 2.092, 3.012, 3.932, 4.852, 5.772]) # MAGORINO data
echo_times = np.array([1.15*k for k in range(1,7)])                 # new data



##### PHANTOM ##### - from https://onlinelibrary.wiley.com/doi/10.1002/mrm.26228

# # main magnetic field strength [T]
# B0 = 3 # or 1.5
# # relative shift of each spectral fat component wrt water [ppm]
# fat_shift = np.array([-3.90, -3.50, -2.70, -2.04, -0.49, 0.50 ])
# # relative amplitude of each spectral fat component
# r_arr = np.array([0.087, 0.694, 0.128, 0.004, 0.039, 0.048])
# # get frequency shift of each spectral fat component
# f_F_arr, f_F_single = get_frequency_shifts(B0, fat_shift, r_arr)

# # reference values of phantom data
# # in masks: 0 is background, 12 is background to get noise, 1 to 11 are the vials
# ReferenceValues = [0, 0.026, 0.053, 0.079, 0.105, 0.157, 0.209, 0.312, 0.413, 0.514, 1]



################################ TRAINING PARAMETERS ################################


# hyperparameters
train_hyperP_RAIDER = {'max_epochs': 1000, # maximum number of epochs
                'batch_size': 32,          # batch size
                'patience' : 50,           # patience
                'N': 100000                # training data size
                }

train_hyperP_BARBIERI = {'max_epochs': 1000, # maximum number of epochs
                'batch_size': 128,           # batch size
                'patience' : 10,             # patience
                'N': 100000                  # training data size
                }



# R2* limit in training data
R2star_bounds = [0,500/1000]



# boundary between 'water' and 'fat' subspaces
boundary = 0.58



################################ VISUALISATION FUNCTION PARAMETERS ################################


# bins for grid calculations
binx = np.linspace(0,0.5,51) # R2*
biny = np.linspace(0,1,101)  # PDFF



# limits of colorbars for grid simulation experiments
v_pdff_plots = {
    'output': [0,1],
    'error': [-0.5,0.5],
    'SD': [0,0.5]
    }
v_r2star_plots = {
    'output': [0,0.5],
    'error': [-0.1,0.1],
    'SD': [0,0.1]
    }