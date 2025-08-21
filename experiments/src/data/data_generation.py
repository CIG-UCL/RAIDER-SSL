import numpy as np
from src.biophysical_models import get_sum_term, biophysical_model_DL, add_noise, multi_peak_fat_model_w_decay, get_rhoW_rhoF
from src.data.data_processing import estimate_sigma_ROI
from config import binx, biny


def gen_data(N, S0_bounds, PDFF_bounds, R2star_bounds, sigma, t, r_arr, f_F_arr):
    '''
    Generate data from physical model (by uniform sampling of parameters)

    Input(s):
        N (integer): number of examples
        S0_bounds (float/integer or list): float/integer --> value of S0
                                           list --> bounds for S0 values to sample from
        PDFF_bounds (list): bounds for PDFF values to sample from
        R2star_bounds (list): bounds for R2star values to sample from
        sigma (float): noise standard deviation
        t (np.array): echo-time [ms]
        r_arr (np.array): relative amplitude of spectral fat components
        f_F_arr (np.array): frequency of fat components [kHz == ms^-1]

    Output(s):
        all_x (np.array of shape (N,3) ): GT parameter values
        all_signals (np.array of shape (N,len(echo_times)) ): magnitude signal values
    '''

    # randomly sample values from bounded range
    if type(S0_bounds) == float or type(S0_bounds) == int or type(S0_bounds) == np.float64:
        all_S0 = np.ones(N) * S0_bounds
        all_S0 = all_S0[...,np.newaxis]
    elif type(S0_bounds) == list:
        all_S0 = np.random.uniform(low=S0_bounds[0], high=S0_bounds[1], size=(N,1))
    
    all_PDFF = np.random.uniform(low=PDFF_bounds[0], high=PDFF_bounds[1], size=(N,1))
    all_R2star = np.random.uniform(low=R2star_bounds[0], high=R2star_bounds[1], size=(N,1))


    # initialise arrays to store parameters
    all_x = np.hstack((all_S0, all_PDFF, all_R2star))

    # generate signals
    sum_term = get_sum_term(r_arr, f_F_arr, t)
    all_signals = biophysical_model_DL(S0=all_S0,PDFF=all_PDFF,R2_star=all_R2star,t=t,sum_term=sum_term)


    # add noise to signal
    all_signals = add_noise(signal=all_signals, sigma=sigma)

    all_signals = np.abs(all_signals)

    return all_x, all_signals



def get_train_val_data(N, S0_bounds, PDFF_bounds, R2star_bounds, sigma, t, r_arr, f_F_arr):
    '''
    Generate training/validation data, using 80/20 split

    Input(s):
        N (integer): number of samples
        S0_bounds (float/integer or list): float/integer --> value of S0
                                           list --> bounds for S0 values to sample from
        PDFF_bounds (list): bounds for PDFF values to sample from
        R2star_bounds (list): bounds for R2star values to sample from
        sigma (float): noise standard deviation
        t (np.array): echo-time [ms]
        r_arr (np.array): relative amplitude of spectral fat components
        f_F_arr (np.array): frequency of fat components [kHz == ms^-1]

    Output(s):
        train/val_x (np.array): GT parameter values for given split
        train/val_signal (np.array): magnitude signal values for given split
    '''

    ##### TRAIN ######
    # set seed for reproducibility
    np.random.seed(seed=42)
    x, signal = gen_data(N=N, S0_bounds=S0_bounds, PDFF_bounds=PDFF_bounds, R2star_bounds=R2star_bounds, sigma=sigma, t=t, r_arr=r_arr, f_F_arr=f_F_arr)
    # split train and val into 80/20 split
    train_x, val_x = np.split(x, [int(N*0.8)], axis=0)
    train_signal, val_signal = np.split(signal, [int(N*0.8)], axis=0)

    return train_x, val_x, train_signal, val_signal



def get_grid_data(t, r_arr, f_F_arr, f_F_single, S0, sigma):
    '''
    Produce data for grid plots used for evaluation

    Input(s):
        t (np.array): echo-times [ms]
        r_arr (np.array): relative amplitude of spectral fat components
        f_F_arr (np.array): frequency of fat components [kHz == ms^-1]
        f_F_single (float): frequency shift of main fat peak [kHz == ms^-1]
        S0 (float): value of S0
        sigma (float): standard deviation of underlying complex gaussian distributions

    Output(s):
        signals (np.array of shape (N,len(echo_times)) ): noisy magnitude signal values
        targets (np.array of shape (N,3) ): GT parameter values
        estimated_sigma (np.array [N,len(echo_times)]): magnitude signal values
    '''

    N_voxels = 100

    ##### get sigma estimation for grid #####

    # assume pure water voxel, with no decay
    # rhow = S0, rhof=0
    signal_sigma_est = multi_peak_fat_model_w_decay(x=[S0, 0, 0], t=t, r_arr=r_arr, f_F_arr=f_F_arr)
    signal_sigma_est = np.tile(signal_sigma_est,(N_voxels,1))
    # add same noise each time
    np.random.seed(seed=10)
    # take magnitude of noisy signal
    signal_sigma_est = np.abs(add_noise(signal=signal_sigma_est, sigma=sigma))
    est_sigma = estimate_sigma_ROI(signals=signal_sigma_est, t=t, r_arr=r_arr, f_F_arr=f_F_arr, f_F_single=f_F_single)


    ##### create grid data #####

    signals = np.empty((0,len(t)))
    targets = np.empty((0,3))

    # loop over grid, get centre of grid-area
    for ix in range(len(binx)-1):
        for iy in range(len(biny)-1):

            # get GT value for this grid area and calculate GT signal
            pdff = np.mean([biny[iy],biny[iy+1]])
            r2_star = np.mean([binx[ix],binx[ix+1]])
            # as rhoW and rhoF
            rhow, rhof = get_rhoW_rhoF(S0=S0, PDFF=pdff)
            signal = multi_peak_fat_model_w_decay(x=[rhow, rhof, r2_star], t=t, r_arr=r_arr, f_F_arr=f_F_arr)
            # create numpy array of GT
            target = [S0, pdff, r2_star]
            # repeat GT and signal N_voxels times
            target = np.tile(target,(N_voxels,1))
            signal = np.tile(signal,(N_voxels,1))

            # add GT value to targets
            targets = np.vstack((targets,np.array([target[:,0], target[:,1], target[:,2]]).T))

            # add same noise each time
            np.random.seed(seed=9)
            # take magnitude of noisy signal
            signal = np.abs(add_noise(signal=signal, sigma=sigma))

            signals = np.vstack((signals, signal))
            
    return signals, targets, est_sigma