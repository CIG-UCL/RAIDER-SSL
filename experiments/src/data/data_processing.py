import numpy as np
import time
import pickle
from src.conv_fit.objectives import neg_rician_log_likelihood_with_sigma
from src.conv_fit.optimization import two_point_search_with_sigma
from src.biophysical_models import get_sum_term


def get_idx_in_phase(t, f_F_single):
    '''
    Get index of closest echo times to first and second in-phase times
    to estimate S0 using monoexponential decay.
    This assumes a single peak fat model.

    Input(s):
        t (np.array): echo-time [ms]
        f_F_single (float): frequency shift of main fat peak [kHz == ms^-1]

    Output(s):
        first_closest_echo_time_id (integer): index of echo-time that is closest to the first in-phase time
        second_closest_echo_time_id (integer): index of echo-time that is closest to the second in-phase time
    '''
    # assuming single peak fat model
    # take 2 echo times closest to in-phase
    in_phase_time_1 = 1/abs(f_F_single)
    in_phase_time_2 = 2/abs(f_F_single)

    min_time_diff_1 = np.inf
    min_time_diff_2 = np.inf
    
    for idx, echo_time in enumerate(t):

        diff_from_in_phase_time_1 = np.abs(echo_time - in_phase_time_1)
        if diff_from_in_phase_time_1 < min_time_diff_1:
            min_time_diff_1 = diff_from_in_phase_time_1
            first_closest_echo_time_id = idx

        diff_from_in_phase_time_2 = np.abs(echo_time - in_phase_time_2)
        if diff_from_in_phase_time_2 < min_time_diff_2:
            min_time_diff_2 = diff_from_in_phase_time_2
            second_closest_echo_time_id = idx

    return first_closest_echo_time_id, second_closest_echo_time_id


def estimate_sigma_ROI(signals, t, r_arr, f_F_arr, f_F_single, reps=1):
    '''
    Estimate sigma from ROI

    Input(s):
        signals (np.array): magnitude signals at echo-times
        t (np.array): echo-times [ms]
        r_arr (np.array): relative amplitude of spectral fat components
        f_F_arr (np.array): frequency of fat components [kHz == ms^-1]
        f_F_single (float): frequency shift of main fat peak [kHz == ms^-1]
        reps (integer): number of repetitions in the data

    Output:
        est_sigma: sigma estimated in ROI
    '''

    ##### guess for sigma before fitting #####
    # take std in ROI from signals
    # that are closest to first in-phase peak
    idx_closest, _ = get_idx_in_phase(t=t, f_F_single=f_F_single)
    sigma_guess = np.std(signals[:,[idx_closest+int(len(t)/reps)*i for i in range(reps)]],ddof=1)
    
    # do fitting using starting guess
    est_sigma = []
    for i in range(signals.shape[0]):

        _, _, _, cur_sigma = two_point_search_with_sigma(objective=neg_rician_log_likelihood_with_sigma,
                                                         t=t,
                                                         y_obs=signals[i],
                                                         sum_term=get_sum_term(r_arr, f_F_arr, t),
                                                         sigma_guess=sigma_guess)
        est_sigma.append(cur_sigma)
    # take mean of all sigma estimations from fitting
    est_sigma = np.mean(est_sigma)

    # perform sigma correction from https://onlinelibrary.wiley.com/doi/full/10.1002/mrm.29493
    est_sigma = est_sigma * 1.163

    return est_sigma
    

################################ IN VIVO PARAMETER ESTIMATION ################################


def background_condition(data, inferior_to, axis):
    '''
    Get mask for background.
    Returns True if the signal is lower than specified threshold,
    or if the signal at any TE is 0 to avoid numerical issues
    in likelihood function calculations (log(0) is undefined).
    Returns False otherwise.

    Input(s):
        data: the data from which to remove background
        inferior_to: threshold value for signal
        ax: axis corresponding to the TE dimension
    Output(s):
        background_mask (array of booleans): background mask.
    '''

    background_mask = np.logical_or((data < inferior_to).all(axis=axis), (data == 0).any(axis=axis))

    return background_mask
