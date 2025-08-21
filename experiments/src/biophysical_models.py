import numpy as np
import torch


################################ GET FAT CONTRIBUTION TO THE BIOPHYSICAL MODEL ################################

def fat_shift_phase(f_F, t):
    '''
    Calculate the phase due to fat shift for a single fat peak

    Input(s):
        f_F (float): frequency of fat [kHz == ms^-1]
        t (np.array): echo-time [ms]

    Output(s):
        theta (float): phase due to fat shift [radians]
    '''

    # angular frequency
    w = 2 * np.pi * f_F

    # phase due to fat shift
    theta = w * t
    
    return theta


def fat_component(r, f_F, t):
    '''
    Calculate the contribution of spectral fat component from a single peak

    Input(s):
        r (float): relative amplitude of spectral fat component
        f_F (float): frequency of fat component [kHz == ms^-1]
        t (np.array): echo-time [ms]

    Output(s):
        contribution (complex): contribution of spectral fat component to the signal
    '''

    # phase due to fat shift
    theta = fat_shift_phase(f_F, t)

    #contribution from single fat component
    contribution = r * np.exp(1j * theta)

    return contribution



def get_sum_term(r_arr, f_F_arr, t):
    '''
    Get sum over all spectral fat components

    Input(s):
        r_arr (np.array): relative amplitude of spectral fat components
        f_F_arr (np.array): frequency of fat components [kHz == ms^-1]
        t (np.array): echo-time [ms]
    Output(s):
        sum_term (complex): sum over all spectral fat components
    '''
    
    sum_term = np.sum([fat_component(r_arr[m], f_F_arr[m], t) for m in range(len(r_arr))], axis = 0)
    
    return sum_term


################################ DEFINE BIOPHYSICAL MODELS - FOR ILLUSTRATION ################################

def single_peak_fat_model(x, t, f_F):
    '''
    Return complex signal for single peak fat model

    Input(s):
        x: list containing parameters:
            - rho_W (float): amplitude of water component
            - rho_F (float): amplitude of fat component
        t (np.array): echo-time [ms]
        f_F (float): frequency of fat component [kHz == ms^-1]

    Output(s):
        signal (complex): complex signal of single peak fat model
    '''
    
    # unpack parameters
    rho_W, rho_F = x
    
    # calculate fat contribution to signal
    # r = 1 since there is only one peak
    fat_contribution = rho_F * fat_component(1, f_F, t)

    # calculate complex signal
    signal = rho_W + fat_contribution

    return signal


def multi_peak_fat_model(x, t, r_arr, f_F_arr):
    '''
    Return complex signal for multi peak fat model

    Input(s):
        x: list containing parameters:
            - rho_W (float): amplitude of water component
            - rho_F (float): amplitude of fat component
        t (np.array): echo-time [ms]
        r_arr (np.array): relative amplitude of spectral fat components
        f_F_arr (np.array): frequency of fat components [kHz == ms^-1]

    Output(s):
        signal (complex): complex signal of multi peak fat model
    '''
    # unpack parameters
    rho_W, rho_F = x
    
    # sum over all spectral fat components
    sum_term = get_sum_term(r_arr, f_F_arr, t)

    # calculate fat contribution to signal
    fat_contribution = rho_F * sum_term

    # calculate complex signal
    signal = rho_W + fat_contribution

    return signal


def single_peak_fat_model_w_decay(x, t, f_F):
    '''
    Return complex signal for single peak fat model with decay

    Input(s):
        x: list containing parameters:
            - rho_W (float): amplitude of water component
            - rho_F (float): amplitude of fat component
            - R2_star (float): relaxation constant [ms^-1]
        t (np.array): echo-time [ms]
        f_F (float): frequency of fat component [kHz == ms^-1]

    Output(s):
        signal (complex): complex signal of single peak fat model with decay
    '''

    # unpack parameters
    rho_W, rho_F, R2_star = x
    
    # calculate the single peak signal without decay
    single_peak_no_decay_signal = single_peak_fat_model([rho_W, rho_F],t, f_F)

    # calculate the decay term
    exp_decay = np.exp(-t * R2_star)
    
    # apply decay to signal
    signal = single_peak_no_decay_signal * exp_decay

    return signal 


def multi_peak_fat_model_w_decay(x, t, r_arr, f_F_arr):
    '''
    Return complex signal for multi peak fat model with decay
    
    Input(s):
        x: list containing parameters:
            - rho_W (float): amplitude of water component
            - rho_F (float): amplitude of fat component
            - R2_star (float): relaxation constant [ms^-1]
        t (np.array): echo-time [ms]
        r_arr (np.array): relative amplitude of spectral fat components
        f_F_arr (np.array): frequency of fat components [kHz == ms^-1]

    Output(s):
        signal (complex): complex signal of multi peak fat model with decay
    '''

    # unpack parameters
    rho_W, rho_F, R2_star = x
    
    # calculate the multi peak signal without decay
    multi_peak_no_decay_signal = multi_peak_fat_model([rho_W, rho_F], t, r_arr, f_F_arr)

    # calculate the decay term
    exp_decay = np.exp(-t * R2_star)
    
    # apply decay to signal
    signal = multi_peak_no_decay_signal * exp_decay

    return signal

################################ BIOPHYSICAL MODEL UTLITY ################################


def get_S0_PDFF(rho_W, rho_F):
    '''
    Calculate signal at t=0 and proton density fat fraction

    Input(s):
        rho_W (float): amplitude of water component
        rho_F (float): amplitude of fat component

    Output(s):
        S0 (float): signal at t=0
        PDFF (float): the proton density fat fraction
    '''

    S0 = rho_W + rho_F
    if type(rho_F) == float or type(rho_F) == int:
        PDFF = np.divide(rho_F, S0, out=np.zeros(1), where=(S0 != 0))[0]
    else:    
        PDFF = np.divide(rho_F, S0, out=np.zeros(rho_F.shape), where=(S0 != 0))

    return S0, PDFF

def get_rhoW_rhoF(S0, PDFF):
    '''
    Calculate water/fat contributions to signal

    Input(s):
        S0 (float): signal at t=0
        PDFF (float): proton density fat fraction

    Output(s):
        rho_W (float): amplitude of water component
        rho_F (float): amplitude of fat component
    '''

    rho_W = S0 * (1 - PDFF)
    rho_F = S0 * PDFF
    
    return rho_W, rho_F


def add_noise(signal, sigma):
    '''
    Add underlying Gaussian noise to complex signal

    Input(s):
        signal (np.array): complex signal at multiple echo-times
        sigma (float): standard deviation of underlying complex gaussian distributions

    Output(s):
        noisy_signal (np.array): noisy complex signal
    '''

    # create real and imaginary noise 
    real_noise = np.random.normal(loc=0.0, scale=sigma, size=signal.shape)
    imag_noise = 1j * np.random.normal(loc=0.0, scale=sigma, size=signal.shape)
    noisy_signal = signal + real_noise + imag_noise
    
    return noisy_signal



################################ DEFINE BIOPHYSICAL MODEL - FOR FASTER PROCESSING ################################


def biophysical_model_CF(x, t, sum_term):
    '''
    Purpose: calculate complex biophysical model signal for CF

    Input(s):
        x: list containing parameters:
            - rho_W (float): amplitude of water component
            - rho_F (float): amplitude of fat component
            - R2_star (float): relaxation constant [ms^-1]
        t (np.array): echo-time [ms]
        sum_term (complex): sum over all spectral fat components

    Output(s):
        signal (complex): complex signal of multi peak fat model with decay
    '''

    # unpack parameters
    rho_W, rho_F, R2_star = x

    # calculate signal without decay
    signal = rho_W + rho_F * sum_term

    # calculate the decay term
    exp_decay = np.exp(-t * R2_star)

    # apply decay to signal
    signal = signal * exp_decay
    
    return signal



def biophysical_model_DL(S0, PDFF, R2_star, t, sum_term):
    '''
    Purpose: calculate complex biophysical model signal for DL

    Input(s):
        S0 (array of shape (N,1)): signal at time t=0
        PDFF (array of shape (N,1)): proton density fat fraction
        R2* (array of shape (N,1)): relaxation constant [ms^-1]
        t (np.array): echo-time [ms]
        sum_term (complex): sum over all spectral fat components

    Output(s):
        signal (complex): complex signal of multi peak fat model with decay
    '''

    # get rhoW and rhoF
    rho_W = S0 * (1 - PDFF)
    rho_F = S0 * PDFF

    # calculate signal without decay
    signal = rho_W + rho_F * sum_term

    # calculate the decay term
    try:
        exp_decay = torch.exp(-t * R2_star)
    except TypeError:
        exp_decay = np.exp(-t * R2_star)

    # apply decay to signal
    signal = signal * exp_decay
    
    return signal