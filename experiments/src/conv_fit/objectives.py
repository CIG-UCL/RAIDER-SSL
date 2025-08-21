from scipy.special import i0e
import numpy as np
from src.biophysical_models import biophysical_model_CF


def neg_rician_log_likelihood(x, t, y_obs, sum_term, sigma):
    '''
    Rician log-likelihood objective function to optimize model parameters

    Input(s):
        x: list containing parameters:
            - rho_W (float): amplitude of water component
            - rho_F (float): amplitude of fat component
            - R2_star (float): relaxation constant [ms^-1]
        t (np.array): echo-time [ms]
        y_obs(np.array): measured magnitude signal at echo-times
        sum_term (complex): sum over all spectral fat components
        sigma (float): standard deviation of underlying complex gaussian noise

    Output(s):
        minus_log_like (float): negative log likelihood
    '''

    # predicted complex signal from the model
    complex_y_pred = biophysical_model_CF(x=x, t=t, sum_term=sum_term)
    # predicted magnitude signal
    y_pred = np.abs(complex_y_pred)

    # calculate sigma squared term
    sigma_squared = sigma **2

    # calculate terms 1 and 2
    term1 = np.log(y_obs / sigma_squared)
    term2 = -(y_obs**2 + y_pred**2) / (2 * sigma_squared)
    # calculate term 3
    z = (y_obs * y_pred) / sigma_squared
    I0e = i0e(z)
    lI0e = np.log(I0e)
    term3 = lI0e + z

    log_pdf = term1 + term2 + term3    
    # minus sign in front since we want to maximise log-likelihood
    # so we can minimize -L
    minus_log_like = -np.sum(log_pdf)

    return minus_log_like



def neg_rician_log_likelihood_with_sigma(x, t, y_obs, sum_term):
    '''
    Rician log-likelihood objective function to optimize model parameters,
    with sigma as a parameter.

    Input(s):
        x: list containing parameters:
            - rho_W (float): amplitude of water component
            - rho_F (float): amplitude of fat component
            - R2_star (float): relaxation constant [ms^-1]
            - sigma (float): standard deviation of underlying complex gaussian noise
        t (np.array): echo-time [ms]
        y_obs(np.array): measured magnitude signal at echo-times
        sum_term (complex): sum over all spectral fat components

    Output(s):
        minus_log_like (float): negative log likelihood
    '''

    # predicted complex signal from the model
    complex_y_pred = biophysical_model_CF(x=x[0:3], t=t, sum_term=sum_term)
    # predicted magnitude signal
    y_pred = np.abs(complex_y_pred)

    # calculate sigma squared term
    sigma_squared = x[3] **2

    # calculate terms 1 and 2
    term1 = np.log(y_obs / sigma_squared)
    term2 = -(y_obs**2 + y_pred**2) / (2 * sigma_squared)
    # calculate term 3
    z = (y_obs * y_pred) / sigma_squared
    I0e = i0e(z)
    lI0e = np.log(I0e)
    term3 = lI0e + z

    log_pdf = term1 + term2 + term3
    # minus sign in front since we want to maximise log-likelihood
    # so we can minimize -L
    minus_log_like = -np.sum(log_pdf)

    return minus_log_like