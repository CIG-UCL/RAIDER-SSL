from scipy.optimize import minimize
import numpy as np
from joblib import Parallel, delayed
from src.biophysical_models import get_S0_PDFF, get_sum_term
from src.conv_fit.objectives import neg_rician_log_likelihood


def two_point_search(objective, t, y_obs, sum_term, sigma):
    '''
    Perform two-point search of global and local minima by gradient descent
    from MAGORINO - https://onlinelibrary.wiley.com/doi/full/10.1002/mrm.29493

    Input(s):
        objective: objective function to minimize
        t (np.array): echo-times [ms]
        y_obs(np.array): measured magnitude signal at echo-times
        sum_term (complex): sum over all spectral fat components
        sigma (float): standard deviation of noise

    Output:
        best_param (np.array): parameters of global minimum:
            - rho_W (float): amplitude of water component
            - rho_F (float): amplitude of fat component
            - R2_star (float): relaxation constant [ms^-1]
    '''

    # initialisation parameters
    R2star_init = 100/1000
    C = np.exp(t[np.argmax(y_obs)]*R2star_init) # partially compensates for R2* and chemical-shift to improve initialisation
    S_init = C * np.max(y_obs)

    # first guess: water only
    x0_1 = [S_init, 0.001, R2star_init]
    # second guess: fat only
    x0_2 = [0.001, S_init, R2star_init]
    
    # bounds for parameters
    bnds = ((0, 3 * S_init), (0, 3 * S_init), (0, 2))
    
    lowest_fun = np.inf
    best_param = [np.nan, np.nan, np.nan]

    for x0 in [x0_1, x0_2]:
        results = minimize(objective, x0, args=(t, y_obs, sum_term, sigma), bounds=bnds)
        if results['fun'] < lowest_fun:
            lowest_fun = results['fun']
            best_param = results['x']
            
    return best_param



def two_point_search_with_sigma(objective, t, y_obs, sum_term, sigma_guess):
    '''
    Perform two-point search of global and local minima by gradient descent, including fitting sigma

    Input(s):
        objective: objective function to minimize
        t (np.array): echo-times (ms)
        y_obs(np.array): measured magnitude signal at echo-times
        sum_term (complex): sum over all spectral fat components
        sigma_guess (float): guess for sigma

    Output:
        best_param (np.array): parameters of global minimum:
            - rho_W (float): amplitude of water component
            - rho_F (float): amplitude of fat component
            - R2_star (float): relaxation constant [ms^-1]
            - sigma (float): standard deviation
    '''

    # initialisation parameters
    R2star_init = 100/1000
    C = np.exp(t[np.argmax(y_obs)]*R2star_init) # partially compensates for R2* and chemical-shift to improve initialisation
    S_init = C * np.max(y_obs)
    
    
    # first guess: water only
    x0_1 = [S_init, 0.001, R2star_init, sigma_guess]
    # second guess: fat only
    x0_2 = [0.001, S_init, R2star_init, sigma_guess]
    
    # bounds for parameters
    bnds = ((0, 3 * S_init), (0, 3 * S_init), (0, 2), (sigma_guess*0.2, sigma_guess*2))
    
    lowest_fun = np.inf
    
    for x0 in [x0_1, x0_2]:
        results = minimize(objective, x0, args=(t, y_obs, sum_term), bounds=bnds)
        if results['fun'] < lowest_fun:
            lowest_fun = results['fun']
            best_param = results['x']
            
    return best_param



def conv_fit(signal, t, r_arr, f_F_arr, sigma, n_jobs=-1):
    '''
    Perform conventional fitting in parallel

    Input(s):
        signal (np.array of shape (N, len(t)) ): signal at multiple echo-times
        t (np.array): echo-times [ms]
        r_arr (np.array): relative amplitude of spectral fat components
        f_F_arr (np.array): frequency of fat components [kHz == ms^-1]
        sigma (float): standard deviation of underlying complex gaussian distributions
        n_jobs (integer): number of processes to run in parallel (n_jobs=-1 uses all available)

    Output(s):
        parameters (np.array of shape (N, 3) ): contains all estimated parameters per grid-point
    '''

    # calculate sum term first, to avoid unnecessarily computing it each time the signal is predicted
    sum_term = get_sum_term(r_arr, f_F_arr, t)
    
    # perform conventional fitting in parallel
    parameters = Parallel(n_jobs=n_jobs)(delayed(two_point_search)(neg_rician_log_likelihood, t, signal[i], sum_term, sigma) for i in range(signal.shape[0]))

    # convert {rhoW, rhoF} to {S0, PDFF}
    parameters = np.array(parameters)
    S0, PDFF = get_S0_PDFF(rho_W=parameters[:,0], rho_F=parameters[:,1])
    parameters = np.concatenate((S0.reshape(-1,1), PDFF.reshape(-1,1), parameters[:,2].reshape(-1,1)), axis=1)

    return parameters