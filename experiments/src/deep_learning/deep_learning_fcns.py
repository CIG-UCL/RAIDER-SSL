import torch
import numpy as np


def get_optimizer(net):
    '''
    Function to define optimizer

    Input(s):
        net: neural network object
    '''

    return torch.optim.Adam(net.parameters(), lr=0.001)#, weight_decay=0.0001)



def StandardRicianLogLike(predictions, inputs):
    '''
    Standard Rician Likelihood (adapted from Rician Loss function in https://arxiv.org/abs/2307.07072)
    corresponding to a standardised Rician PDF (sigma=1)
    Use if predictions and inputs are normalised by sigma

    Input(s):
        predictions (torch.tensor or np.array of shape (N,3)): outputs of the network
        inputs (torch.tensor or np.array of shape (N,3)): measured signal
    Output(s):
        log_like (torch.tensor of len(N)): Rician log-likelihood loss value
    '''

    # convert np.array to torch.tensor
    if type(predictions) == np.ndarray:
        predictions = torch.tensor(predictions, dtype=torch.float32)
    if type(inputs) == np.ndarray:
        inputs = torch.tensor(inputs, dtype=torch.float32)

    # calculate loss
    term1 = torch.log(inputs)
    term2 = -(inputs ** 2 + predictions ** 2) / 2
    #
    z = (inputs * predictions)
    I0e = torch.special.i0e(z)
    lI0e = torch.log(I0e)
    term3 = lI0e + z
    #
    log_pdf = term1 + term2 + term3
    #
    log_like = torch.sum(log_pdf, axis=1)
    return log_like
