
import torch
import torch.nn as nn
import numpy as np
import pickle
from src.biophysical_models import get_sum_term, biophysical_model_DL
from src.data.data_processing import get_idx_in_phase
from src.data.data_generation import get_train_val_data
from src.deep_learning.deep_learning_fcns import get_optimizer, StandardRicianLogLike
from config import create_directory
#from config import device


################################ DEFINE RAIDER NETWORK AND OTHER HELPER FUNCTIONS ################################


def estimate_S0_monoexponential_decay(t, signal, idx_1, idx_2):
    '''
    Estimate S0 from decay between 2 points closest to peak TEs

    Input(s): 
        t (np.array): echo-times [ms]
        signal(np.array): magnitude signal at echo-times
        idx_1 (integer): index of echo-time that is closest to the first in-phase time
        idx_2 (integer): index of echo-time that is closest to the second in-phase time

    Output(s):
        est_S0 (float): estimated S0
    '''
    ta = t[idx_1]
    tb = t[idx_2]
    if len(signal.shape) == 2:
        Sa = signal[:,idx_1]
        Sb = signal[:,idx_2]
        max_sig, _ = torch.max(signal, dim=1) # max signal per voxel
    elif len(signal.shape) == 1:
        Sa = signal[idx_1]
        Sb = signal[idx_2]
        max_sig = torch.max(signal) # max signal

    num = - ta * torch.log(Sb) + tb * torch.log(Sa)
    denom = tb - ta

    est_S0 = torch.exp(num/denom)
    # set estimation to maximal measured signal
    # if estimation is smaller than it
    # element-wise comparison
    est_S0 = torch.fmax(est_S0, max_sig)

    return est_S0



def estimate_S0_ltsq(measured_sig, net_outputs, echo_times, r_arr, f_F_arr):
    '''
    Calculate S0 from output of NN using ltsq

    Inputs:
        measured_sig (np.array): unnormalised measured magnitude signal
        net_outputs (torch.tensor): outputs of neural network
        echo_times (np.array): echo-times [ms]
        r_arr (np.array): relative amplitude of spectral fat components
        f_F_arr (np.array): frequency of fat components [kHz == ms^-1]
    
    Output:
        s0_estimates (np.array): tensor containing S0 estimations
    '''

    # calculate 'A' matrix (using S0 = 1)
    echo_times = torch.tensor(echo_times, dtype=torch.float32)
    sum_term = torch.tensor(get_sum_term(r_arr, f_F_arr, echo_times), dtype=torch.complex64)
    A = torch.abs(biophysical_model_DL(torch.ones((net_outputs.shape[0],1)), net_outputs[:,0].reshape(-1,1), net_outputs[:,1].reshape(-1,1), echo_times, sum_term))

    # by taking individual rows of A and measured_sig,
    # we can calculate the dot-product instead of using matmul
    s0_estimates = torch.sum(A * measured_sig, axis=1) / torch.sum(A * A, axis=1)

    return s0_estimates



class net_SL_RAIDER(nn.Module):
    '''
    Network architecture for fully-connected SL Deep Neural Network as in RAIDER
    '''
    
    def __init__(self, input_features, intermediate_features, n_hidden, output_features, echo_times, f_F_single):
        '''
        Initialize the 'nn.Module', operating on torch.tensors of shape (batch_size, input_features)
        
        inputs:
            input_features (integer): size of input
            intermediate_features (integer): number of nodes per layer
            n_hidden (integer): number of hidden layers
            output_features (integer): number of features to output
            echo_times (np.array): echo-times [ms]
            f_F_single (np.array): frequency shift of main fat peak [kHz == ms^-1] for single-peak model
        '''
        super().__init__()

        ##### ENCODER: MLP #####

        # create ModuleList object to store all layers
        all_layers = nn.ModuleList()

        # input layer
        all_layers.append(nn.Linear(in_features=input_features, out_features=intermediate_features, bias=True))
        all_layers.append(nn.ELU())

        # n_hidden hidden layers
        for _ in range(n_hidden):
            all_layers.append(nn.Linear(in_features=intermediate_features, out_features=intermediate_features, bias=True))        
            all_layers.append(nn.ELU())

        # output layer
        all_layers.append(nn.Linear(in_features=intermediate_features, out_features=output_features, bias=True))

        # create Sequential object using the ModuleList (because it has a forward method)
        self.encoder = nn.Sequential(*all_layers)


        ##### NORMALISATION REQUIREMENTS #####

        # get idx closest to in-phase peaks to estimate S0 for normalisation
        idx_1, idx_2 = get_idx_in_phase(t=echo_times, f_F_single=f_F_single)
        self.idx_1 = idx_1
        self.idx_2 = idx_2
        self.echo_times = echo_times

        
    def forward(self, x):
        '''
        Perform forward pass of neural network

        input:
            x (torch.tensor of shape (batch_size, input_features)): magnitude signal at different echo-times

        output:
            params (torch.tensor of shape (batch_size, output_features)): outputs of encoder (tissue parameters)
        '''
        
        # normalise signal
        x = x / estimate_S0_monoexponential_decay(t=self.echo_times, signal=x, idx_1=self.idx_1, idx_2=self.idx_2).reshape(-1,1)

        params = self.encoder(x)
        
        return params



################################ TRAINING FUNCTIONS ################################


def training_loop_SL_RAIDER(max_epochs, net, optimizer, trainloader, valloader, patience, path):
    '''
    Function to train supervised learning network

    Input(s):
        max_epochs (float): maximal number of epochs
        net (nn.Module): initialised network
        optimizer (torch.optim): optimizer
        trainloader (DataLoader): training dataloader
        valloader (DataLoader): validation dataloader
        patience (integer): number of epochs for early stopping
        path (string): path to folder to save
    '''

    # initialise worst validation loss
    best_val_loss = torch.inf

    # initialise lists to store training and validation loss at each epoch
    train_losses = []
    val_losses = []
    train_param_losses = []
    val_param_losses = []

    # loop through epochs
    for epoch in range(max_epochs):

        # set network to training mode
        net.train()

        # loop through training datalaoder
        for inpts, trgts in trainloader:

            # set the parameter gradients to zero
            optimizer.zero_grad()
            # forward pass
            outpts = net(inpts)
            # loss calculation
            loss = torch.nn.MSELoss(reduction='mean')(outpts, trgts)
            # backward pass
            loss.backward()
            # optimizer step
            optimizer.step()


        # set network to evaluation mode
        net.eval()
        # do not compute gradients on validation data
        with torch.no_grad():

            # loop through training and validation dataloaders to store training and validation loss
            for arr, param_arr, loader in zip([train_losses, val_losses], [train_param_losses, val_param_losses], [trainloader, valloader]):

                # calculate SSE
                # to store loss for each tissue parameter individually
                # get number of tissue parameters being optimised
                # first index of load.dataset is sample number,
                # second index represents either signal [0] or tissue parameters [1]
                loss = torch.zeros(len(loader.dataset[0][1]))

                for inpts, trgts in loader:
                    # forward pass
                    outpts = net(inpts)
                    # loss calculation
                    # calculate SE for all samples and predicted parameters
                    # and sum over parameter dimension
                    loss += torch.sum(torch.nn.MSELoss(reduction='none')(outpts,trgts), dim=0)


                # calculate MSE and append
                # divide by number of samples in the dataset
                loss /= len(loader.dataset)
                param_arr.append(loss.tolist())
                arr.append(torch.sum(loss).item())


        print('Epoch {}: Train MSE loss: {} || Valid MSE loss: {}'.format(epoch+1, train_losses[-1], val_losses[-1]))


        # early stopping

        # if latest validation loss is better than previous best validiation loss
        # save model parameters, reset patience, store new best validation loss
        if val_losses[-1] < best_val_loss:
            best_val_loss = val_losses[-1]
            dict_model = net.state_dict()
            #dict_opt = optimizer.state_dict()
            pat = 0

        # otherwise increase patience count
        else:
            pat += 1
            # early stopping if patience count reaches required patience
            if pat == patience:
                print('Early Stopping: Validation Loss did not decrease for', patience, 'epochs.')
                break

    print('Training done.')

    # save lowest validation loss model
    torch.save(dict_model, path+'model.pt')
    #torch.save(dict_opt, 'ssl_opt.pt')
    print('Model saved.')
    # save loss history
    with open(path+'loss.pickle', 'wb') as handle:
        pickle.dump([train_losses, val_losses, train_param_losses, val_param_losses], handle, protocol=pickle.HIGHEST_PROTOCOL)



def train_SL_RAIDER(space, path_str, echo_times, train_hyperP, 
             s0_bound, R2star_bounds, boundary, sigma, r_arr, f_F_arr, f_F_single, seed_n=100):
    '''
    function to run training for SL

    Input(s):
        space (string): either 'entire' (entire space), 'water' (water subspace) or 'fat' (fat subspace)
        path_str (string): path to save outputs
        echo_times (np.array): array of echo times [ms^-1]
        train_hyperP (dictionary): training hyperparameters
        S0_bound (float/integer or list): float/integer --> value of S0
                                           list --> bounds for S0 values to sample from
        PDFF_bounds (list): bounds for PDFF values to sample from
        R2star_bounds (list): bounds for R2star values to sample from
        boundary (float): PDFF value separating low and high PDFF degenerate subspaces
        sigma (float): noise standard deviation
        r_arr (np.array): relative amplitude of spectral fat components
        f_F_arr (np.array): frequency of fat components [kHz == ms^-1]
        f_F_single (float): frequency shift of main fat peak [kHz == ms^-1]
        seed_n (integer): seed number
    '''

    path_str = path_str + space + '/'
    create_directory(path_str)

    if space == 'entire':
        pdff_bounds = [0, 1]
    elif space == 'water':
        pdff_bounds = [0,boundary]
    elif space == 'fat':
        pdff_bounds = [boundary, 1]


    train_x, val_x, train_signal, val_signal = get_train_val_data(N=train_hyperP['N'], S0_bounds=s0_bound,
                                                                             PDFF_bounds=pdff_bounds, R2star_bounds=R2star_bounds,
                                                                             sigma=sigma, t=echo_times,
                                                                             r_arr=r_arr, f_F_arr=f_F_arr)

    # remove S0 from labels
    train_x = train_x[:,1:]
    val_x = val_x[:,1:]

    # initialise dataloaders
    # train
    train_dataset = torch.utils.data.TensorDataset(torch.tensor(train_signal, dtype=torch.float32), torch.tensor(train_x, dtype=torch.float32))
    trainloader = torch.utils.data.DataLoader(train_dataset, batch_size=train_hyperP['batch_size'], shuffle=True, drop_last=True)
    # validation
    val_dataset = torch.utils.data.TensorDataset(torch.tensor(val_signal, dtype=torch.float32), torch.tensor(val_x, dtype=torch.float32))
    valloader = torch.utils.data.DataLoader(val_dataset, batch_size=train_hyperP['batch_size'], shuffle=False, drop_last=False)

    # initialise network and optimizer
    torch.manual_seed(seed_n)
    net = net_SL_RAIDER(input_features=len(echo_times), intermediate_features=len(echo_times), n_hidden=3, output_features=len(train_x[0]),
                 echo_times=echo_times, f_F_single=f_F_single)
    optimizer = get_optimizer(net)

    # run training loop
    training_loop_SL_RAIDER(max_epochs=train_hyperP['max_epochs'], net=net, optimizer=optimizer, 
                     trainloader=trainloader, valloader=valloader, 
                     patience=train_hyperP['patience'], path=path_str)
    


################################ TESTING FUNCTIONS ################################


def predict_SL_RAIDER(signal, net, t, r_arr, f_F_arr):
    '''
    Get outputs of a single SL network

    Input(s):
        signal (np.array): signal at multiple echo-times
        net (nn.Module): ML network
    Output(s):
        outpts (torch.tensor): outputs of network
    '''

    # create DataLoader to run data through ML network
    inputs = torch.tensor(signal, dtype=torch.float32)
    testloader = torch.utils.data.DataLoader(inputs, batch_size=signal.shape[0], shuffle=False, drop_last=False)
            
    net.eval()
    with torch.no_grad():
        for inpts in testloader:
            # forward pass
            outpts = net(inpts)

    # only PDFF and R2* are outputs of the model, therefore get S0 estimates
    s0_estimates = estimate_S0_ltsq(measured_sig=inputs, net_outputs=outpts, echo_times=t, r_arr=r_arr, f_F_arr=f_F_arr)
    # concatenate them to outputs
    outpts = torch.cat((s0_estimates.reshape(-1,1),outpts), dim=1)

    return outpts




def combine_predict_SL_RAIDER(signal, t, r_arr, f_F_arr, sigma, net_water, net_fat):
    '''
    Select output from water and fat SL networks using rician likelihood

    Input(s):
        signal (np.array): signal at multiple echo-times
        t (np.array): echo-times [ms]
        r_arr (np.array): relative amplitude of spectral fat components
        f_F_arr (np.array): frequency of fat components [kHz == ms^-1]
        sigma (float): standard deviation of underlying complex gaussian distributions
        net_water (nn.Module): first ablation network
        net_fat (nn.Module): second ablation network

    Output(s):
        chosen_outputs (np.array of shape (len(signal.shape[0],3)) ): chosen outputs based on likelihood
        water_outputs (np.array of shape (len(signal.shape[0],3)) ): water network outputs
        fat_outputs (np.array of shape (len(signal.shape[0],3)) ): fat network outputs
    '''

    # get echo-time and sum term as tensors for biophysical model calculation
    t = torch.tensor(t, dtype=torch.float32)
    sum_term = torch.tensor(get_sum_term(r_arr, f_F_arr, t), dtype=torch.complex64)

    ##### WATER PREDICTION #####
    outputs_water = predict_SL_RAIDER(signal=signal, net=net_water, t=t, r_arr=r_arr, f_F_arr=f_F_arr)
    # predicted magnitude signal
    water_signal_pred = torch.abs(biophysical_model_DL(outputs_water[:,0].reshape(-1,1),
                                                       outputs_water[:,1].reshape(-1,1),
                                                       outputs_water[:,2].reshape(-1,1),
                                                       t, sum_term))
    # likelihood of water outputs
    # 'sigma-normalise' the predicted and measured signals
    water_like = StandardRicianLogLike(predictions=water_signal_pred/sigma, inputs=signal/sigma)

    ##### FAT PREDICTION #####
    outputs_fat = predict_SL_RAIDER(signal=signal, net=net_fat, t=t, r_arr=r_arr, f_F_arr=f_F_arr)
    # predicted magnitude signal
    fat_signal_pred = torch.abs(biophysical_model_DL(outputs_fat[:,0].reshape(-1,1),
                                                     outputs_fat[:,1].reshape(-1,1),
                                                     outputs_fat[:,2].reshape(-1,1),
                                                     t, sum_term))
    # likelihood of fat outputs
    # 'sigma-normalise' the predicted and measured signals
    fat_like = StandardRicianLogLike(predictions=fat_signal_pred/sigma, inputs=signal/sigma)

    # compare outputs
    mask = (water_like > fat_like)[:, np.newaxis]  # shape (len(signal), 1)
    chosen_outputs = np.where(mask, outputs_water, outputs_fat)
    
    return chosen_outputs, outputs_water, outputs_fat
