import torch
import torch.nn as nn
import numpy as np
import pickle
from src.biophysical_models import get_sum_term, biophysical_model_DL
from src.deep_learning.deep_learning_fcns import get_optimizer, StandardRicianLogLike
from src.data.data_generation import get_train_val_data
from config import create_directory
#from config import device


################################ DEFINE NETWORK AND OTHER HELPER FUNCTIONS ################################
    

def StandardRicianLoss(predictions, inputs):
    '''
    Standard Rician loss function (adapted from Rician loss function in https://arxiv.org/abs/2307.07072)
    corresponding to a standardised Rician PDF (sigma=1)
    Use if predictions and inputs are normalised by sigma

    Input(s):
        predictions: predicted signal
        inputs: measured signal
    '''
    # Rician loss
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
    n_batch = inputs.shape[0]
    loss = -torch.sum(log_pdf) / n_batch
    return loss



class net_SSL(nn.Module):
    '''
    Network architecture for fully-connected SSL Deep Neural Network encoder
    '''
    
    def __init__(self, input_features, intermediate_features, n_hidden, output_features, echo_times, r_arr, f_F_arr, boundary, constraint):
        '''
        Initialize the 'nn.Module', operating on torch.tensors of shape (batch_size, input_features)
        
        inputs:
            input_features (integer): size of input
            intermediate_features (integer): number of nodes per layer
            n_hidden (integer): number of hidden layers
            output_features (integer): number of features to output
            echo_times (np.array): array of echo times [ms^-1]
            r_arr (np.array): relative amplitude of spectral fat components
            f_F_arr (np.array): frequency of fat components [kHz == ms^-1]
            boundary (float): PDFF value separating low and high PDFF degenerate subspaces
            constraint (string): either 'entire' (entire space), 'water' (water subspace) or 'fat' (fat subspace)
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
        

        ##### PDFF TRANSFORMS #####
        
        def sine_transform(x):
            '''
            Use sine function to bound input to [0,1]
            '''
            return torch.sin(x) /2 + 0.5

        # PDFF bound to [0,1]
        if constraint == 'entire':
            self.PDFF_transform = lambda PDFF: sine_transform(PDFF)
        # PDFF bound to [0, boundary]
        elif constraint == 'water':
            self.PDFF_transform = lambda PDFF: sine_transform(PDFF)*boundary
        # PDFF bound to [boundary, 1]
        elif constraint == 'fat':
            self.PDFF_transform = lambda PDFF: 1 - sine_transform(PDFF)*(1-boundary)
        

        ##### DECODER REQUIREMENTS #####
            
        self.echo_times = torch.tensor(echo_times, dtype=torch.float32)#.to(device)

        # calculate sum term in physical model (defined a priori)
        sum_term = get_sum_term(r_arr, f_F_arr, echo_times)
        self.sum_term = torch.tensor(sum_term, dtype=torch.complex64)#.to(device)

        
    def forward(self, x):
        '''
        Perform forward pass of neural network
            - predict parameters using encoder
            - reconstruct signal ('decoder')

        input:
            x (torch.tensor of shape (batch_size, input_features)): magnitude signal at different echo-times

        output:
            pred_signal (torch.tensor of shape (batch_size, input_features)): outputs of decoder (reconstructed magnitude signals)
            params (torch.tensor of shape (batch_size, output_features)): outputs of encoder (tissue parameters)
        '''
        
        ##### ENCODER #####

        # get encoder parameter estimates
        params = self.encoder(x)
        S0 = params[:, 0].unsqueeze(1)
        PDFF = params[:, 1].unsqueeze(1)
        R2_star = params[:,2].unsqueeze(1)

        # transform parameter estimates such that they are physically plausible
        S0 = torch.square(S0)               # non-negative (using exp resulted in exploding gradients)
        PDFF = self.PDFF_transform(PDFF)    # force PDFF within appropriate range
        R2_star = torch.square(R2_star)     # non-negative
        # concatenate new parameters
        params = torch.cat((S0, PDFF, R2_star), dim=1)


        ##### DECODER #####

        # complex signal
        pred_signal = biophysical_model_DL(S0=S0, PDFF=PDFF, R2_star=R2_star, t=self.echo_times, sum_term=self.sum_term)

        # magnitude signal
        pred_signal = torch.abs(pred_signal)
        
        return pred_signal, params


################################ TRAINING FUNCTIONS - CONVENTIONAL SSL ################################


def training_loop_SSL(max_epochs, net, optimizer, criterion, trainloader, valloader, patience, path):
    '''
    Function to train the SSL network

    Input(s):
        max_epochs (float): maximal number of epochs
        net (nn.Module): initialised network
        optimizer (torch.optim): optimizer
        criterion: loss function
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


    # loop through epochs
    for epoch in range(max_epochs):

        # set network to training mode
        net.train()

        # loop through training dataloader
        for inpts, _ in trainloader:
            #inpts = inpts.to(device)
            # set the parameter gradients to zero
            optimizer.zero_grad()
            # forward pass
            pred_signal, _ = net(inpts)
            # loss calculation
            loss = criterion(pred_signal, inpts)
            # backward pass
            loss.backward()
            # optimizer step
            optimizer.step()


        # set network to evaluation mode
        net.eval()
        # do not compute gradients on validation data
        with torch.no_grad():

            # loop through training and validation dataloaders to store training and validation loss 
            for arr, loader in zip([train_losses, val_losses], [trainloader, valloader]):

                # calculate loss
                loss = 0

                for inpts, _ in loader:
                    # inpts = inpts.to(device)
                    # forward pass
                    outpts, _ = net(inpts)
                    # loss calculation
                    # to get sum rather than mean, multiply by length of 'inpts'
                    loss += criterion(outpts, inpts) * inpts.shape[0]


                # calculate mean loss
                # divide by number of samples in the dataset
                loss /= len(loader.dataset)
                arr.append(loss.item()) 
                
        print('Epoch {}: Train loss: {} || Valid loss: {}'.format(epoch+1, train_losses[-1], val_losses[-1]))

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
    #torch.save(dict_opt, path+'opt.pt')
    print('Model saved.')
    # save loss history
    with open(path+'loss.pickle', 'wb') as handle:
        pickle.dump([train_losses, val_losses], handle, protocol=pickle.HIGHEST_PROTOCOL)



def train_SSL(space, constraint, path_str, echo_times, train_hyperP,
               s0_bound, R2star_bounds, boundary, sigma, r_arr, f_F_arr, seed_n=100):
    '''
    Function to run training for SSL

    Input(s):
        space (string): either 'entire' (entire space), 'water' (water subspace) or 'fat' (fat subspace)
                        determines the data in the training set
        constraint (string): either 'entire' (entire space), 'water' (water subspace) or 'fat' (fat subspace)
                             determines the network constraint
        path_str (string): path to save outputs
        echo_times (np.array): array of echo times [ms^-1]
        train_hyperP (dictionary): training hyperparameters
        boundary (float): PDFF value separating low and high PDFF degenerate subspaces
        signal_to_fit (np.array of shape (N, len(echo_times)) ): measured signal to fit
        sigma (float): noise standard deviation
        r_arr (np.array): relative amplitude of spectral fat components
        f_F_arr (np.array): frequency of fat components [kHz == ms^-1]
        seed_n (integer): seed number
    '''

    path_str = path_str + constraint + '_constraint_on_'+ space + '_space' + '/'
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


    # normalise signal by sigma
    train_signal = train_signal / sigma
    val_signal = val_signal / sigma

    # initialise dataloaders
    # train
    train_dataset = torch.utils.data.TensorDataset(torch.tensor(train_signal, dtype=torch.float32), torch.tensor(train_x, dtype=torch.float32))
    trainloader = torch.utils.data.DataLoader(train_dataset, batch_size=train_hyperP['batch_size'], shuffle=True, drop_last=True)
    # validation
    val_dataset = torch.utils.data.TensorDataset(torch.tensor(val_signal, dtype=torch.float32), torch.tensor(val_x, dtype=torch.float32))
    valloader = torch.utils.data.DataLoader(val_dataset, batch_size=train_hyperP['batch_size'], shuffle=False, drop_last=False)

    # initialise network, loss and optimizer
    torch.manual_seed(seed_n)
    net = net_SSL(input_features=len(echo_times), intermediate_features=len(echo_times), n_hidden=3, output_features=len(train_x[0]),
                  echo_times=echo_times, r_arr=r_arr, f_F_arr=f_F_arr, boundary=boundary, constraint=constraint)
    #net = net.to(device)
    criterion = StandardRicianLoss
    optimizer = get_optimizer(net)

    # run training loop
    training_loop_SSL(max_epochs=train_hyperP['max_epochs'], net=net, optimizer=optimizer, 
                      criterion=criterion, trainloader=trainloader, valloader=valloader,
                      patience=train_hyperP['patience'], path=path_str)



################################ TRAINING FUNCTIONS - ADAPTATION SSL ################################


def training_loop_SSL_adapt(max_epochs, net, optimizer, criterion, trainloader, patience, path):
    '''
    Function to train the SSL network using adaptation method

    Input(s):
        max_epochs (float): maximal number of epochs
        net (nn.Module): initialised network
        optimizer (torch.optim): optimizer
        criterion: loss function
        trainloader (DataLoader): training dataloader
        patience (integer): number of epochs for early stopping
        path (string): path to folder to save
    '''
    # initialise worst loss
    best_train_loss = torch.inf

    # initialise lists to store training loss at each epoch
    train_losses = []


    # loop through epochs
    for epoch in range(max_epochs):

        # set network to training mode
        net.train()

        # loop through training dataloader
        for inpts in trainloader:
            #inpts = inpts.to(device)
            # set the parameter gradients to zero
            optimizer.zero_grad()
            # forward pass
            pred_signal, _ = net(inpts)
            # loss calculation
            loss = criterion(pred_signal, inpts)
            # backward pass
            loss.backward()
            # optimizer step
            optimizer.step()


        # set network to evaluation mode
        net.eval()
        # do not compute gradients
        with torch.no_grad():

            # calculate loss
            loss = 0

            for inpts in trainloader:
                #inpts = inpts.to(device)
                # forward pass
                outpts, _ = net(inpts)
                # loss calculation
                # to get sum rather than mean, multiply by length of 'inpts'
                loss += criterion(outpts, inpts) * inpts.shape[0]


            # calculate mean loss
            loss /= len(trainloader.dataset)
            train_losses.append(loss.item()) 
                
        print('Epoch {}: Train loss: {}'.format(epoch+1, train_losses[-1]))

        # early stopping

        # if latest loss is better than previous best loss
        # save model parameters, reset patience, store new best loss
        if train_losses[-1] < best_train_loss:
            best_train_loss = train_losses[-1]
            dict_model = net.state_dict()
            #dict_opt = optimizer.state_dict()
            pat = 0

        # otherwise increase patience count
        else:
            pat += 1
            # early stopping if patience count reaches required patience
            if pat == patience:
                print('Early Stopping: Loss did not decrease for', patience, 'epochs.')
                break

    print('Training done.')

    # save lowest loss model
    torch.save(dict_model, path+'model.pt')
    #torch.save(dict_opt, 'ssl_opt.pt')
    print('Model saved.')
    # save loss history
    with open(path+'loss.pickle', 'wb') as handle:
        pickle.dump([train_losses], handle, protocol=pickle.HIGHEST_PROTOCOL)



def train_SSL_adapt(constraint, path_str, echo_times, train_hyperP,
                      boundary, signal_to_fit, sigma, r_arr, f_F_arr, seed_n=100):
    '''
    Function to run training for the SSL adaptation method

    Input(s):
        constraint (string): either 'entire' (entire space), 'water' (water subspace) or 'fat' (fat subspace)
        path_str (string): path to save outputs
        echo_times (np.array): array of echo times [ms^-1]
        train_hyperP (dictionary): training hyperparameters
        boundary (float): PDFF value separating low and high PDFF degenerate subspaces
        signal_to_fit (np.array of shape (N, len(echo_times)) ): measured signal to fit
        sigma (float): noise standard deviation
        r_arr (np.array): relative amplitude of spectral fat components
        f_F_arr (np.array): frequency of fat components [kHz == ms^-1]
        seed_n (integer): seed number
    '''

    path_str = path_str + constraint + '_constraint' + '/'
    create_directory(path_str)

    # normalise signal by sigma
    signal_to_fit = signal_to_fit / sigma

    # create dataloader
    trainloader = torch.utils.data.DataLoader(torch.tensor(signal_to_fit, dtype=torch.float32), batch_size=train_hyperP['batch_size'], shuffle=True, drop_last=True)

    # initialise network, loss and optimizer
    torch.manual_seed(seed_n)
    net = net_SSL(input_features=len(echo_times), intermediate_features=len(echo_times), n_hidden=3, output_features=3,
                  echo_times=echo_times, r_arr=r_arr, f_F_arr=f_F_arr, boundary=boundary, constraint=constraint)
    #net = net.to(device)
    criterion = StandardRicianLoss
    optimizer = get_optimizer(net)

    # run training loop
    training_loop_SSL_adapt(max_epochs=train_hyperP['max_epochs'], net=net, optimizer=optimizer, 
                      criterion=criterion, trainloader=trainloader,
                      patience=train_hyperP['patience'], path=path_str)
    


################################ TESTING FUNCTIONS ################################


def predict_SSL(signal, net, sigma):
    '''
    Get outputs of a single SSL network, using sigma normalisation

    Input(s):
        signal (np.array): signal at multiple echo-times
        net (nn.Module): ML network
        sigma (float): estimated value of udnerlying complex Gaussian noise
    Output(s):
        signal_outpts (torch.tensor): signal outputs of decoder
        outpts (torch.tensor): parameter outputs of encoder, 'de-normalised'
    '''

    signal = signal / sigma
    inputs = torch.tensor(signal, dtype=torch.float32)

    # create DataLoader to run data through ML network
    testloader = torch.utils.data.DataLoader(inputs, batch_size=signal.shape[0], shuffle=False, drop_last=False)
            
    net.eval()
    with torch.no_grad():
        for inpts in testloader:
            # forward pass
            signal_outpts, outpts = net(inpts)
            # 'de-normalise' S0 predictions
            outpts[:,0] = outpts[:,0] * sigma 

    return signal_outpts, outpts



def combine_predict_SSL(signal, sigma, net_water, net_fat):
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

    ##### WATER PREDICTION #####
    water_signal_pred, outputs_water = predict_SSL(signal=signal, net=net_water, sigma=sigma)
    # likelihood of water outputs
    # 'sigma-normalise' the measured signal
    water_like = StandardRicianLogLike(predictions=water_signal_pred, inputs=signal/sigma)

    ##### FAT PREDICTION #####
    fat_signal_pred, outputs_fat = predict_SSL(signal=signal, net=net_fat, sigma=sigma)
    # likelihood of fat outputs
    # 'sigma-normalise' the measured signal
    fat_like = StandardRicianLogLike(predictions=fat_signal_pred, inputs=signal/sigma)
        
    # compare outputs
    mask = (water_like > fat_like)[:, np.newaxis]  # shape (len(signal), 1)
    chosen_outputs = np.where(mask, outputs_water, outputs_fat)
    
    return chosen_outputs, outputs_water, outputs_fat
