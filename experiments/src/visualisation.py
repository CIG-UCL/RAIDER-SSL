import matplotlib.pyplot as plt
import matplotlib as mpl
from mpl_toolkits.axes_grid1 import ImageGrid
import numpy as np
from scipy.stats import binned_statistic_2d
from config import binx, biny , v_pdff_plots, v_r2star_plots


################################ DEFINE COLORMAP FOR PLOTS ################################

_parula_data = [[0.2081, 0.1663, 0.5292], 
                [0.2116238095, 0.1897809524, 0.5776761905], 
                [0.212252381, 0.2137714286, 0.6269714286], 
                [0.2081, 0.2386, 0.6770857143], 
                [0.1959047619, 0.2644571429, 0.7279], 
                [0.1707285714, 0.2919380952, 0.779247619], 
                [0.1252714286, 0.3242428571, 0.8302714286], 
                [0.0591333333, 0.3598333333, 0.8683333333], 
                [0.0116952381, 0.3875095238, 0.8819571429], 
                [0.0059571429, 0.4086142857, 0.8828428571], 
                [0.0165142857, 0.4266, 0.8786333333], 
                [0.032852381, 0.4430428571, 0.8719571429], 
                [0.0498142857, 0.4585714286, 0.8640571429], 
                [0.0629333333, 0.4736904762, 0.8554380952], 
                [0.0722666667, 0.4886666667, 0.8467], 
                [0.0779428571, 0.5039857143, 0.8383714286], 
                [0.079347619, 0.5200238095, 0.8311809524], 
                [0.0749428571, 0.5375428571, 0.8262714286], 
                [0.0640571429, 0.5569857143, 0.8239571429], 
                [0.0487714286, 0.5772238095, 0.8228285714], 
                [0.0343428571, 0.5965809524, 0.819852381], 
                [0.0265, 0.6137, 0.8135], 
                [0.0238904762, 0.6286619048, 0.8037619048], 
                [0.0230904762, 0.6417857143, 0.7912666667], 
                [0.0227714286, 0.6534857143, 0.7767571429], 
                [0.0266619048, 0.6641952381, 0.7607190476], 
                [0.0383714286, 0.6742714286, 0.743552381], 
                [0.0589714286, 0.6837571429, 0.7253857143], 
                [0.0843, 0.6928333333, 0.7061666667], 
                [0.1132952381, 0.7015, 0.6858571429], 
                [0.1452714286, 0.7097571429, 0.6646285714], 
                [0.1801333333, 0.7176571429, 0.6424333333], 
                [0.2178285714, 0.7250428571, 0.6192619048], 
                [0.2586428571, 0.7317142857, 0.5954285714], 
                [0.3021714286, 0.7376047619, 0.5711857143], 
                [0.3481666667, 0.7424333333, 0.5472666667], 
                [0.3952571429, 0.7459, 0.5244428571], 
                [0.4420095238, 0.7480809524, 0.5033142857], 
                [0.4871238095, 0.7490619048, 0.4839761905], 
                [0.5300285714, 0.7491142857, 0.4661142857], 
                [0.5708571429, 0.7485190476, 0.4493904762],
                [0.609852381, 0.7473142857, 0.4336857143], 
                [0.6473, 0.7456, 0.4188], 
                [0.6834190476, 0.7434761905, 0.4044333333], 
                [0.7184095238, 0.7411333333, 0.3904761905], 
                [0.7524857143, 0.7384, 0.3768142857], 
                [0.7858428571, 0.7355666667, 0.3632714286], 
                [0.8185047619, 0.7327333333, 0.3497904762], 
                [0.8506571429, 0.7299, 0.3360285714], 
                [0.8824333333, 0.7274333333, 0.3217], 
                [0.9139333333, 0.7257857143, 0.3062761905], 
                [0.9449571429, 0.7261142857, 0.2886428571], 
                [0.9738952381, 0.7313952381, 0.266647619], 
                [0.9937714286, 0.7454571429, 0.240347619], 
                [0.9990428571, 0.7653142857, 0.2164142857], 
                [0.9955333333, 0.7860571429, 0.196652381], 
                [0.988, 0.8066, 0.1793666667], 
                [0.9788571429, 0.8271428571, 0.1633142857], 
                [0.9697, 0.8481380952, 0.147452381], 
                [0.9625857143, 0.8705142857, 0.1309], 
                [0.9588714286, 0.8949, 0.1132428571], 
                [0.9598238095, 0.9218333333, 0.0948380952], 
                [0.9661, 0.9514428571, 0.0755333333], 
                [0.9763, 0.9831, 0.0538]]

from matplotlib.colors import ListedColormap
cmaps_ = {}
cmaps_['parula'] = ListedColormap(_parula_data, name='parula')
parula = cmaps_['parula']


################################ LEARNING CURVES ################################


def learning_curve_SL(title_str, train_losses, val_losses, train_param_losses, val_param_losses, idx):
    '''
    Purpose: plot SL learnig curve

    Inputs:
        title_str (string): string for title
        train_losses (list): training loss at each epoch
        val_losses (list): validation loss at each epoch
        idx (integer): index from which to zoom in
    '''

    train_param_losses = np.array(train_param_losses)
    train_PDFF_losses = train_param_losses[:,0]
    train_r2star_losses = train_param_losses[:,1]

    val_param_losses = np.array(val_param_losses)
    val_PDFF_losses = val_param_losses[:,0]
    val_r2star_losses = val_param_losses[:,1]

    x_epochs = np.arange(1,len(train_losses)+1, 1)

    fig, axs = plt.subplots(3, 2, figsize=(8,8))
    plt.suptitle('SL Learning Curve - ' + title_str)
    for i, (train_l, val_l) in enumerate(zip((train_losses, train_PDFF_losses, train_r2star_losses), (val_losses, val_PDFF_losses, val_r2star_losses))):
        axs[i,0].plot(x_epochs, np.sqrt(train_l), 'k', label='Training')
        axs[i,0].plot(x_epochs, np.sqrt(val_l), 'r', label='Validation', ls='dotted')
        axs[i,1].plot(x_epochs[idx:], np.sqrt(train_l[idx:]), 'k', label='Training')
        axs[i,1].plot(x_epochs[idx:], np.sqrt(val_l[idx:]), 'r', label='Validation', ls='dotted')
        #axs[i,0].set_ylim(bottom=0)
        #axs[i,1].set_ylim(bottom=0)

    axs[0,0].legend()#(loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=2)
    axs[0,0].set_title('All Epochs')
    axs[0,1].set_title('Zoom In')
    axs[2,0].set_xlabel('Epoch')
    axs[2,1].set_xlabel('Epoch')
    axs[0,0].set_ylabel('Aggregate RMSE Loss')
    axs[1,0].set_ylabel('PDFF RMSE Loss')
    axs[2,0].set_ylabel(r'$R_2^*$ RMSE Loss')
    plt.tight_layout()
    plt.show();



def learning_curve_SSL(title_str, train_losses, val_losses, idx):
    '''
    Purpose: plot and save learning curve plot

    Inputs:
        title_str (string): string for title
        train_losses (list): training loss at each epoch
        val_losses (list): validation loss at each epoch
        idx (integer): index from which to zoom in
    '''

    x_epochs = np.arange(1,len(train_losses)+1, 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10,4))
    plt.suptitle('SSL Learning Curve - ' + title_str)
    ax1.plot(x_epochs, train_losses, 'k', label='Training')
    ax1.plot(x_epochs, val_losses, 'r', label='Validation', ls='dotted')
    ax1.set_title('All Epochs')
    ax1.legend()#(loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=2)
    ax2.plot(x_epochs[idx:], train_losses[idx:], 'k', label='Training')
    ax2.plot(x_epochs[idx:], val_losses[idx:], 'r', label='Validation', ls='dotted')
    ax2.set_title('Zoom In')

    ax1.set_xlabel('Epoch')
    ax2.set_xlabel('Epoch')
    ax1.set_ylabel('Rician Loss')
    ax2.set_ylabel('Rician Loss')
    plt.tight_layout()
    plt.show();

################################ INDIVIDUAL OUTPUT PLOTS ################################


def plot_error_plots(outputs, targets, title_str, one_S0=True):
    '''
    Purpose: plot error plots

    Inputs:
        outputs (torch.tensor): all outputs of network
        targets (torch.tensor): all targets of network
        title_str (string): string to set title
        one_S0 (boolean): whether only one S_0 value is in the GT data
    '''

    fig, ((ax1, ax2, ax3), (ax4, ax5, ax6)) = plt.subplots(2,3, figsize=(12,8))

    plt.suptitle(title_str)

    errors = (outputs - targets)
    #abs_errors = np.absolute(errors)
    std = np.std(errors, axis=0, ddof=1)

    # plot histogram of errors on S0
    ax1.hist(errors[:,0], density=False, bins=50, edgecolor='black', color='white', label=r'$\sigma$ = '+str(round(std[0],4)))
    ax1.set_xlabel('$S_0$ error')
    ax1.set_ylabel('Frequency')
    #ax1.set_xlim(-1,1)
    ax1.legend()

    # plot histogram of errors on PDFF
    ax2.hist(errors[:,1], density=False, bins=50, edgecolor='black', color='white', label=r'$\sigma$ = '+str(round(std[1],4)))
    ax2.set_xlabel('PDFF error')
    ax2.set_ylabel('Frequency')
    #ax1.set_xlim(-1,1)
    ax2.legend()

    # plot histogram of errors on R2star
    ax3.hist(errors[:,2], density=False, bins=50, edgecolor='black', color='white', label=r'$\sigma$ = '+str(round(std[2],4)))
    ax3.set_xlabel('$R_2^*$ error [ms$^{-1}$]')
    ax3.set_ylabel('Frequency')
    ax3.legend()
    ax3.ticklabel_format(axis='x', style='sci', scilimits=(0,0))


    # plot error on S0 against GT S0
    ax4.scatter(targets[:,0], outputs[:,0], c='k', s=0.005)
    ax4.set_ylabel(r'$\widehat{S_0}$')
    ax4.set_xlabel('$S_0$')
    if one_S0 == False:
        plot_min = np.min(np.concatenate((targets[:,1], outputs[:,1], np.array([0]))))
        plot_max = np.max(np.concatenate((targets[:,1], outputs[:,1], np.array([1]))))
        ax4.set_xlim([plot_min, plot_max])
        ax4.set_ylim([plot_min, plot_max])
        ax4.plot(np.linspace(-10,10,1000),np.linspace(-10,10,1000), 'r')


    # plot error on PDFF against GT PDFF
    ax5.scatter(targets[:,1], outputs[:,1], c='k', s=0.005)
    ax5.set_ylabel(r'$\widehat{PDFF}$')
    ax5.set_xlabel('PDFF')
    plot_min = np.min(np.concatenate((targets[:,1], outputs[:,1], np.array([0]))))
    plot_max = np.max(np.concatenate((targets[:,1], outputs[:,1], np.array([1]))))
    ax5.set_xlim([plot_min, plot_max])
    ax5.set_ylim([plot_min, plot_max])
    ax5.plot(np.linspace(-10,10,1000),np.linspace(-10,10,1000), 'r')

    # plot error on R2star against GT R2star
    ax6.scatter(targets[:,2], outputs[:,2], c='k', s=0.005)
    ax6.set_ylabel(r'$\widehat{R_2^*}$ [ms$^{-1}$]')
    ax6.set_xlabel(r'$R_2^*$ [ms$^{-1}$]')
    plot_min = np.min(np.concatenate((targets[:,2], outputs[:,2], np.array([0]))))
    plot_max = np.max(np.concatenate((targets[:,2], outputs[:,2], np.array([0.5]))))
    ax6.set_xlim([plot_min, plot_max])
    ax6.set_ylim([plot_min, plot_max])
    ax6.plot(np.linspace(-10,10,1000),np.linspace(-10,10,1000), 'r')

    plt.tight_layout()
    plt.show();


################################ GRID PLOTS ################################


def forceAspect(ax,aspect=1):
    '''
    To set box aspect in plots
    '''
    im = ax.get_images()
    extent =  im[0].get_extent()
    ax.set_aspect(abs((extent[1]-extent[0])/(extent[3]-extent[2]))/aspect)



def PDFF_plots(outputs, targets, title_str):
        '''
        Plot PDFF output, error and SD from grid data

        Input(s):
            outputs: outputs of method being evaluated
            targets: GT parameter values
            title_str (string): title of plot
            v_output (list): min and max value for colorbar of output plot
            v_error (list): min and max value for colorbar of error plot
            v_SD (list): min and max value for colorbar of SD plot
        '''

        # calculate error
        errors = (outputs - targets)

        # get x-values, y-values for plot
        x = targets[:,2] # R2*
        y = targets[:,1] # PDFF

        # get limits for colorbars
        v_output = v_pdff_plots['output']
        v_error = v_pdff_plots['error']
        v_SD = v_pdff_plots['SD']


        _, ((ax1), (ax2), (ax3)) = plt.subplots(3,1, figsize=(4,9))
        ax1.set_title(title_str, size=15)


        # plot mean PDFF output values in given grid area
        ret = binned_statistic_2d(x, y, outputs[:,1], 'mean', bins=[binx, biny])
        cs = ax1.imshow(ret.statistic.T, origin='lower', extent=[np.min(binx), np.max(binx), np.min(biny), np.max(biny)],
                        vmin=v_output[0], vmax=v_output[1], cmap=parula, interpolation='none')
        cbar = plt.colorbar(cs, ax=ax1)
        cbar.set_label('PDFF values', size=12)


        # plot mean PDFF error in given grid area
        ret = binned_statistic_2d(x, y, errors[:,1], 'mean', bins=[binx, biny])
        cs = ax2.imshow(ret.statistic.T, origin='lower', extent=[np.min(binx), np.max(binx), np.min(biny), np.max(biny)],
                        vmin=v_error[0], vmax=v_error[1], cmap=parula, interpolation='none')
        cbar = plt.colorbar(cs, ax=ax2)
        cbar.set_label(r'PDFF error', size=12)


        # plot PDFF SD in given grid area
        ret = binned_statistic_2d(x, y, outputs[:,1], 'std', bins=[binx, biny])
        # correct SD to get unbiased estimate
        ret_stat = (ret.statistic ** 2)  # get variance
        number_of_points = binned_statistic_2d(x, y, outputs[:,1], 'count', bins=[binx, biny]).statistic # get number of points in grid area
        ret_stat = ret_stat * number_of_points / (number_of_points-1) # divide by (N-1) instead of N
        ret_stat = np.sqrt(ret_stat) # get SD
        cs = ax3.imshow(ret_stat.T, origin='lower', extent=[np.min(binx), np.max(binx), np.min(biny), np.max(biny)],
                        vmin=v_SD[0], vmax=v_SD[1], cmap=parula, interpolation='none')
        cbar = plt.colorbar(cs, ax=ax3)
        cbar.set_label('PDFF SD', size=12)


        # set common labels
        for ax in [ax1, ax2, ax3]:
            ax.set_xlabel(r'$R_2^*$ [ms$^{-1}$]')
            ax.set_ylabel('PDFF')
            ax.set_yticks(np.arange(0,1.0001,0.1))
            ax.set_xticks(np.arange(0,0.5001,0.1))
            ax.invert_yaxis()
            forceAspect(ax,aspect=1)

        plt.tight_layout()
        plt.show();


def R2star_plots(outputs, targets, title_str):
        '''
        Plot R2* output, error and SD from grid data

        Input(s):
            outputs: NN outputs
            targets: GT parameter values
            title_str (string): title of plot
            v_output (list): min and max value for colorbar of output plot
            v_error (list): min and max value for colorbar of error plot
            v_SD (list): min and max value for colorbar of SD plot
        '''

        # calculate error
        errors = (outputs - targets)

        # get x-values, y-values for plot
        x = targets[:,2] # R2*
        y = targets[:,1] # PDFF

        # get limits for colorbars
        v_output = v_r2star_plots['output']
        v_error = v_r2star_plots['error']
        v_SD = v_r2star_plots['SD']


        _, ((ax1), (ax2), (ax3)) = plt.subplots(3,1, figsize=(4,9))
        ax1.set_title(title_str, size=15)
        

        # plot mean R2* output values in given grid area
        ret = binned_statistic_2d(x, y, outputs[:,2], 'mean', bins=[binx, biny])
        cs = ax1.imshow(ret.statistic.T, origin='lower', extent=[np.min(binx), np.max(binx), np.min(biny), np.max(biny)],
                        vmin=v_output[0], vmax=v_output[1], cmap=parula, interpolation='none')
        cbar = plt.colorbar(cs, ax=ax1)
        cbar.set_label(r'$R_2^*$ values [ms$^{-1}$]', size=12)


        # plot mean R2* error in given grid area
        ret = binned_statistic_2d(x, y, errors[:,2], 'mean', bins=[binx, biny])
        cs = ax2.imshow(ret.statistic.T, origin='lower', extent=[np.min(binx), np.max(binx), np.min(biny), np.max(biny)],
                        vmin=v_error[0], vmax=v_error[1], cmap=parula, interpolation='none')
        cbar = plt.colorbar(cs, ax=ax2)
        cbar.set_label(r'$R_2^*$ error [ms$^{-1}$]', size=12)


        # get number of points in grid area
        number_of_points = binned_statistic_2d(x, y, outputs[:,2], 'count', bins=[binx, biny]).statistic # get number of points in grid area

        # plot R2* SD in given grid area
        ret = binned_statistic_2d(x, y, outputs[:,2], 'std', bins=[binx, biny])
        # correct SD to get unbiased estimate
        ret_stat = (ret.statistic ** 2) # get variance
        number_of_points = binned_statistic_2d(x, y, outputs[:,2], 'count', bins=[binx, biny]).statistic # get number of points in grid area
        ret_stat = ret_stat * number_of_points / (number_of_points-1) # divide by (N-1) instead of N
        ret_stat = np.sqrt(ret_stat) # get SD
        cs = ax3.imshow(ret_stat.T, origin='lower', extent=[np.min(binx), np.max(binx), np.min(biny), np.max(biny)],
                        vmin=v_SD[0], vmax=v_SD[1], cmap=parula, interpolation='none')
        cbar = plt.colorbar(cs, ax=ax3)
        cbar.set_label(r'$R_2^*$ SD [ms$^{-1}$]', size=12)


        # set common labels
        for ax in [ax1, ax2, ax3]:
            ax.set_xlabel(r'$R_2^*$ [ms$^{-1}$]')
            ax.set_ylabel('PDFF')
            ax.set_yticks(np.arange(0,1.0001,0.1))
            ax.set_xticks(np.arange(0,0.5001,0.1))
            ax.invert_yaxis()
            forceAspect(ax,aspect=1)

        plt.tight_layout()
        plt.show();



################################ IMAGE PLOTS ################################


def visualise_image_fit(im_output, title_str, plot_horizontal=True):
    '''
    Visualise image data fit

    Input(s):
        im_output (np.array of shape (:,:,3) ): S0, PDFF and R2* predictions
        title_str (string): string to set title
    '''

    if plot_horizontal==True:
        _, axs = plt.subplots(1, 3, figsize=(16,4))
        axs[0].set_ylabel(title_str+'\n', size=20)

    else:
        _, axs = plt.subplots(3, 1, figsize=(8,10))
        axs[0].set_title(title_str, size=20)


    # set colormaps and bad colors
    cmap_parula = parula
    parula.set_bad(color='white')
    cmap_gray = mpl.colormaps.get_cmap('gray')
    cmap_gray.set_bad(color='red')

    # PDFF plot
    im = axs[0].imshow(im_output[:,:,1], cmap=cmap_parula, vmin=0, vmax=1, interpolation='none')
    cbar = plt.colorbar(im, ax=axs[0])
    cbar.set_label('PDFF', size=15)

    # R2* plot
    im = axs[1].imshow(im_output[:,:,2], cmap=cmap_gray, vmin=0, vmax=200/1000, interpolation='none')
    cbar = plt.colorbar(im, ax=axs[1])
    cbar.set_label(r'$R_2^*$ [ms$^{-1}$]', size=15)

    # S0 plot
    im = axs[2].imshow(im_output[:,:,0], cmap=cmap_gray, vmin=0, vmax=2500, interpolation='none')
    cbar = plt.colorbar(im, ax=axs[2])
    cbar.set_label(r'$S_0$ [au]', size=15)

    # remove all ticks
    for ax in axs:
        ax.tick_params(left=False, right=False, bottom=False, top=False,
                    labelleft= False, labelright= False, labelbottom=False, labeltop=False)

    plt.tight_layout()
    plt.show();



def visualise_image_diff(im_output, im_target, title_str, plot_horizontal=True):
    '''
    Visualise difference between two image fits

    Input(s):
        im_output (np.array of shape (:,:,3) ): S0, PDFF and R2* predictions
        im_target (np.array of shape (:,:,3) ): S0, PDFF and R2* targets
        title_str (string): string to set title
    '''

    im_diff = im_output - im_target


    if plot_horizontal==True:
        _, axs = plt.subplots(1, 3, figsize=(16,4))
        axs[0].set_ylabel(title_str+'\n', size=20)

    else:
        _, axs = plt.subplots(3, 1, figsize=(8,10))
        axs[0].set_title(title_str, size=20)


    # set colormaps and bad colors
    cmap = mpl.colormaps.get_cmap('seismic')
    cmap.set_bad(color='black')

    # PDFF plot
    im = axs[0].imshow(im_diff[:,:,1], cmap=cmap, vmin=-1, vmax=1)
    cbar = plt.colorbar(im, ax=axs[0])
    cbar.set_label(r'PDFF error', size=15)

    # R2* plot
    im = axs[1].imshow(im_diff[:,:,2], cmap=cmap, vmin=-0.2, vmax=0.2)
    cbar = plt.colorbar(im, ax=axs[1])
    cbar.set_label(r'$R_2^*$ error [ms$^{-1}$]', size=15)

    # S0 plot
    im = axs[2].imshow(im_diff[:,:,0], cmap=cmap, vmin=-500, vmax=500)
    cbar = plt.colorbar(im, ax=axs[2])
    cbar.set_label(r'$S_0$ error [au]', size=15)

    # remove all ticks
    for ax in axs:
        ax.tick_params(left=False, right=False, bottom=False, top=False,
                    labelleft= False, labelright= False, labelbottom=False, labeltop=False)

    plt.tight_layout()
    plt.show();



def plot_in_vivo_data(slice_data, echo_times):
    '''
    Plot in vivo signal data at different echo times
    
    Inputs:
        slice_data (np.array): data from a single slice of image
        echo_times (np.array): echo-times (ms)
    
    '''

    # Set up figure and image grid
    fig = plt.figure(figsize=(10, 25))

    grid = ImageGrid(fig, 111,          # as in plt.subplot(111)
                    nrows_ncols=(2,3),
                    axes_pad=0.3,
                    share_all=True,
                    cbar_location='right',
                    cbar_mode='single',
                    cbar_size='7%',
                    cbar_pad=0.15,
                    )

    # loop over grid and echo times
    for i, (ax,u) in enumerate(zip(grid,['\u2081','\u2082','\u2083','\u2084','\u2085','\u2086'])):
        # set maximal intensity across the echo-time dimension
        im = ax.imshow(slice_data[:,:,i], cmap='gray', vmin=0, vmax=np.nanmax(slice_data),interpolation='none')
        ax.set_title('TE'+u+' = '+str(echo_times[i])+' ms', fontsize=15)
        # add cbar at last iteration
        if i == (len(echo_times - 1)):
            cbar = ax.cax.colorbar(im)
            cbar.set_label('Magnitude [au]', fontsize=15)

    plt.show();