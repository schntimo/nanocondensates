import pandas as pd
import numpy as np

from scipy.stats import spearmanr
import matplotlib.pyplot as plt



# %% Inputs


sequences_A_file = './chain_A_variants.txt'
sequences_B_file ='./chain_B_variants.txt'

data_A_file = './seq_A_results.pkl'
data_B_file = './seq_B_results.pkl'

scaling_A_file = './scaling_exp_A.pkl'
scaling_B_file = './scaling_exp_B.pkl'

cm_A_file = './cm_metrics_A.pkl'
cm_B_file = './cm_metrics_B.pkl'

figsize_SI = (4,3.5)
fontsize_title = 11

# %% Code, remark: all errors correspond to standard deviation

data_A = pd.read_pickle(data_A_file)
data_B = pd.read_pickle(data_B_file)

# scaling exponent A
scaling_A = pd.read_pickle(scaling_A_file)
corr_scaling_A = spearmanr(scaling_A['nu_mean'], data_A['gamma'])[0]

plt.figure(figsize=figsize_SI)
plt.xlabel(r'$\nu$ [-]')
plt.ylabel('$\gamma$  [mN/m]')
plt.errorbar(scaling_A['nu_mean'], data_A['gamma'], xerr=scaling_A['nu_sd'], yerr=data_A['gamma_err'], marker='o', markerfacecolor='r',
             markeredgecolor='k', linestyle='none', ecolor='k', elinewidth=1.5, capsize=2)
plt.title(f'Spearman correlation = {corr_scaling_A:.2f}', fontsize=fontsize_title)
plt.savefig('corr_scaling_A.png', dpi =300, transparent=True, bbox_inches='tight')
plt.show()


# scaling exponent B
scaling_B = pd.read_pickle(scaling_B_file)
corr_scaling_B = spearmanr(scaling_B['nu_mean'], data_B['gamma'])[0]

plt.figure(figsize=figsize_SI)
plt.xlabel(r'$\nu$ [-]')
plt.ylabel('$\gamma$  [mN/m]')
plt.errorbar(scaling_B['nu_mean'], data_B['gamma'], xerr=scaling_B['nu_sd'], yerr=data_B['gamma_err'], marker='o', markerfacecolor='b',
             markeredgecolor='k', linestyle='none', ecolor='k', elinewidth=1.5, capsize=2)
plt.title(f'Spearman correlation = {corr_scaling_B:.2f}', fontsize=fontsize_title)
plt.savefig('corr_scaling_B.png', dpi=300, transparent=True, bbox_inches='tight')
plt.show()


# cm mean A
cm_A = pd.read_pickle(cm_A_file)
corr_cm_mean_A = spearmanr(cm_A['cm_mean_mean'], data_A['gamma'])[0]

plt.figure(figsize=figsize_SI)
plt.xlabel(r'$\langle P_{\text{contact}} \rangle$ [-]')
plt.ylabel('$\gamma$  [mN/m]')
plt.errorbar(cm_A['cm_mean_mean'], data_A['gamma'], xerr=cm_A['cm_mean_sd'], yerr=data_A['gamma_err'], marker='o', markerfacecolor='r',
             markeredgecolor='k', linestyle='none', ecolor='k', elinewidth=1.5, capsize=2)
plt.title(f'Spearman correlation = {corr_scaling_A:.2f}', fontsize=fontsize_title)
plt.savefig('corr_cm_mean_A.png', dpi =300, transparent=True, bbox_inches='tight')
plt.show()

# cm mean B
cm_B = pd.read_pickle(cm_B_file)
corr_cm_mean_B = spearmanr(cm_B['cm_mean_mean'], data_B['gamma'])[0]

plt.figure(figsize=figsize_SI)
plt.xlabel(r'$\langle P_{\text{contact}} \rangle$ [-]')
plt.ylabel('$\gamma$  [mN/m]')
plt.errorbar(cm_B['cm_mean_mean'], data_B['gamma'], xerr=cm_B['cm_mean_sd'], yerr=data_B['gamma_err'], marker='o', markerfacecolor='b',
             markeredgecolor='k', linestyle='none', ecolor='k', elinewidth=1.5, capsize=2)
plt.title(f'Spearman correlation = {corr_scaling_B:.2f}', fontsize=fontsize_title)
plt.savefig('corr_cm_mean_B.png', dpi =300, transparent=True, bbox_inches='tight')
plt.show()

# cm var A
corr_cm_var_A = spearmanr(cm_A['cm_var_mean'], data_A['gamma'])[0]

plt.figure(figsize=figsize_SI)
plt.xlabel(r'Var$\left[ P_{\text{contact}} \right]$ [-]')
plt.ylabel('$\gamma$  [mN/m]')
plt.errorbar(cm_A['cm_var_mean'], data_A['gamma'], xerr=cm_A['cm_var_sd'], yerr=data_A['gamma_err'], marker='o', markerfacecolor='r',
             markeredgecolor='k', linestyle='none', ecolor='k', elinewidth=1.5, capsize=2)
plt.title(f'Spearman correlation = {corr_scaling_A:.2f}', fontsize=fontsize_title)
plt.savefig('corr_cm_var_A.png', dpi =300, transparent=True, bbox_inches='tight')
plt.show()

# cm var B
corr_cm_var_B = spearmanr(cm_B['cm_var_mean'], data_B['gamma'])[0]

plt.figure(figsize=figsize_SI)
plt.xlabel(r'Var$\left[ P_{\text{contact}} \right]$ [-]')
plt.ylabel('$\gamma$  [mN/m]')
plt.errorbar(cm_B['cm_var_mean'], data_B['gamma'], xerr=cm_B['cm_var_sd'], yerr=data_B['gamma_err'], marker='o', markerfacecolor='b',
             markeredgecolor='k', linestyle='none', ecolor='k', elinewidth=1.5, capsize=2)
plt.title(f'Spearman correlation = {corr_scaling_B:.2f}', fontsize=fontsize_title)
plt.savefig('corr_cm_var_B.png', dpi =300, transparent=True, bbox_inches='tight')
plt.show()

