import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# %% Block

sim_results = './cdil_cden_Pep_1.csv'

df = pd.read_csv(sim_results, sep=';')
df_PS = df[(df['PS_yes_no'] > 0) & (df['flag'] < 0.5)]
df_no_PS = df[(df['PS_yes_no'] < 1) & (df['flag'] < 0.5)]

y_values = np.sort(df.loc[df['flag'] < 0.5, 'Ionic strenght'].dropna().unique())

plt.figure(figsize=(5, 4))

df_PS_sorted = df_PS.sort_values('Ionic strenght')

plt.fill_betweenx(
    df_PS_sorted['Ionic strenght'],
    df_PS_sorted['c_dil (mean)'],
    df_PS_sorted['c_dense (mean)'],
    color='c', alpha=0.2, linewidth=0,
)

plt.errorbar(
    df_PS['c_dil (mean)'], df_PS['Ionic strenght'],
    xerr=df_PS['c_dil (std)'], fmt='o', capsize=5,
    linestyle='None', markersize=8, ecolor='black',
    capthick=2, markerfacecolor='c', markeredgecolor='k'
)

plt.errorbar(
    df_PS['c_dense (mean)'], df_PS['Ionic strenght'],
    xerr=df_PS['c_dense (std)'], fmt='o', capsize=5,
    linestyle='None', markersize=8, ecolor='black',
    capthick=2, markerfacecolor='c', markeredgecolor='k'
)

pos_x = [0.53, 0.72]
for idx, IS in enumerate(df_no_PS['Ionic strenght'].dropna().unique()):
    plt.axhline(IS, color='black', linestyle=':', linewidth=1)
    plt.text(
        pos_x[idx], IS, 'No PS',
        ha='center', va='center',
        bbox=dict(facecolor='white', edgecolor='none', alpha=0.9, pad=2)
    )

plt.xlabel(r'$c$  [g/mL]')
plt.ylabel(r'Ionic strength [mM]')

plt.xlim([-0.1, 1.4])
plt.ylim(-50, y_values.max() * 1.0)

# plt.yscale('log')
plt.yticks(y_values, [f'{y:g}' for y in y_values])

plt.savefig('Phase_diagram_block.png', dpi=400, transparent=True)
plt.show()


# %% Scrambled

sim_results = './cdil_cden_Scrambled.csv'

df = pd.read_csv(sim_results, sep=';')
df_PS = df[(df['PS_yes_no'] > 0) & (df['flag'] < 0.5)]
df_no_PS = df[(df['PS_yes_no'] < 1) & (df['flag'] < 0.5)]

y_values = np.sort(df.loc[df['flag'] < 0.5, 'Ionic strenght'].dropna().unique())

plt.figure(figsize=(5, 4))

df_PS_sorted = df_PS.sort_values('Ionic strenght')

plt.fill_betweenx(
    df_PS_sorted['Ionic strenght'],
    df_PS_sorted['c_dil (mean)'],
    df_PS_sorted['c_dense (mean)'],
    color='c', alpha=0.2, linewidth=0,
)

plt.errorbar(
    df_PS['c_dil (mean)'], df_PS['Ionic strenght'],
    xerr=df_PS['c_dil (std)'], fmt='o', capsize=5,
    linestyle='None', markersize=8, ecolor='black',
    capthick=2, markerfacecolor='c', markeredgecolor='k'
)

plt.errorbar(
    df_PS['c_dense (mean)'], df_PS['Ionic strenght'],
    xerr=df_PS['c_dense (std)'], fmt='o', capsize=5,
    linestyle='None', markersize=8, ecolor='black',
    capthick=2, markerfacecolor='c', markeredgecolor='k'
)

pos_x = [0.53, 0.72]
for idx, IS in enumerate(df_no_PS['Ionic strenght'].dropna().unique()):
    plt.axhline(IS, color='black', linestyle=':', linewidth=1)
    plt.text(
        pos_x[idx], IS, 'No PS',
        ha='center', va='center',
        bbox=dict(facecolor='white', edgecolor='none', alpha=0.9, pad=2)
    )

plt.xlabel(r'$c$  [g/mL]')
plt.ylabel(r'Ionic strength [mM]')

plt.xlim([-0.1, 1.4])
plt.ylim(-50, y_values.max() * 1.0)

# plt.yscale('log')
plt.yticks(y_values, [f'{y:g}' for y in y_values])

plt.savefig('Phase_diagram_pep_1.png', dpi=400, transparent=True)
plt.show()

