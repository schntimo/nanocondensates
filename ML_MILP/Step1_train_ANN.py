# %%
from pep_des.preprocessing import PhaseSeparationLoader
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.metrics import mean_squared_error, r2_score
from pep_des.model import Net, train_model, train_classifier
import torch
import matplotlib.pyplot as plt
from pep_des.utils import *

torch.set_default_dtype(torch.float32)
p1 = ".\\pep_des\\data\\Initial_sequences_PS_only_results.csv"
p2 = ".\\pep_des\\data\\example_data.csv"
dl = PhaseSeparationLoader(path_results=[p1,p2], delimiter=";")
x, y = dl.get_data()

X_train, X_holdout, y_train, y_holdout = train_test_split(x, y, test_size = 0.1,random_state=1)
scaler_x = MinMaxScaler((-1,1)).fit(X_train)
X_train_scaled = scaler_x.transform(X_train)
X_holdout_scaled = scaler_x.transform(X_holdout)
scaler_y = MinMaxScaler((-1,1)).fit(y_train)
y_train_scaled = scaler_y.transform(y_train)
y_holdout_scaled = scaler_y.transform(y_holdout)
X_train_scaled_small, X_test, y_train_small, y_test = train_test_split(X_train_scaled, y_train_scaled, test_size = 0.1,random_state=1)


# %% - get classifier data

xc, yc= dl.get_data(classifier=True)
Xc_train, Xc_holdout, yc_train, yc_holdout = train_test_split(xc, yc, test_size = 0.2,random_state=1)
Xc_train_scaled = scaler_x.transform(Xc_train)
Xc_holdout_scaled = scaler_x.transform(Xc_holdout)
Xc_train_scaled_small, Xc_test, yc_train_small, yc_test = train_test_split(Xc_train_scaled, yc_train, test_size = 0.2,random_state=1)

# %% Classifier hyperparameter testing

n_layer_1_grid = [10]
n_layer_2_grid = [5]
learnr_grid = [1e-4, 1e-3]
weight_dec_grid = [1e-2]

for n_layer_1_value in n_layer_1_grid:
    for n_layer_2_value in n_layer_2_grid:
        for learnr_value in learnr_grid:
            for weight_dec_value in weight_dec_grid:
                torch.manual_seed(123)
                model = Net(len(Xc_train[0]),n_layer_1_value,n_layer_2_value,1)
                optimizer = torch.optim.Adam(model.parameters(), lr=learnr_value, weight_decay=weight_dec_value)
                classifier,hist_train,hist_val = train_classifier(Xc_train_scaled_small,yc_train_small,model, epochs=10000, optimizer=optimizer, verbose=True)

                plt.figure()
                plt.plot(hist_train, label='training_loss')
                plt.plot(hist_val, label='validation_loss')
                plt.xlabel('epoch #')
                plt.title(f'n1: {n_layer_1_value} n2: {n_layer_2_value} lr: {learnr_value} wd: {weight_dec_value}')
                plt.show()

                with torch.no_grad():
                    preds1 = classifier(torch.tensor(Xc_holdout_scaled, dtype=torch.float32)).detach().ravel()
                    preds2 = classifier(torch.tensor(Xc_train_scaled_small, dtype=torch.float32)).detach().ravel()

                preds1 = [0 if i < 0 else 1 for i in preds1]
                preds2 = [0 if i < 0 else 1 for i in preds2]

                import matplotlib
                matplotlib.rcParams['image.cmap'] = 'inferno'
                matplotlib.rcParams.update({'font.size': 13})

                from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
                cm = confusion_matrix(yc_holdout.ravel(), preds1)
                ConfusionMatrixDisplay(cm).plot(cmap="inferno", colorbar=False)
                plt.tight_layout()
                plt.title(f'n1: {n_layer_1_value} n2: {n_layer_2_value} lr: {learnr_value} wd: {weight_dec_value}')
                plt.show()       


# %% Classifier production model

torch.manual_seed(1)
model = Net(len(Xc_train[0]),10,5,1)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-2)  
classifier,hist_train,hist_val = train_classifier(scaler_x.transform(xc),yc,model, epochs=10000, optimizer=optimizer, verbose=True)

# %%

from torch.nn.utils import prune
parameters_to_prune = ((classifier.f1, "bias"), (classifier.f1, "weight"),(classifier.f2, "weight"), (classifier.f2, "bias"),(classifier.input, "weight"), (classifier.input, "bias"))
prune.global_unstructured(
    parameters_to_prune, pruning_method=ThresholdPruning, threshold=0.001
)
print(sum(torch.nn.utils.parameters_to_vector(classifier.buffers()) == 0))

# %% Regressor hyperpar testing

lr_test = 1e-3
wd_test = 2e-3

torch.manual_seed(111)
model = Net(len(X_train[0]),30,30,2)
optimizer = torch.optim.Adam(model.parameters(), lr=lr_test, weight_decay=wd_test)  
mod_trained,hist_train,hist_val = train_model(X_train_scaled,y_train_scaled,model, epochs=10000, optimizer=optimizer, seq_model=True, verbose=True, loss=torch.nn.SmoothL1Loss())

plt.figure()
plt.plot(hist_train, label='training_loss')
plt.plot(hist_val, label='validation_loss')
plt.xlabel('epoch #')
plt.show()


fig, axes = plt.subplots(1, 2, figsize=(10, 5))

with torch.no_grad():
    preds1 = model(torch.tensor(X_holdout_scaled, dtype=torch.float32)).detach()
    preds2 = model(torch.tensor(X_train_scaled, dtype=torch.float32)).detach()

main_title = f"Observed vs Predicted lr={lr_test} wd={wd_test}"
sub_titles = [f"RMSE: {round(mean_squared_error(preds1[:, i], y_holdout_scaled[:, i]), 3)}, R2: {round(r2_score(y_holdout_scaled[:, i], preds1[:, i]), 3)}" for i in range(2)]

fig.suptitle(main_title, fontsize=14)

for i, ax in enumerate(axes):
    ax.scatter(y_holdout_scaled[:, i], preds1[:, i], label="Test Set")
    ax.scatter(y_train_scaled[:, i], preds2[:, i], alpha=0.2, label="Train Set")
    ax.set_xlabel("Observed")
    ax.set_ylabel("Predicted")
    min_val = min(ax.get_xlim()[0], ax.get_ylim()[0])
    max_val = max(ax.get_xlim()[1], ax.get_ylim()[1])
    ax.set_xlim(min_val, max_val)
    ax.set_ylim(min_val, max_val)
    ax.set_xticks(range(int(min_val), int(max_val) + 1,2))
    ax.set_yticks(range(int(min_val), int(max_val) + 1,2))
    ax.axline((1, 1), slope=1, color="black")
    ax.set_title(sub_titles[i], fontsize=10)
    ax.legend()
    #ax.vlines(y_val[:,i], -2,2)

plt.tight_layout(rect=[0, 0.03, 1, 0.95])  # Adjust the layout to accommodate the main title
# plt.savefig("./regressor_performance.png", dpi=300)
plt.show()

# %% Regressor production model

torch.manual_seed(1)
model = Net(len(X_train[0]),30,30,2)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=2e-3)
mod_trained,hist_train,hist_val = train_model(scaler_x.transform(x),scaler_y.transform(y),model, epochs=10000, optimizer=optimizer, seq_model=True, verbose=True, loss=torch.nn.SmoothL1Loss())

# %%

from torch.nn.utils import prune
parameters_to_prune = ((mod_trained.f1, "bias"), (mod_trained.f1, "weight"),(mod_trained.f2, "weight"), (mod_trained.f2, "bias"),(mod_trained.input, "weight"), (mod_trained.input, "bias"))
prune.global_unstructured(
    parameters_to_prune, pruning_method=ThresholdPruning, threshold=0.001
)
print(sum(torch.nn.utils.parameters_to_vector(mod_trained.buffers()) == 0))

# %%

export_model_phase_sep(classifier,mod_trained, scaler_x, scaler_y,dl, path="./trained_models/example_trained_model.pkl")



