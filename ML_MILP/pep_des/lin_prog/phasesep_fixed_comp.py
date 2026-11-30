"""
Author: Marco Bühler / Timo Schneider

-Fixed sequence composition (specify below)

"""

import tempfile
import torch, torch.onnx
import numpy as np
import pyomo.environ as pe
from omlt import OmltBlock
from omlt.neuralnet import ReluBigMFormulation
from omlt.io.onnx import write_onnx_model_with_bounds, load_onnx_neural_network_with_bounds
from pep_des.utils import get_seq_from_pyo, amino_params
from .utils import create_features
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from pep_des.preprocessing import extract_linear_features


class PyomoPhaseSep:
    def __init__(self, n_threads: int, pep_length: int = 30, n_steps: int = 10) -> None:
        self.n_threads = n_threads
        self.pep_length = pep_length
        self.n_steps = n_steps

    def create_new_NN_formulation(self, mod_dict: dict = None) -> None:
        """Takes the pickled trained model object and extracts the formulation"""
        scaler_X = mod_dict["scalers"][0]
        scaler_y = mod_dict["scalers"][1]
        self.inp_shape = scaler_X.n_features_in_
        self.classifier = mod_dict["model"][0]
        self.model = mod_dict["model"][1]
        x_dummy = torch.tensor(mod_dict["bounds"][0], dtype=torch.float32).reshape(1, -1)
        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
            torch.onnx.export(
                mod_dict["model"][0],
                x_dummy,
                f,
                input_names=["input"],
                output_names=["output"],
                dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
            )
            input_bounds = {}
            for i in range(self.inp_shape):
                input_bounds[(i)] = (
                    mod_dict["bounds"][0][i],
                    mod_dict["bounds"][1][i],
                )
            write_onnx_model_with_bounds(f.name, None, input_bounds)
            network_definition = load_onnx_neural_network_with_bounds(f.name)
        self.formulation_classifier = ReluBigMFormulation(network_definition)

        x_dummy = torch.tensor(mod_dict["bounds"][0], dtype=torch.float32).reshape(1, -1)
        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
            torch.onnx.export(
                mod_dict["model"][1],
                x_dummy,
                f,
                input_names=["input"],
                output_names=["output"],
                dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
            )
            input_bounds = {}
            for i in range(self.inp_shape):
                input_bounds[(i)] = (
                    mod_dict["bounds"][0][i],
                    mod_dict["bounds"][1][i],
                )
            write_onnx_model_with_bounds(f.name, None, input_bounds)
            network_definition = load_onnx_neural_network_with_bounds(f.name)
        self.formulation_model = ReluBigMFormulation(network_definition)
        self.scaler = {"x": scaler_X, "y": scaler_y}

    def get_bounds(self) -> list:
        self._init_pyomo()
        self.m.Obj.deactivate()
        self.m.C_e.deactivate()
        self.m.O_f1 = pe.Objective(
            expr=self.m.predictor.outputs[0],
            sense=pe.maximize,   
        )
        self.m.O_f2 = pe.Objective(expr=self.m.predictor.outputs[1], sense=pe.maximize) #changed to maximize

        # Bound 1
        self.m.O_f1.activate()
        self.m.O_f2.deactivate()
        f2_values = []
        self.solver.solve(self.m, tee=True)
        assert self._check_prediction() == 0, "Bound Prediction is Wrong"

        f2_values.append(pe.value(self.m.predictor.outputs[1]))

        # Bound 2
        self.m.O_f1.deactivate()
        self.m.O_f2.activate()
        self.solver.solve(self.m, tee=True)
        assert self._check_prediction() == 0, "Bound Prediction is Wrong"

        f2_values.append(pe.value(self.m.predictor.outputs[1]))

        steps = np.linspace(min(f2_values), max(f2_values), self.n_steps)
        print(steps)

        self.m.O_f1.deactivate()
        self.m.O_f2.deactivate()
        return steps

    def exploit_pyomo(self, bound: float) -> tuple[str, float, float, float]:
        try:
            self.m.Obj.activate()
            self.m.C_e.activate()
        except:
            self.m.eps = pe.Param(mutable=True, within=pe.Reals)
            self.m.C_e = pe.Constraint(expr=self.m.predictor.outputs[1] >= self.m.eps) #eps constraint adapted
            self.m.Obj = pe.Objective(expr=self.m.predictor.outputs[0], sense=pe.maximize)
        self.m.eps = bound
        self.solver.options["MIPFocus"] = 2
        y_unscaled, seq, _ = self._solve_and_check(warmstart=True)
        return seq, y_unscaled[0], y_unscaled[1], y_unscaled[2]

    def explore_pyomo(self, positions: list[int]) -> tuple[str, float, float, float]:
        self._init_pyomo()
        self.m.Obj.deactivate()
        self.m.C_e.deactivate()

        # Get a random amino acid for the positions
        amino_acids = np.random.choice(20, len(positions), replace=True).tolist()
        self.m.amino_constr_list = pe.ConstraintList()
        for i, pos in enumerate(positions):
            self.m.amino_constr_list.add(self.m.ohe[pos, amino_acids[i]] == 1)
        self.solver.options["Cuts"] = 2

        """Add the objective"""
        weight = np.random.rand(1)
        self.m.Obj = pe.Objective(
            expr=-1 * weight * self.m.predictor.outputs[0] + (1 - weight) * self.m.predictor.outputs[1],
            sense=pe.minimize,
        )
        y_unscaled, seq, _ = self._solve_and_check(warmstart=False)
        return (seq, y_unscaled[0], y_unscaled[1], y_unscaled[2])

    def _create_pyo_model(self) -> pe.ConcreteModel:
        # Initialize a pyomo env
        m = pe.ConcreteModel()

        # Build the Neural Networks
        m.classifier = OmltBlock()
        m.predictor = OmltBlock()
        m.classifier.build_formulation(self.formulation_classifier)
        m.predictor.build_formulation(self.formulation_model)

        # Create the Range sets needed, in pyomo the last int is INCLUSIVE 
        m.amino_acids = pe.RangeSet(0, 19)
        m.position = pe.RangeSet(0, self.pep_length - 1)

        # The OHE matrix with the binary variables
        m.ohe = pe.Var(m.position * m.amino_acids, initialize=0, within=pe.Binary)
        features = create_features(m.ohe, self.scaler)

        # Symmetry constraint to limit one feature to pos values only
        constraint_features = features[-1]

        # We need to undo the scaling
        if self.scaler["x"].__class__ == StandardScaler().__class__:
            if self.scaler["x"].with_std:
                constraint_features *= self.scaler["x"].scale_[-1]
            if self.scaler["x"].with_mean:
                constraint_features += self.scaler["x"].mean_[-1]
        elif self.scaler["x"].__class__ == MinMaxScaler().__class__:
            constraint_features -= self.scaler["x"].min_[-1]
            constraint_features /= self.scaler["x"].scale_[-1]
        else:
            raise NotImplementedError

        m.mw_constraint = pe.Constraint(expr=constraint_features >= 0)
        
        # Peptide composition constraints (added)
        no_W = sum([m.ohe[j, 12] for j in range(self.pep_length)])
        no_R = sum([m.ohe[j, 4] for j in range(self.pep_length)])
        no_H = sum([m.ohe[j, 15] for j in range(self.pep_length)])
        no_M = sum([m.ohe[j, 0] for j in range(self.pep_length)])
        no_D = sum([m.ohe[j, 6] for j in range(self.pep_length)])
        # no_A = sum([m.ohe[j, 5] for j in range(self.pep_length)])
        
        
        # SPECIFY COMPOSITION HERE-------------------------------------------------------------------
        m.W_con = pe.Constraint(expr=no_W == 5)
        m.R_con = pe.Constraint(expr=no_R == 15)
        m.D_con = pe.Constraint(expr=no_D == 10)
        #--------------------------------------------------------------------------------------------

        # Aggrescan
        aggr_values = [
            sum([m.ohe[j, i] * amino_params["aggrescan_weights"][i] for i in range(20)]) for j in range(self.pep_length)
        ]

        end_caps = [(-1.412 + -1.836) / 2, (-0.931 + -1.24) / 2]
        aggr_values.insert(0, end_caps[0])
        aggr_values.append(end_caps[1])
        hst = -0.02

        a4v = []
        a4v.append(sum(aggr_values[i] for i in range(5)) / 5 - m.ohe[0, 17] * 7)
        for i in range(self.pep_length - 2):
            a4v.append(sum(aggr_values[i + j] for j in range(5)) / 5 - m.ohe[i + 1, 17] * 7)
        a4v.append(sum(aggr_values[-j] for j in range(1, 6)) / 5 - m.ohe[self.pep_length - 1, 17] * 7)

        aggregation_windows = [[a4v[i + j] for j in range(5)] for i in range(self.pep_length - 4)]

        m.window_slider = pe.RangeSet(0, self.pep_length - 5)
        m.window_size = pe.RangeSet(0, 4)

        m.ismin_mat = pe.Var(
            m.window_slider * m.window_size, within=pe.Binary
        )  # Matrix to indicate which value is the minimum

        m.aggr_min_vec = pe.Var(
            m.window_slider, within=pe.Reals, bounds=(-10, 10)
        )  # Moving window for which to get the minimum value

        m.aggrescan_constraints = pe.ConstraintList()
        m.M = pe.Param(initialize=10.0, mutable=False)

        for i in range(self.pep_length - 4):
            m.aggrescan_constraints.add(expr=sum(m.ismin_mat[i, t] for t in m.window_size) == 4)
            for j in range(5):
                m.aggrescan_constraints.add(m.aggr_min_vec[i] >= aggregation_windows[i][j] - m.M * m.ismin_mat[i, j])
                m.aggrescan_constraints.add(m.aggr_min_vec[i] <= aggregation_windows[i][j])

            m.aggrescan_constraints.add(m.aggr_min_vec[i] <= hst)

        # One amino acid per position
        m.amino_acid_limit = pe.ConstraintList()
        for i in range(self.pep_length):
            m.amino_acid_limit.add(sum(m.ohe[i, a] for a in m.amino_acids) == 1)

        # Classifier for Phaseseparation True False
        m.classifier_constr = pe.Constraint(expr=m.classifier.outputs[0] >= 1.1)  # 0.75 confidence to phase sep

        # Neural network input constraint
        def connect_inputs1(m, i):
            return features[i] == m.classifier.inputs[i]

        def connect_inputs2(m, i):
            return features[i] == m.predictor.inputs[i]

        m.input_constr_1 = pe.Constraint(range(self.inp_shape), rule=connect_inputs1)
        m.input_constr_2 = pe.Constraint(range(self.inp_shape), rule=connect_inputs2)

        return m

    def _check_prediction(self) -> bool:
        """Checks the obtained values with the full neural network and returns 1 if the values are not equal, else 0"""
        seq = get_seq_from_pyo(self.m.ohe)
        control_feat = self.scaler["x"].transform(extract_linear_features([seq]))
        x1 = pe.value(self.m.classifier.outputs[0])
        x2 = pe.value(self.m.predictor.outputs[0])
        x3 = pe.value(self.m.predictor.outputs[1])
        print(seq)
        with torch.no_grad():
            preds1 = self.classifier(torch.tensor(control_feat, dtype=torch.float32)).numpy()
            preds2 = self.model(torch.tensor(control_feat, dtype=torch.float32)).numpy()
        print(round(float(preds1[0][0]), 3), round(x1, 3))
        print(round(float(preds2[0][0]), 3), round(x2, 3))
        print(round(float(preds2[0][1]), 3), round(x3, 3))
        if (
            round(float(preds1[0][0]), 3) != round(x1, 3)
            or round(float(preds2[0][0]), 3) != round(x2, 3)
            or round(float(preds2[0][1]), 3) != round(x3, 3)
        ):
            print("==========================================")
            print("Prediction is Wrong")
            print("==========================================")
            return 1
        else:
            return 0

    def _init_pyomo(self) -> None:
        self.m = self._create_pyo_model()
        self.solver = pe.SolverFactory("gurobi")
        self.solver.options["threads"] = self.n_threads
        self.solver.options["Presolve"] = 2
        self.solver.options["PreSparsify"] = 2
        self.m.eps = pe.Param(mutable=True, within=pe.Reals)
        self.m.C_e = pe.Constraint(expr=self.m.predictor.outputs[1] >= self.m.eps)  # changed to >=
        self.m.Obj = pe.Objective(expr=self.m.predictor.outputs[0], sense=pe.maximize)

    def _get_onnx_output(self) -> tuple[float, float, float]:
        """Returns the individual objectives"""
        x1 = pe.value(self.m.classifier.outputs[0])
        x2 = pe.value(self.m.predictor.outputs[0])
        x3 = pe.value(self.m.predictor.outputs[1])
        return x1, x2, x3

    def _check_failed(self):
        """If check failed, return nan and X-Seq"""
        return np.nan, np.nan, np.nan, ["X"] * self.pep_length

    def _inverse_scale_y(self, x1, x2, x3) -> list[float]:
        """Inverse scale the predictions"""
        xs = self.scaler["y"].inverse_transform(np.array([x2, x3]).reshape(1, -1))[0]
        return [x1, xs[0], xs[1]]

    def _solve_and_check(self, warmstart=False) -> tuple[float, str, int]:
        """Solves the model and runs checks"""
        try:
            res = self.solver.solve(self.m, tee=True, warmstart=warmstart)
            x1, x2, x3 = self._get_onnx_output()
            seq = get_seq_from_pyo(self.m.ohe)
            if res.solver.termination_condition == "infeasibleOrUnbounded":
                "When initial solution is infeasible"
                x1, x2, x3, seq = self._check_failed()
                reason = 3
        except:
            x1, x2, x3, seq = self._check_failed()
            reason = 3
        if not np.isnan(x1):
            reason = self._check_prediction()
            if reason > 0:
                x1, x2, x3, seq = self._check_failed()
        y_unscaled = self._inverse_scale_y(x1, x2, x3)
        return y_unscaled, seq, reason
