"""
Author: Marco Bühler
"""

import numpy as np
import csv
from pep_des.utils import get_parameters
from pep_des.preprocessing.feature_calculation import extract_linear_features, get_seq_num


class PhaseSeparationLoader:
    def __init__(self, path_results, delimiter) -> None:
        self.path_results = path_results
        self.amino_params = get_parameters()
        self.delimiter = delimiter
        self._load_data()
        self._load_classifier()

    def _load_classifier(self) -> None:
        with open(self.path_results[0], "r") as file:
            reader = csv.reader(file, delimiter=self.delimiter)
            next(reader)
            data = [row for row in reader]
        sequences = [row[0] for row in data]
        observations = np.array([[float(row[1])] for row in data])
        flags = np.array([[float(row[2])] for row in data])
        indices_errors = np.where(flags != 0)[0]
        self.classifier_sequences_clean = np.delete(sequences, indices_errors)
        self.classifier_observations_clean = np.delete(observations, indices_errors, axis=0)

        with open(self.path_results[1], "r") as file:
            reader = csv.reader(file, delimiter=self.delimiter)
            next(reader)
            data = [row for row in reader]
        sequences = [row[0] for row in data]
        observations = np.array([[float(row[1])] for row in data])
        flags = np.array([[float(row[6])] for row in data])
        indices_errors = np.where(flags != 0)[0]

        self.clasifier_sequences_clean = np.concatenate(
            (self.classifier_sequences_clean, np.delete(sequences, indices_errors))
        )
        self.classifier_observations_clean = np.concatenate(
            (self.classifier_observations_clean, np.delete(observations, indices_errors, axis=0))
        )

    def _load_data(self) -> None:
        with open(self.path_results[1], "r") as file:
            reader = csv.reader(file, delimiter=self.delimiter)
            next(reader)
            data = [row for row in reader]
        sequences = [row[0] for row in data]
        observations = np.array([[float(row[2]), float(row[4])] for row in data])
        flags = np.array([[float(row[6])] for row in data])
        indices_errors = np.where(flags != 0)[0]
        indices_no_ps = np.where(observations[:, 1] == 0)[0]
        # neg_ind = np.where(observations[:, 1] <= 0)[0]
        
        indices_to_delete = np.unique(np.hstack([indices_errors, indices_no_ps]))
        
        self.sequences_clean = np.delete(sequences, indices_to_delete)
        self.observations_clean = np.delete(observations, indices_to_delete, axis=0)

    def get_data(self, classifier: bool = False) -> tuple[np.ndarray, np.ndarray]:
        if classifier:
            features = extract_linear_features(self.clasifier_sequences_clean)

            seq_num = get_seq_num(self.clasifier_sequences_clean)
            distance = np.arange(-14.5, 15.5)
            amino_params = get_parameters()
            for i, seq in enumerate(seq_num):
                condition_array = np.array([amino_params["molecular_weight"][res] for res in seq])
                if sum(condition_array * distance**3) < 0:
                    self.clasifier_sequences_clean[i] = self.clasifier_sequences_clean[i][::-1]
        else:
            features = extract_linear_features(self.sequences_clean)
            seq_num = get_seq_num(self.sequences_clean)
            distance = np.arange(-14.5, 15.5)
            amino_params = get_parameters()
            for i, seq in enumerate(seq_num):
                condition_array = np.array([amino_params["molecular_weight"][res] for res in seq])
                if sum(condition_array * distance**3) < 0:
                    self.sequences_clean[i] = self.sequences_clean[i][::-1]
        if classifier:
            return (
                features,
                np.array(self.classifier_observations_clean),
            )
        else:
            return (
                features,
                np.array([self.observations_clean[:, 0], np.log(self.observations_clean[:, 1])]).T,
            )
