import os
import pickle

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture


sysmex_channels_to_flowcyto_channels = {
    "WNR": ["SFL", "FSC", "SSC", "FSCW"],
    "WDF": ["SSC", "SFL", "FSC", "FSCW"],
    "RET": ["SFL", "FSC"],
    "PLTF": ["SFL", "FSC", "SSC", "FSCW"],
}


class FlowGate:
    def __init__(self, name, path_vertices, channels):
        self.name = name
        self.path_vertices = path_vertices
        self.channels = channels

    def contains_points(self, points):
        verts = np.asarray(self.path_vertices)
        x = points[:, 0]
        y = points[:, 1]
        inside = np.zeros(len(points), dtype=bool)
        x0, y0 = verts[-1]
        for x1, y1 in verts:
            cond = ((y1 > y) != (y0 > y)) & (
                x < (x0 - x1) * (y - y1) / ((y0 - y1) + 1e-12) + x1
            )
            inside ^= cond
            x0, y0 = x1, y1
        return inside


class _GateUnpickler(pickle.Unpickler):
    """Unpickler that loads gate files saved by the original package.

    The bundled ``*_gates.pkl`` artifacts were pickled from the upstream
    ``irondeficiency`` package, so each :class:`FlowGate` records its original
    module path (``irondeficiency.flow_gating_pipeline.FlowGate``). That module
    is deliberately not shipped with this standalone validation package, so a
    plain ``pickle.load`` raises ``ModuleNotFoundError: No module named
    'irondeficiency'``. Remap the upstream module path onto this module's
    equivalent classes so the gates load without that dependency.

    The unpickled instances are restored from their saved ``__dict__`` (pickle
    does not call ``__init__``), so the ``path_vertices`` that this module's
    ``FlowGate.contains_points`` relies on is present and the remap is safe.
    """

    def find_class(self, module: str, name: str):
        if module == "irondeficiency.flow_gating_pipeline":
            module = __name__
        return super().find_class(module, name)


class FlowGatingSystem:
    def __init__(self, verbose=False):
        self.verbose = verbose
        self.data = None
        self.gates = {}
        self.column_names = None

    def load_data(self, csv_file):
        self.data = pd.read_csv(csv_file)
        basename = os.path.basename(csv_file)
        for sysmex_name in sysmex_channels_to_flowcyto_channels:
            if basename.startswith(sysmex_name):
                self.column_names = sysmex_channels_to_flowcyto_channels[sysmex_name]
                break
        if self.column_names is None:
            raise ValueError(f"Could not infer channel from file name: {basename}")
        return self.data

    def load_gates(self, filename):
        with open(filename, "rb") as f:
            self.gates = _GateUnpickler(f).load()
        return self.gates

    def apply_gate(self, gate_name, data=None):
        if data is None:
            data = self.data
        gate = self.gates[gate_name]
        x_channel, y_channel = gate.channels
        points = data[[x_channel, y_channel]].values
        mask = gate.contains_points(points)
        return data[mask]

    def fit_gaussian_to_gate(self, gate_name, data=None):
        if data is None:
            data = self.data
        gated_data = self.apply_gate(gate_name, data)
        points = gated_data[self.column_names].values
        points = points[(points != 0).all(axis=1) & (points != 255).all(axis=1)]
        if gated_data is None or len(points) < 10:
            return {
                "mean": [-1] * len(self.column_names),
                "covariance": -1 * np.eye(len(self.column_names)),
                "count": 0,
            }
        points = np.nan_to_num(points)
        gmm = GaussianMixture(n_components=1, covariance_type="full")
        gmm.fit(points)
        return {
            "mean": gmm.means_[0],
            "covariance": gmm.covariances_[0],
            "count": len(gated_data),
        }

    def fit_gaussians_to_all_gates(self, data=None):
        if data is None:
            data = self.data
        results = {}
        for gate_name in self.gates:
            results[gate_name] = self.fit_gaussian_to_gate(gate_name, data)
        return results
