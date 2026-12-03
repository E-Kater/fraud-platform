"""ONNX Runtime adapter for Triton's Python backend."""

import site
from pathlib import Path


class TritonPythonModel:
    def initialize(self, args):
        path = Path(__file__).with_name("model.onnx")
        site.addsitedir(path.with_name("site_packages.txt").read_text().strip())
        import numpy as np
        import onnxruntime as ort
        import triton_python_backend_utils as pb_utils

        self.pb_utils = pb_utils
        self.np = np
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(path), sess_options=options, providers=["CPUExecutionProvider"]
        )

    def execute(self, requests):
        np = self.np
        pb_utils = self.pb_utils
        inputs = [
            pb_utils.get_input_tensor_by_name(request, "features").as_numpy()
            for request in requests
        ]
        features = np.concatenate(inputs, axis=0)
        probabilities = self.session.run(["probabilities"], {"features": features})[0]
        sizes = np.cumsum([len(batch) for batch in inputs[:-1]])
        return [
            pb_utils.InferenceResponse(
                output_tensors=[pb_utils.Tensor("probabilities", np.ascontiguousarray(scores))]
            )
            for scores in np.split(probabilities, sizes)
        ]
