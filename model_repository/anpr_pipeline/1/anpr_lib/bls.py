# anpr_lib/bls.py
from typing import Dict, List, Optional, Union
import numpy as np
import triton_python_backend_utils as pb_utils

import torch
from torch.utils.dlpack import to_dlpack, from_dlpack


ArrayLike = Union[np.ndarray, torch.Tensor]


def _to_pb_tensor(name: str, x: ArrayLike) -> pb_utils.Tensor:
    # CPU numpy
    if isinstance(x, np.ndarray):
        return pb_utils.Tensor(name, x)

    # torch tensor
    if torch.is_tensor(x):
        if x.device.type == "cpu":
            # IMPORTANT: must be contiguous for .numpy()
            return pb_utils.Tensor(name, x.contiguous().numpy())
        # GPU torch -> Triton via DLPack
        return pb_utils.Tensor.from_dlpack(name, to_dlpack(x.contiguous()))

    raise TypeError(f"Unsupported input type for {name}: {type(x)}")


def _pb_out_to_torch(t: pb_utils.Tensor) -> torch.Tensor:
    # If CPU, as_numpy() is ok. If GPU, must use to_dlpack().
    if t.is_cpu():
        return torch.from_numpy(t.as_numpy())
    return from_dlpack(t.to_dlpack())


class BLSRunner:
    def __init__(self, *, prefer_cpu_outputs: bool = True):
        # self.device_id = int(device_id)
        self.prefer_cpu_outputs = bool(prefer_cpu_outputs)

    # your original numpy path (keep it for IWPOD/PPDet)

        def infer_torch(
            self,
            model_name: str,
            inputs: Dict[str, torch.Tensor],
            outputs: List[str],
            *,
            model_version: Optional[int] = None,
        ) -> Dict[str, torch.Tensor]:
            """BLS call that accepts and returns GPU torch tensors via DLPack."""
            in_tensors = [_to_pb_tensor(name, t) for name, t in inputs.items()]

            resp = pb_utils.InferenceRequest(
                model_name=model_name,
                requested_output_names=outputs,
                inputs=in_tensors,
                model_version=-1 if model_version is None else int(model_version),
            ).exec()

            if resp.has_error():
                raise RuntimeError(f"[BLS:{model_name}] {resp.error().message()}")

            out: Dict[str, torch.Tensor] = {}
            for name in outputs:
                t = pb_utils.get_output_tensor_by_name(resp, name)
                if t is None:
                    raise RuntimeError(f"Missing output '{name}' from '{model_name}'")
                out[name] = _pb_out_to_torch(t)
            return out

    def infer(
        self,
        model_name: str,
        inputs: Dict[str, np.ndarray],
        outputs: List[str],
        *,
        model_version: Optional[int] = None,
        timeout: Optional[int] = None,
    ) -> Dict[str, np.ndarray]:

        in_tensors = [pb_utils.Tensor(name, arr) for name, arr in inputs.items()]

        kwargs = {
            "model_name": model_name,
            "requested_output_names": outputs,
            "inputs": in_tensors,
            "model_version": -1 if model_version is None else int(model_version),
            "timeout": 0 if timeout is None else int(timeout),
        }

        if self.prefer_cpu_outputs:
            kwargs["preferred_memory"] = pb_utils.PreferredMemory(
                pb_utils.TRITONSERVER_MEMORY_CPU, 0
            )

        resp = pb_utils.InferenceRequest(**kwargs).exec()
        if resp.has_error():
            raise RuntimeError(resp.error().message())

        out: Dict[str, np.ndarray] = {}
        for name in outputs:
            t = pb_utils.get_output_tensor_by_name(resp, name)
            if t is None:
                raise RuntimeError(f"Missing output '{name}' from '{model_name}'")
            out[name] = t.as_numpy()
        return out
