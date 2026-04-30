from collections import namedtuple

import numpy as np
import tensorrt as trt
import torch
from attr_dict import AttrDict


class TRTInference(object):
    def __init__(self, engine_path, device="cuda:0", verbose=False):
        self.engine_path = engine_path
        self.device = device

        self.logger = trt.Logger(trt.Logger.VERBOSE) if verbose else trt.Logger(trt.Logger.INFO)

        self.engine = self.load_engine(engine_path)
        self.context = self.engine.create_execution_context()
        self.input_names = self.get_input_names()
        self.output_names = self.get_output_names()

    def load_engine(self, path):
        torch.cuda.set_device(self.device)
        trt.init_libnvinfer_plugins(self.logger, "")
        with open(path, "rb") as f, trt.Runtime(self.logger) as runtime:
            return runtime.deserialize_cuda_engine(f.read())

    def get_input_names(self):
        names = []
        for _, name in enumerate(self.engine):
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                names.append(name)
        return names

    def get_output_names(self):
        names = []
        for _, name in enumerate(self.engine):
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
                names.append(name)
        return names

    def get_bindings_for_inputs(self, blob) -> dict:
        """Create bindings dynamically based on actual input shapes."""
        Binding = namedtuple("Binding", ("name", "dtype", "shape", "data", "ptr"))
        bindings = dict()

        # Set input shapes first
        for name in self.input_names:
            if name in blob:
                input_shape = blob[name].shape
                self.context.set_input_shape(name, input_shape)

        # Validate all input shapes are set
        if not self.context.all_binding_shapes_specified:
            raise RuntimeError("Not all binding shapes specified for dynamic engine")

        # Create bindings for all tensors
        for name in self.engine:
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                # For inputs, use the shape from the blob
                if name in blob:
                    shape = blob[name].shape
                    dtype = trt.nptype(self.engine.get_tensor_dtype(name))
                    # We'll use the input data directly, so no need to allocate new memory
                    bindings[name] = Binding(name, dtype, shape, blob[name], blob[name].data_ptr())
            else:
                # For outputs, get the shape from the context after setting input shapes
                shape = self.context.get_tensor_shape(name)
                
                # Validate shape is valid (no -1 dimensions)
                if any(dim == -1 for dim in shape):
                    raise RuntimeError(f"Invalid output shape for {name}: {shape}")
                
                dtype = trt.nptype(self.engine.get_tensor_dtype(name))
                data = torch.from_numpy(np.empty(shape, dtype=dtype)).to(self.device)
                bindings[name] = Binding(name, dtype, shape, data, data.data_ptr())

        return bindings

    def __call__(self, blob):
        # Convert input data types and ensure contiguity
        for n in self.input_names:
            if n in blob:
                trt_dtype = self.engine.get_tensor_dtype(n)
                target_np_dtype = trt.nptype(trt_dtype)
                # Convert numpy dtype to torch dtype
                target_torch_dtype = torch.from_numpy(np.array([], dtype=target_np_dtype)).dtype
                
                if blob[n].dtype != target_torch_dtype:
                    blob[n] = blob[n].to(dtype=target_torch_dtype)
                
                # Ensure tensor is contiguous
                if not blob[n].is_contiguous():
                    blob[n] = blob[n].contiguous()

        # Create bindings dynamically based on input shapes
        bindings = self.get_bindings_for_inputs(blob)
        bindings_addr = {n: v.ptr for n, v in bindings.items()}

        # Execute inference
        success = self.context.execute_v2(list(bindings_addr.values()))
        if not success:
            raise RuntimeError("TensorRT inference execution failed")
        
        # Collect outputs
        outputs = {n: bindings[n].data.clone() for n in self.output_names}
        outputs = AttrDict(outputs)

        return outputs

    def __del__(self):
        del self.context
        del self.engine
