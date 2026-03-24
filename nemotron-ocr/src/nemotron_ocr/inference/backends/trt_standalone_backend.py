import tensorrt as trt
import torch
import numpy as np
from typing import List, Tuple, Optional

class StandaloneTRTBackend:
    def __init__(self, engine_path: str):
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        
        with open(engine_path, "rb") as f:
            self.engine = self.runtime.deserialize_cuda_engine(f.read())
        
        self.context = self.engine.create_execution_context()
        
        # Get input and output names and shapes
        self.input_names = []
        self.output_names = []
        
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.input_names.append(name)
            else:
                self.output_names.append(name)

    def run(self, input_tensor: torch.Tensor) -> List[torch.Tensor]:
        input_name = self.input_names[0]
        self.context.set_input_shape(input_name, input_tensor.shape)
        
        outputs = []
        for name in self.output_names:
            shape = self.context.get_tensor_shape(name)
            dtype = self.engine.get_tensor_dtype(name)
            
            if dtype == trt.float32:
                torch_dtype = torch.float32
            elif dtype == trt.float16:
                torch_dtype = torch.float16
            elif dtype == trt.int32:
                torch_dtype = torch.int32
            else:
                torch_dtype = torch.float32
                
            if any(s <= 0 for s in shape) and 0 in shape:
                 out_tensor = torch.empty((1,), dtype=torch_dtype, device="cuda")
            else:
                 out_tensor = torch.empty(tuple(shape), dtype=torch_dtype, device="cuda")
            
            outputs.append(out_tensor)
            self.context.set_tensor_address(name, out_tensor.data_ptr())

        self.context.set_tensor_address(input_name, input_tensor.data_ptr())
        self.context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        
        return outputs

class DetectorStandaloneTRT:
    def __init__(self, engine_path: str):
        self.backend = StandaloneTRTBackend(engine_path)
        self.num_features = [64, 128, 256, 512, 128]

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if x.dtype != torch.float32:
            x = x.float()
        
        outputs = self.backend.run(x)
        
        conf = outputs[0]
        offsets = outputs[1] if outputs[1].numel() > 0 else torch.zeros(0).cuda()
        rboxes = outputs[2] if outputs[2].numel() > 0 else torch.zeros(0).cuda()
        feature_map = outputs[3]
        
        return conf, offsets, rboxes, feature_map

    def __call__(self, x: torch.Tensor):
        return self.forward(x)
