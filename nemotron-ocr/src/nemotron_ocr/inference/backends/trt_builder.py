import tensorrt as trt
import os
import torch

def export_onnx(model, onnx_file_path, input_shape=(1, 3, 1024, 1024)):
    print(f"Exporting model to ONNX: {onnx_file_path}")
    model.eval()
    dummy_input = torch.randn(input_shape).cuda()
    if next(model.parameters()).dtype == torch.float16:
        dummy_input = dummy_input.half()
        
    export_kwargs = {
        "export_params": True,
        "opset_version": 17,
        "do_constant_folding": True,
        "input_names": ["input"],
        "output_names": ["conf", "offsets", "rboxes", "feature_map"],
        "dynamic_axes": {
            "input": {0: "batch_size"},
            "conf": {0: "batch_size"},
            "offsets": {0: "batch_size"},
            "rboxes": {0: "batch_size"},
            "feature_map": {0: "batch_size"},
        },
    }

    # Prefer the legacy exporter path because the newer ONNX exporter can try
    # to run an internal version-conversion pass that fails on some models.
    try:
        torch.onnx.export(
            model,
            dummy_input,
            onnx_file_path,
            dynamo=False,
            **export_kwargs,
        )
    except TypeError:
        torch.onnx.export(
            model,
            dummy_input,
            onnx_file_path,
            **export_kwargs,
        )
    print("PyTorch model exported to ONNX successfully.")

# Added build_engine function to build trt engine from onnx file
def build_engine(onnx_file_path, engine_file_path):
    TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(TRT_LOGGER)
    
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, TRT_LOGGER)
    
    config = builder.create_builder_config()
    
    if builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)
        
    profile = builder.create_optimization_profile()
    profile.set_shape("input", (1, 3, 1024, 1024), (1, 3, 1024, 1024), (1, 3, 1024, 1024))
    config.add_optimization_profile(profile)

    print(f"Loading ONNX file from path {onnx_file_path}...")
    
    old_cwd = os.getcwd()
    abs_onnx_path = os.path.abspath(onnx_file_path)
    os.chdir(os.path.dirname(abs_onnx_path))
    
    with open(os.path.basename(abs_onnx_path), 'rb') as model:
        if not parser.parse(model.read()):
            print('ERROR: Failed to parse the ONNX file.')
            for error in range(parser.num_errors):
                print(parser.get_error(error))
            os.chdir(old_cwd)
            return False
    os.chdir(old_cwd)
    
    print("Building an engine from file... this may take a while...")
    serialized_engine = builder.build_serialized_network(network, config)
    if serialized_engine is None:
        print("ERROR: Failed to build the engine.")
        return False
        
    os.makedirs(os.path.dirname(os.path.abspath(engine_file_path)), exist_ok=True)
    with open(engine_file_path, "wb") as f:
        f.write(serialized_engine)
    print(f"Completed creating Engine and saved to {engine_file_path}")
    return True
