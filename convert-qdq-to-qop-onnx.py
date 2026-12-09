import os
import re
import glob
import subprocess
import onnx
import onnxruntime as ort
from onnx import helper, TensorProto
import onnxruntime as ort
from onnxsim import simplify

# --- Configuration ---
IN_DIR = "./onnx_models"
QOP_DIR = "./onnx_models_qop"
C_OUT_DIR = "./c_models"
ONNX2C_BIN = "onnx2c"  # Update if onnx2c is a relative binary path



os.makedirs(QOP_DIR, exist_ok=True)
os.makedirs(C_OUT_DIR, exist_ok=True)


def infer_input_shapes(model_path: str) -> dict[str, list[int]]:
    model = onnx.load(model_path, load_external_data=False)
    initializers = {init.name for init in model.graph.initializer}
    inputs = [inp for inp in model.graph.input if inp.name not in initializers]

    shapes = {}
    for inp in inputs:
        dims = []
        for i, d in enumerate(inp.type.tensor_type.shape.dim):
            if d.dim_value > 0:
                dims.append(d.dim_value)
            elif i == 0:
                dims.append(1)
            else:
                dims.append(-1)

        if -1 in dims:
            match = re.search(r"(\d+(?:x\d+)+)", os.path.basename(model_path))
            if match:
                parsed = [int(x) for x in match.group(1).split("x")]
                if len(parsed) == len(dims) - 1:
                    dims = [1] + parsed
                elif len(parsed) == len(dims):
                    dims = parsed

        if -1 in dims:
            raise ValueError(f"Could not resolve dynamic shape {dims} for {inp.name}")
        shapes[inp.name] = dims

    return shapes


def patch_for_onnx2c(model: onnx.ModelProto) -> onnx.ModelProto:
    """
    1. Strips default `storage_order=0` attribute from MaxPool nodes.
    2. Unpacks QLinearGlobalAveragePool into DequantizeLinear -> GlobalAveragePool -> QuantizeLinear.
    """
    new_nodes = []
    for node in model.graph.node:
        # Fix 1: Remove storage_order=0 on MaxPool
        if node.op_type == "MaxPool":
            kept_attrs = []
            for attr in node.attribute:
                if attr.name == "storage_order":
                    if attr.i != 0:
                        raise ValueError(f"Unsupported non-zero MaxPool storage_order={attr.i}")
                    continue
                kept_attrs.append(attr)
            del node.attribute[:]
            node.attribute.extend(kept_attrs)
            new_nodes.append(node)

        # Fix 2: Unpack QLinearGlobalAveragePool -> DequantizeLinear + GlobalAveragePool + QuantizeLinear
        elif node.op_type == "QLinearGlobalAveragePool":
            # Inputs: [X, x_scale, x_zero_point, y_scale, y_zero_point]
            x, x_scale, x_zp, y_scale, y_zp = node.input[:5]
            y = node.output[0]
            prefix = node.name or y

            deq_out = f"{prefix}_deq_out"
            gap_out = f"{prefix}_gap_out"

            deq_node = helper.make_node(
                "DequantizeLinear",
                inputs=[x, x_scale, x_zp],
                outputs=[deq_out],
                name=f"{prefix}_deq",
            )
            gap_node = helper.make_node(
                "GlobalAveragePool",
                inputs=[deq_out],
                outputs=[gap_out],
                name=f"{prefix}_gap",
            )
            quant_node = helper.make_node(
                "QuantizeLinear",
                inputs=[gap_out, y_scale, y_zp],
                outputs=[y],
                name=f"{prefix}_quant",
            )
            new_nodes.extend([deq_node, gap_node, quant_node])

        else:
            new_nodes.append(node)

    del model.graph.node[:]
    model.graph.node.extend(new_nodes)
    return model


def qdq_to_qoperator(raw_onnx_path: str, qop_onnx_path: str) -> list[str]:
    input_shapes = infer_input_shapes(raw_onnx_path)

    model = onnx.load(raw_onnx_path)
    model_sim, ok = simplify(model, overwrite_input_shapes=input_shapes)
    if not ok:
        raise RuntimeError(f"Initial onnxsim check failed on {raw_onnx_path}")

    tmp_sim_path = qop_onnx_path + ".tmp.onnx"
    onnx.save(model_sim, tmp_sim_path)

    try:
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
        sess_opts.optimized_model_filepath = qop_onnx_path
        ort.InferenceSession(tmp_sim_path, sess_opts, providers=["CPUExecutionProvider"])

        qop_model = onnx.load(qop_onnx_path)
        qop_sim, ok = simplify(qop_model)
        if ok:
            qop_model = qop_sim

        # Apply onnx2c compatibility patches AFTER simplification
        qop_model = patch_for_onnx2c(qop_model)
        onnx.save(qop_model, qop_onnx_path)

        return sorted({node.op_type for node in qop_model.graph.node})
    finally:
        if os.path.exists(tmp_sim_path):
            os.remove(tmp_sim_path)


def test_onnx2c(qop_onnx_path: str, c_out_path: str) -> tuple[bool, str]:
    result = subprocess.run(
        [ONNX2C_BIN, qop_onnx_path],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        err = result.stderr.strip().splitlines()
        last_err = err[-1] if err else "Unknown onnx2c error"
        return False, f"onnx2c failed: {last_err}"

    c_code = result.stdout
    with open(c_out_path, "w", encoding="utf-8") as f:
        f.write(c_code)

    has_qlinear = "QLinear" in c_code or "ConvInteger" in c_code
    dequant_count = c_code.count("DequantizeLinear(")

    if has_qlinear and dequant_count <= 3:
        return True, f"TRUE INT8 C generated (QLinear ops present, DequantizeLinear calls: {dequant_count})"
    return False, f"Compiled, but check C output (QLinear={has_qlinear}, DequantizeLinear calls={dequant_count})"


def main():
    files = sorted(glob.glob(os.path.join(IN_DIR, "*.onnx")))
    if not files:
        print(f"No .onnx files found in {IN_DIR}")
        return

    print(f"Found {len(files)} models in {IN_DIR}\n")

    for path in files:
        base = os.path.splitext(os.path.basename(path))[0]
        qop_path = os.path.join(QOP_DIR, f"{base}_qop.onnx")
        c_path = os.path.join(C_OUT_DIR, f"{base}.c")

        print(f"=== {base} ===")
        try:
            ops = qdq_to_qoperator(path, qop_path)
            print(f"  [1/2] QOperator ops : {', '.join(ops)}")

            ok, status = test_onnx2c(qop_path, c_path)
            flag = "PASS" if ok else "WARN"
            print(f"  [2/2] onnx2c [{flag}] : {status}")
        except Exception as e:
            print(f"  [ERROR] {e}")


if __name__ == "__main__":
    main()
