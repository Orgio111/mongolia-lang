"""Generate owned fixtures and compare against ONNX ReferenceEvaluator and exact values."""
import ast
import importlib
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def require_module(name):
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as error:
        raise SystemExit(f"missing optional Python dependency: {name}") from error


np = require_module("numpy")
onnx = require_module("onnx")
h = onnx.helper
T = onnx.TensorProto
ReferenceEvaluator = require_module("onnx.reference").ReferenceEvaluator
ov = require_module("openvino")

binary = Path(sys.argv[1]).resolve()


def model(path, shape, quantized=False):
    nodes, weights = [], []
    if quantized:
        weights = [h.make_tensor("s", T.FLOAT, [], [0.5]), h.make_tensor("z", T.UINT8, [], [128])]
        nodes = [h.make_node("QuantizeLinear", ["x","s","z"], ["q"]),
                 h.make_node("DequantizeLinear", ["q","s","z"], ["y"])]
    else:
        nodes = [h.make_node("Add", ["x","x"], ["y"])]
    value = lambda name: h.make_tensor_value_info(name, T.FLOAT, shape)
    graph = h.make_graph(nodes,"mn-test",[value("x")],[value("y")],weights)
    proto = h.make_model(graph,opset_imports=[h.make_opsetid("",19)],ir_version=9)
    onnx.save(proto,path)
    return proto


with tempfile.TemporaryDirectory() as temp:
    root = Path(temp)
    for name,shape,quantized in (("static",[1,4],False),("dynamic",["batch",4],False),("int8",[1,4],True)):
        path = root/(name+".onnx")
        proto = model(path,shape,quantized)
        xml=path.with_suffix(".xml")
        ov.save_model(ov.Core().read_model(path),xml,compress_to_fp16=False)
        for rows in ([1,2] if name=="dynamic" else [1]):
            x=np.tile(np.array([-1.25,-0.5,0.25,1.5],dtype=np.float32),(rows,1))
            ref=ReferenceEvaluator(proto).run(None,{"x":x})[0]
            for f in (path,xml):
                cmd=[binary,f,"auto",f"{rows},4",",".join(map(str,x.flatten()))]
                output=subprocess.check_output(cmd,text=True)
                assert output.startswith(f"[{rows}, 4] ")
                actual=ast.literal_eval(output.split("] ",1)[1])
                np.testing.assert_array_equal(actual,ref.flatten())
    for args in ([path,"NPU","1,4","1,2,3,4"],[path,"CPU","2,2","1,2,3,4"],
                 [path,"CPU","0","0"],[root/"absent.onnx","CPU","1","1"]):
        result=subprocess.run([binary,*args],capture_output=True,check=False)
        assert result.returncode==1 and not result.stdout
    cache=root/"cache"
    cache.mkdir()
    cmd=[binary,root/"static.onnx","CPU","1,4","1,2,3,4"]
    env=dict(os.environ,MN_OV_CACHE=str(cache))
    times=[]
    for _ in range(6):
        start=time.perf_counter()
        assert subprocess.check_output(cmd,env=env,text=True).strip()=="[1, 4] [2.0, 4.0, 6.0, 8.0]"
        times.append((time.perf_counter()-start)*1000)
    assert any(cache.iterdir())
    print("cold process ms",round(times[0],3),"warm process ms",[round(t,3) for t in times[1:]],"median",round(statistics.median(times[1:]),3))
