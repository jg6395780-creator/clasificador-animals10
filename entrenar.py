"""python entrenar.py animals10.zip mobilenetv2-7.onnx"""
import hashlib
import json
import sys
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import onnx
import onnxruntime as ort
from PIL import Image
from onnx import helper, numpy_helper, TensorProto
from imagenes import CARPETAS, CLASES, preparar

root = Path(__file__).resolve().parent
model = onnx.load(sys.argv[2])
model.ir_version = max(model.ir_version, 4)
pool = model.graph.node[-3]
assert pool.op_type == "GlobalAveragePool"
pooled = pool.output[0]
del model.graph.node[-2:]
model.graph.node.append(helper.make_node("Flatten", [pooled], ["rasgos"], axis=1))
usados = {name for n in model.graph.node for name in n.input}
for w in list(model.graph.initializer):
    if w.name not in usados:
        model.graph.initializer.remove(w)
for v in list(model.graph.input):
    if v.name != "data":
        model.graph.input.remove(v)
def salida(nombre, n):
    del model.graph.output[:]
    model.graph.output.append(helper.make_tensor_value_info(nombre, TensorProto.FLOAT,[1,n]))
salida("rasgos",1280)
opts = ort.SessionOptions()
opts.intra_op_num_threads = 3
def sesion():
    return ort.InferenceSession(model.SerializeToString(),opts,providers=["CPUExecutionProvider"])
encoder = sesion()
rng = np.random.default_rng(42)
train, test, etiquetas, verdad, nombres_test = [], [], [], [], []
vistos = set()
with ZipFile(sys.argv[1]) as z:
    for clase, carpeta in enumerate(CARPETAS):
        nombres = sorted(n for n in z.namelist() if n.startswith("raw-img/"+carpeta+"/") and n.lower().endswith((".jpg",".jpeg",".png")))
        rng.shuffle(nombres)
        k = 0
        for nombre in nombres:
            raw = z.read(nombre)
            digest = hashlib.sha256(raw).digest()
            if digest in vistos:
                continue
            vistos.add(digest)
            with Image.open(BytesIO(raw)) as im:
                x = preparar(im)
            f = encoder.run(None, {"data": x})[0][0]
            if k < 300:
                train.append(f)
                etiquetas.append(clase)
            else:
                test.append(f)
                verdad.append(clase)
                nombres_test.append(nombre)
            k += 1
            if k == 400:
                break
        assert k == 400
        print(CLASES[clase],k,flush=True)
    x=np.asarray(train,dtype=np.float64)
    y=np.eye(10)[etiquetas]
    media=x.mean(0)
    xc=x-media
    w=np.linalg.solve(xc.T@xc + 25*np.eye(x.shape[1]), xc.T@(y-y.mean(0)))
    bias=y.mean(0)-media@w
    model.graph.initializer.extend([numpy_helper.from_array(w.astype("float32"),"W"),numpy_helper.from_array(bias.astype("float32"),"b")])
    model.graph.node.append(helper.make_node("Gemm",["rasgos","W","b"],["puntuaciones"]))
    salida("puntuaciones",10)
    onnx.checker.check_model(model)
    onnx.save(model,root/"animales.onnx")
    ref=(np.asarray(test)@w+bias).argmax(1)
    final=sesion()
    pred=[]
    for n in nombres_test:
        with Image.open(BytesIO(z.read(n))) as im:
            pred.append(int(final.run(None,{"data":preparar(im)})[0].argmax()))
    assert np.array_equal(ref,pred)
matrix=np.zeros((10,10),dtype=int)
np.add.at(matrix,(verdad,pred),1)
result={"semilla":42,"entrenamiento":len(train),"prueba":len(pred),"aciertos":int(matrix.trace()),"exactitud":float(matrix.trace()/len(pred)),"clases":CLASES,"matriz_confusion":matrix.tolist()}
(root/"evaluacion.json").write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf-8")
print(result["exactitud"])
