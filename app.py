from pathlib import Path
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError
from imagenes import CLASES, preparar

root = Path(__file__).resolve().parent
options = ort.SessionOptions()
options.intra_op_num_threads = 2
modelo = ort.InferenceSession(str(root/"animales.onnx"),options,providers=["CPUExecutionProvider"])
app = FastAPI(title="Reconocimiento de animales", version="1.0")

@app.get("/",include_in_schema=False)
def inicio():
    return FileResponse(root/"inicio.html")

@app.get("/health")
def health():
    return {"status":"ok"}

@app.post("/predict",summary="Identificar el animal de una foto")
def predict(imagen: UploadFile=File(...)):
    if imagen.file.seek(0,2)>10_000_000:
        raise HTTPException(413,"La imagen supera 10 MB.")
    imagen.file.seek(0)
    try:
        with Image.open(imagen.file) as im:
            if im.format not in {"JPEG","PNG","WEBP"}:
                raise HTTPException(415,"Selecciona un JPG, PNG o WebP.")
            if im.width*im.height > 16_000_000:
                raise HTTPException(413,"La imagen supera 16 megapíxeles.")
            x=preparar(im)
    except (OSError,UnidentifiedImageError,Image.DecompressionBombError) as exc:
        raise HTTPException(422,"No se pudo leer la imagen.") from exc
    scores=modelo.run(None,{"data":x})[0]
    indice=int(scores.argmax())
    return {"animal":CLASES[indice],"clase":indice}
