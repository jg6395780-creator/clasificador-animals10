import numpy as np
from PIL import Image, ImageOps

CLASES = ("Perro", "Gato", "Caballo", "Araña", "Mariposa", "Gallina", "Oveja", "Vaca", "Ardilla", "Elefante")
CARPETAS = ("cane", "gatto", "cavallo", "ragno", "farfalla", "gallina", "pecora", "mucca", "scoiattolo", "elefante")

def preparar(im):
    rgb = ImageOps.exif_transpose(im).convert("RGB")
    cuadro = ImageOps.fit(rgb, (224, 224), method=Image.Resampling.BILINEAR)
    datos = np.asarray(cuadro, dtype=np.float32) / 255
    datos -= np.array([.485,.456,.406], dtype=np.float32)
    datos /= np.array([.229,.224,.225], dtype=np.float32)
    return np.ascontiguousarray(datos.transpose(2,0,1)[None])
