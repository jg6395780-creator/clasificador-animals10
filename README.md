# Clasificador de animales con Animals-10

La página principal permite subir un JPG, PNG o WebP con un animal centrado. Devuelve la categoría más probable entre diez conocidas y muestra la foto original. Los índices 0 a 9 corresponden, en orden, a perro, gato, caballo, araña, mariposa, gallina, oveja, vaca, ardilla y elefante. Una foto fuera de esas categorías también recibirá una etiqueta.

## Entrenamiento y evaluación

Se utilizó MobileNetV2 preentrenada en ImageNet como extractor fijo y se ajustó una capa lineal por regresión ridge con 3.000 imágenes de Animals-10 (300 por categoría). El modelo exportado acertó 950 de 1.000 imágenes reservadas del mismo conjunto (100 por categoría). La selección fue aleatoria con semilla 42, excluyendo archivos con contenido idéntico. La matriz de confusión, con etiquetas reales por fila, se encuentra en evaluacion.json. Esta evaluación se limita a la muestra reservada.

## Ejecución

Con Python 3.11, ejecutar pip install -r requirements.txt y luego python -m uvicorn app:app. Abrir http://localhost:8000. GET /health comprueba disponibilidad. POST /predict recibe el archivo en el campo imagen y devuelve animal y clase. /docs permite realizar solicitudes desde el navegador. Render puede desplegar el servicio desde main con render.yaml.

Para reproducir el entrenamiento, instalar adicionalmente onnx==1.17.0 y ejecutar python entrenar.py animals10.zip mobilenetv2-7.onnx. Cada foto original se orienta según EXIF, se convierte a RGB, se recorta al centro y se normaliza para el extractor. El modelo resultante se ejecuta en CPU mediante ONNX Runtime.

## Fuentes

- Fotos y etiquetas: Corrado Alessio, Animals-10, versión 2. https://www.kaggle.com/datasets/alessiocorrado99/animals10
- Extractor preentrenado: MobileNetV2, ONNX Model Zoo. https://github.com/onnx/models/tree/main/validated/vision/classification/mobilenet
