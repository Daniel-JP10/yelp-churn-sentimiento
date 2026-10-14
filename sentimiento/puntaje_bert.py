"""
Inferencia de estrellas y confianza con BERT (nlptown/bert-base-multilingual-uncased-sentiment).
Soporta procesamiento por lotes, optimizacion por longitud y persistencia de checkpoints intermedios.
"""

import re
import time

import polars as pl
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from config_sentimiento import (
    DIR_PARCIALES,
    LARGO_MAX,
    MODELO_BERT,
    TAM_LOTE,
    TAM_PARCIAL,
    USAR_CUANTIZACION,
)


def cargar_modelo():
    """Carga el tokenizador y el modelo BERT, aplicando cuantizacion dinamica en CPU si corresponde."""
    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizador = AutoTokenizer.from_pretrained(MODELO_BERT)
    modelo = AutoModelForSequenceClassification.from_pretrained(MODELO_BERT)
    modelo.eval()

    if dispositivo == "cpu" and USAR_CUANTIZACION:
        modelo = torch.ao.quantization.quantize_dynamic(
            modelo, {torch.nn.Linear}, dtype=torch.qint8
        )
    else:
        modelo.to(dispositivo)

    print(f"BERT cargado en {dispositivo}, cuantizado: {dispositivo == 'cpu' and USAR_CUANTIZACION}")
    return tokenizador, modelo, dispositivo


def valores_estrellas(modelo) -> torch.Tensor:
    """Extrae el valor numerico de estrellas de las etiquetas del clasificador."""
    valores = []
    for indice, etiqueta in modelo.config.id2label.items():
        digito = re.match(r"\s*(\d)", str(etiqueta))
        valores.append(int(digito.group(1)) if digito else int(indice) + 1)
    return torch.tensor(valores, dtype=torch.float32)


@torch.no_grad()
def puntuar_textos(textos, tokenizador, modelo, dispositivo, valores):
    """Calcula la esperanza matematica de estrellas y la probabilidad maxima para una lista de textos."""
    # Agrupacion por longitud para minimizar padding dentro de cada lote
    orden = sorted(range(len(textos)), key=lambda i: len(textos[i]))
    estrellas = [0.0] * len(textos)
    confianza = [0.0] * len(textos)

    for inicio in range(0, len(orden), TAM_LOTE):
        indices = orden[inicio : inicio + TAM_LOTE]
        lote = [textos[i] for i in indices]
        entrada = tokenizador(
            lote,
            padding=True,
            truncation=True,
            max_length=LARGO_MAX,
            return_tensors="pt",
        ).to(dispositivo)

        probs = torch.softmax(modelo(**entrada).logits, dim=-1).cpu()
        # Valor esperado de la calificacion: combinacion lineal ponderada por probabilidad
        esperadas = (probs * valores).sum(dim=1)
        maximas = probs.max(dim=1).values

        for posicion, i in enumerate(indices):
            estrellas[i] = float(esperadas[posicion])
            confianza[i] = float(maximas[posicion])

    return estrellas, confianza


def agregar_bert(datos: pl.DataFrame, ciudad: str, usar_parciales: bool = True):
    """Ejecuta la inferencia de BERT por bloques, integrando las columnas resultantes al DataFrame."""
    tokenizador, modelo, dispositivo = cargar_modelo()
    valores = valores_estrellas(modelo)

    ids = datos["review_id"].to_list()
    textos = datos["texto"].to_list()
    total = len(textos)

    if usar_parciales:
        DIR_PARCIALES.mkdir(parents=True, exist_ok=True)

    partes = []
    procesadas = 0
    inicio_tiempo = time.time()

    for numero, inicio in enumerate(range(0, total, TAM_PARCIAL)):
        fin = min(inicio + TAM_PARCIAL, total)
        ruta = DIR_PARCIALES / f"bert_{ciudad}_{numero:04d}.parquet"

        # Reutilizacion de checkpoint parcial si los identificadores coinciden exactamente
        if usar_parciales and ruta.exists():
            parcial = pl.read_parquet(ruta)
            if parcial["review_id"].to_list() == ids[inicio:fin]:
                partes.append(parcial)
                print(f"parcial {numero} reutilizado")
                continue

        estrellas, confianza = puntuar_textos(
            textos[inicio:fin], tokenizador, modelo, dispositivo, valores
        )
        parcial = pl.DataFrame(
            {
                "review_id": ids[inicio:fin],
                "estrellas_bert": pl.Series(estrellas, dtype=pl.Float32),
                "confianza_bert": pl.Series(confianza, dtype=pl.Float32),
            }
        )
        if usar_parciales:
            parcial.write_parquet(ruta)
        partes.append(parcial)

        procesadas += fin - inicio
        ritmo = procesadas / (time.time() - inicio_tiempo)
        faltan_min = (total - fin) / ritmo / 60
        print(f"{fin}/{total} resenas, {ritmo:.1f} por segundo, faltan {faltan_min:.1f} min")

    return datos.join(pl.concat(partes), on="review_id", how="left")
