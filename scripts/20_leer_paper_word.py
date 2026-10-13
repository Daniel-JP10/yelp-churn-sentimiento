import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

raiz = Path("c:/Proyectos personales/Proyecto Sistema de alertas para prediccion de fuga de clientes").resolve()
ruta_docx = raiz / "Entrega_notebook/GRUPO_2_FASE_2_Paper.docx"

if not ruta_docx.exists():
    print(f"No existe: {ruta_docx}")
else:
    with zipfile.ZipFile(ruta_docx, "r") as zf:
        xml_content = zf.read("word/document.xml")
    
    root = ET.fromstring(xml_content)
    namespaces = {'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
    
    parrafos = []
    for p in root.iter('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}p'):
        textos = [t.text for t in p.iter('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t') if t.text]
        if textos:
            parrafos.append("".join(textos))
            
    print(f"Total párrafos extraídos: {len(parrafos)}")
    texto_completo = "\n\n".join(parrafos)
    
    ruta_txt = raiz / "Entrega_notebook/texto_paper_word_extraido.txt"
    ruta_txt.write_text(texto_completo, encoding="utf-8")
    print(f"Texto guardado en: {ruta_txt}")
    
    print("\n--- PRIMEROS 15 PÁRRAFOS ---")
    for p in parrafos[:15]:
        print(f"> {p}\n")
