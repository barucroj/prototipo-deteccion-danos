"""Pie legal de la interfaz web: marco legal, términos y condiciones y aviso de privacidad.

Lo muestra :func:`legal_footer` al final de cada página, no como página aparte.

Los textos siguen la sección de factibilidad legal de la tesis (4.4.3). Describen el
prototipo tal como funciona hoy: una herramienta académica local que guarda las fotos
solo en una carpeta temporal durante el análisis y no envía nada a terceros. Una
arrendadora que lo adopte debe reemplazar los campos entre corchetes con sus datos y
revisar los textos con su asesor legal.
"""

import streamlit as st

#: Fecha que se muestra como última actualización de los tres textos.
UPDATED = "3 de diciembre de 2026"

#: (título, markdown) de cada parte del marco legal.
FRAMEWORK = [
    ("Protección de datos personales",
     "Las fotografías de un vehículo pueden mostrar su placa o a personas reconocibles, que son datos "
     "personales. La **Ley Federal de Protección de Datos Personales en Posesión de los Particulares** "
     "(DOF, 20 de marzo de 2025) obliga a quien trata esos datos a informar a su titular, mediante un "
     "**aviso de privacidad**, qué datos se recaban, para qué se usan y cómo ejercer sus derechos de "
     "acceso, rectificación, cancelación y oposición (ARCO)."),
    ("Valor del reporte como evidencia",
     "El **Código de Comercio** (arts. 89 y 89 bis) reconoce efectos jurídicos a la información "
     "generada o archivada por medios electrónicos, y el **Código Nacional de Procedimientos Civiles y "
     "Familiares** (art. 335) admite como prueba las fotografías y la información en medios "
     "electrónicos. Su fuerza probatoria la valora la autoridad, por lo que el reporte apoya, pero no "
     "sustituye, la inspección y el documento de entrega firmado por ambas partes."),
    ("Licencias de los datos y del software",
     "- **Roboflow Car-Parts Segmentation:** licencia CC BY 4.0, uso con atribución.\n"
     "- **Car Parts and Car Damages (Humans in the Loop):** conjunto de acceso abierto.\n"
     "- **CarDD:** uso con fines de investigación científica. Un uso comercial del modelo de daños "
     "requiere la autorización de sus autores o reentrenarlo con datos propios.\n"
     "- **PyTorch y torchvision:** licencia BSD de 3 cláusulas.\n"
     "- **U²-Net y Streamlit:** licencia Apache 2.0."),
]

#: (título, texto) de cada cláusula de los términos y condiciones.
TERMS = [
    ("1. Objeto",
     "Este prototipo compara dos fotografías del mismo vehículo, una al entregarlo (A) y otra al "
     "recibirlo (B), y señala los daños externos que aparecen en B y no estaban en A. Se desarrolló "
     "como Trabajo Terminal de la Escuela Superior de Cómputo del Instituto Politécnico Nacional."),
    ("2. Naturaleza del resultado",
     "El análisis lo realizan redes neuronales y puede contener errores. En la evaluación con 53 pares "
     "de imágenes, el prototipo encontró uno de cada tres daños nuevos y la mitad de los daños que "
     "reportó como nuevos eran correctos. Por ello, el resultado es una **herramienta de apoyo** que "
     "debe revisar una persona, y no debe usarse por sí solo para cobrar un daño ni para resolver una "
     "disputa."),
    ("3. Uso permitido",
     "El prototipo se ofrece para fines académicos y de demostración. Su uso comercial requiere "
     "revisar las licencias de los conjuntos de datos con que se entrenaron los modelos, en "
     "particular la de CarDD."),
    ("4. Responsabilidades de quien usa el prototipo",
     "- Contar con el consentimiento del titular de los datos personales que aparezcan en las "
     "fotografías, conforme al aviso de privacidad.\n"
     "- Cargar solo fotografías propias o sobre las que tenga autorización.\n"
     "- Revisar cada daño marcado como nuevo antes de tomar una decisión."),
    ("5. Limitación de responsabilidad",
     "El prototipo se entrega «tal como está», sin garantía de exactitud ni de disponibilidad. Sus "
     "autores no responden por las decisiones que se tomen con base en sus resultados."),
    ("6. Cambios",
     "Estos términos pueden modificarse. La versión vigente es la que se muestra en esta página."),
]

#: (título, texto) de cada sección del aviso de privacidad.
PRIVACY = [
    ("Responsable",
     "**[Nombre de la arrendadora]**, con domicilio en **[domicilio]**, es responsable del tratamiento "
     "de los datos personales que se obtengan mediante este prototipo. Contacto: **[correo de "
     "contacto]**."),
    ("Datos que se tratan",
     "Las fotografías del vehículo en la entrega y en la devolución. Pueden mostrar de forma "
     "incidental la placa del vehículo y a personas. No se recaban datos personales sensibles."),
    ("Finalidad",
     "Documentar el estado del vehículo al entregarlo y al recibirlo, y detectar los daños nuevos "
     "entre ambas inspecciones. Los datos no se usan para fines de mercadotecnia ni publicidad."),
    ("Forma de tratamiento y conservación",
     "Las fotografías se analizan en el equipo de la arrendadora, sin enviarse a servicios externos. "
     "Durante el análisis se guardan en una carpeta temporal que se elimina al terminar. Solo se "
     "conservan los resultados que el usuario descargue (imagen marcada, mapa de cambios y reporte "
     "JSON), bajo el resguardo de la arrendadora."),
    ("Transferencias",
     "Los datos no se transfieren a terceros, salvo que lo requiera una autoridad competente."),
    ("Derechos ARCO",
     "El titular puede solicitar el acceso, la rectificación, la cancelación de sus datos o oponerse "
     "a su tratamiento escribiendo a **[correo de contacto]**, con su nombre, el dato que desea "
     "ejercer y una identificación."),
    ("Cambios al aviso",
     "Cualquier cambio a este aviso se publicará en esta página."),
]


def _sections(items) -> None:
    for title, text in items:
        st.markdown(f"**{title}**")
        st.markdown(text)


#: El pie cierra la página en el flujo normal (nunca tapa contenido). Cada texto abre en un popover.
CSS = """
<style>
.st-key-legal_footer { margin-top: 3.5rem; padding: 1.1rem 0 0.4rem 0; border-top: 1px solid #E3E3DF; gap: 0.15rem; }
.st-key-legal_footer [data-testid="stHorizontalBlock"] { max-width: 40rem; margin: 0 auto; }
.st-key-legal_footer [data-testid="stPopoverButton"] { background: transparent; border: none; box-shadow: none;
  color: #70747A; font-size: 0.82rem; font-weight: 500; padding: 0.15rem 0.4rem; min-height: 0; }
.st-key-legal_footer [data-testid="stPopoverButton"]:hover { color: #642C4C; background: transparent; }
.st-key-legal_footer [data-testid="stPopoverButton"] p { font-size: 0.82rem; }
.st-key-legal_footer [data-testid="stCaptionContainer"] { text-align: center; }
.st-key-legal_footer [data-testid="stCaptionContainer"] p { font-size: 0.74rem; }
</style>
"""


def legal_footer() -> None:
    """Pie de cada página, tras su contenido: los tres textos legales, cada uno en un popover."""
    st.markdown(CSS, unsafe_allow_html=True)
    with st.container(key="legal_footer"):
        cols = st.columns(3, gap="small")
        with cols[0].popover("Marco legal", width="stretch"):
            _sections(FRAMEWORK)
        with cols[1].popover("Términos y condiciones", width="stretch"):
            _sections(TERMS)
        with cols[2].popover("Aviso de privacidad", width="stretch"):
            st.info("Los campos entre corchetes los completa la arrendadora que adopte el prototipo.")
            _sections(PRIVACY)
        st.caption(f"Información legal actualizada el {UPDATED}. Prototipo con fines académicos · ESCOM · IPN.")
