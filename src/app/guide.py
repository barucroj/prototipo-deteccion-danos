"""Instrucciones de la interfaz web: qué puede hacer el usuario y cómo se ve un resultado.

Las imágenes de ejemplo son un par real de la evaluación (``p06_ibiza-back``: una
calavera rota que aparece en B), recortadas y reducidas desde
``docs/presentacion/orquestation/p06_ibiza-back`` hacia ``src/app/assets/guia``.
"""

import os

import streamlit as st

ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "guia")

#: Imágenes de ejemplo, por rol.
EXAMPLE = {name: os.path.join(ASSETS, f"ejemplo_{name}.jpg")
           for name in ("a", "b", "resultado", "danos", "partes")}

#: (título, texto) de cada paso, en orden.
STEPS = [
    ("Toma las dos fotos",
     "La foto <b>A</b> al entregar el vehículo y la <b>B</b> al recibirlo, desde la misma posición y con el "
     "vehículo completo en el cuadro."),
    ("Súbelas",
     "En la página <b>Inicio</b>, A a la izquierda y B a la derecha, con «Seleccionar archivo» o "
     "arrastrándolas. JPG o PNG de al menos 1920 × 1080 (o 1080 × 1920 si es vertical). Debajo de "
     "cada campo aparece una miniatura de la foto cargada."),
    ("Pulsa «Analizar»",
     "Se detectan las partes y los daños de las dos fotos y se comparan. Tarda unos segundos."),
    ("Revisa el resultado",
     "Un aviso dice si hay daños nuevos; la foto B los marca y una tabla los lista por tipo y parte."),
]

#: Qué puede hacer el usuario tras un análisis: (título, pasos numerados, imagen de ejemplo o None).
HOW_TO = [
    ("Ver solo los daños nuevos",
     ["Después de analizar, abre la pestaña <b>«Resultado»</b>.",
      "La foto B muestra en rojo y numerados los daños que no estaban en A.",
      "La tabla de abajo da el tipo, la parte y la confianza de cada número."],
     "resultado"),
    ("Ver únicamente los daños",
     ["Abre la pestaña <b>«Solo daños»</b>.",
      "Se ven todos los daños que el detector encontró en A y en B, cada foto por separado y sin "
      "compararlas.",
      "Cada foto tiene su tabla con el tipo de daño, la confianza y la parte donde está."],
     "danos"),
    ("Ver únicamente las partes del vehículo",
     ["Abre la pestaña <b>«Solo partes»</b>.",
      "Cada pieza reconocida (defensa, cajuela, faros, cristal, ruedas...) aparece coloreada en A y en B.",
      "Sirve para comprobar a qué parte se asignó cada daño."],
     "partes"),
    ("Ver también los daños preexistentes o no visibles",
     ["Ve a la página <b>«Ajustes»</b>, sección <b>«Qué mostrar sobre la imagen B»</b>.",
      "Activa <b>Preexistentes</b> y/o <b>No visibles</b> además de <b>Nuevos</b>.",
      "Regresa a «Inicio»: la foto B y la tabla se actualizan sin volver a analizar."],
     None),
    ("Ver el mapa de cambios completo",
     ["En la pestaña <b>«Resultado»</b>, es la imagen grande de la derecha: <b>«Mapa de cambios completo»</b>.",
      "Muestra los tres estados a la vez con su color."],
     None),
    ("Ver el detalle de cada daño",
     ["Abre la pestaña <b>«Detalle y JSON»</b>; la tabla de arriba es el detalle.",
      "Hay una fila por daño con su estado, su posición en A y en B, y si conviene revisarlo a mano."],
     None),
    ("Descargar los resultados",
     ["En «Resultado», sobre cada imagen: <b>«Descargar reporte JSON»</b>, <b>«Descargar imagen B marcada»</b> "
      "o <b>«Descargar mapa de cambios»</b> (PNG).",
      "En la pestaña <b>«Detalle y JSON»</b>: <b>«Descargar reporte JSON»</b> con el análisis completo. "
      "Ahí mismo se consulta en <b>«Vista ordenada»</b> (por secciones y tablas) o en <b>«JSON completo»</b>."],
     None),
    ("Comparar aunque las fotos no coincidan",
     ["Si A y B no parecen la misma vista, aparece un aviso amarillo y no se compara.",
      "Revisa que sean el mismo vehículo y el mismo lado; si lo son, pulsa <b>«Comparar de todos modos»</b>.",
      "El resultado lleva una advertencia: revisa todos los daños."],
     None),
    ("Cambiar la sensibilidad del análisis",
     ["En <b>«Ajustes»</b>, mueve la <b>confianza mínima de un daño</b>: más alta, menos detecciones falsas; "
      "más baja, se encuentran daños menos evidentes.",
      "Vuelve a «Inicio» y pulsa <b>«Analizar»</b> para aplicarlo.",
      "<b>«Restaurar predeterminados»</b> regresa a los valores de la evaluación."],
     None),
]

STATES = [
    ("#c62828", "Nuevo", "Aparece en B y no estaba en A. Es lo que hay que reclamar."),
    ("#ef6c00", "Preexistente", "Ya estaba en A; no es responsabilidad de la devolución."),
    ("#1565c0", "No visible", "Estaba en A y no se ve en B (contorno punteado). Conviene revisarlo."),
]

TIPS = [
    "Toma A y B desde el mismo lugar, a la misma altura y con el mismo encuadre.",
    "Evita sombras fuertes, reflejos directos del sol y fotos movidas.",
    "Que el vehículo ocupe casi todo el cuadro; si se ve otro coche u otra vista, el par se bloquea.",
    "Usa la resolución completa de la cámara (al menos 1920 × 1080, o 1080 × 1920 en vertical) y archivos de hasta 200 MB.",
]

CSS = """
<style>
/* The four steps read as one sequence: a single strip split in numbered stages. */
.steps { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); margin: 0.3rem 0 1.4rem 0;
  background: #FFFFFF; border: 1px solid #E3E3DF; border-radius: 10px; }
.steps .step { position: relative; padding: 1.1rem 1.4rem 1.2rem 1.4rem; border-right: 1px solid #E3E3DF; }
.steps .step:last-child { border-right: none; }
.steps .step:not(:last-child)::after { content: ""; position: absolute; top: 1.35rem; right: -0.4rem; width: 0.7rem;
  height: 0.7rem; background: #FFFFFF; border-top: 1px solid #E3E3DF; border-right: 1px solid #E3E3DF;
  transform: rotate(45deg); z-index: 1; }
.step .num { font-family: 'Cascadia Mono', Consolas, ui-monospace, monospace; font-size: 0.72rem; font-weight: 600;
  letter-spacing: 0.1em; color: #642C4C; margin-bottom: 0.55rem; }
.step .num span { color: #70747A; font-weight: 500; margin-right: 0.35rem; }
.step .title, .howto .title { font-weight: 600; font-size: 1rem; margin-bottom: 0.35rem; color: #24272D; }
.step .text { color: #70747A; font-size: 0.87rem; line-height: 1.55; }
@media (max-width: 900px) {
  .steps { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .steps .step { border-bottom: 1px solid #E3E3DF; }
  .steps .step:nth-child(2n) { border-right: none; }
  .steps .step:nth-child(n+3) { border-bottom: none; }
  .steps .step::after { display: none; }
}
@media (max-width: 560px) {
  .steps { grid-template-columns: 1fr; }
  .steps .step { border-right: none; border-bottom: 1px solid #E3E3DF; }
  .steps .step:last-child { border-bottom: none; }
}
.howto ol { margin: 0; padding-left: 1.2rem; color: #3A3E45; font-size: 0.92rem; line-height: 1.6; }
.howto li { margin-bottom: 0.25rem; color: #3A3E45; }
.howto li::marker { color: #642C4C; font-weight: 600; }
.howto b, .step b { color: #24272D; }
.state { display: flex; gap: 0.6rem; align-items: baseline; margin-bottom: 0.5rem; font-size: 0.9rem;
  color: #24272D; }
.state .dot { flex: none; width: 0.8rem; height: 0.8rem; border-radius: 2px; transform: translateY(0.1rem); }
.state .desc { color: #70747A; }
/* Guide page: a compact quick guide. Scoped to its own containers; the home page keeps its steps. */
.st-key-guide_steps .steps { margin-bottom: 0.6rem; }
.st-key-guide_steps .steps .step { display: grid; grid-template-columns: auto 1fr; column-gap: 0.6rem;
  align-items: baseline; align-content: start; padding: 0.8rem 1.1rem 0.9rem 1.1rem; }
.st-key-guide_steps .step .num { font-size: 1.05rem; margin: 0; letter-spacing: 0.02em; }
.st-key-guide_steps .step .num span { display: none; }
.st-key-guide_steps .step .title { margin: 0; font-size: 0.95rem; }
.st-key-guide_steps .step .text { grid-column: 1 / -1; margin-top: 0.3rem; font-size: 0.83rem; line-height: 1.5; }
.st-key-guide_steps .steps .step:not(:last-child)::after { top: 1rem; }
.st-key-card_example { padding: 0.9rem 1.1rem; }
.st-key-card_example [data-testid="stImage"] img { width: 100% !important; height: 12.5rem; object-fit: contain;
  background: #EEEEEA; border-radius: 8px; border: 1px solid #E3E3DF; }
.st-key-card_example .verdict { margin: 0.5rem 0 0 0; font-size: 0.86rem; }
.st-key-card_example .verdict b { font-size: 1.02rem; }
[class*="st-key-card_howto_"] { padding: 0.9rem 1rem; }
[class*="st-key-card_howto_"] [data-testid="stImage"] img { width: 100% !important; height: 9.5rem;
  object-fit: contain; background: #EEEEEA; border-radius: 8px; border: 1px solid #E3E3DF; }
[class*="st-key-card_howto_"] .howto .title { font-size: 0.93rem; }
[class*="st-key-card_howto_"] .howto ol { font-size: 0.84rem; line-height: 1.5; }
.st-key-card_states, .st-key-card_tips { padding: 0.9rem 1.2rem; }
.st-key-card_states h3, .st-key-card_tips h3 { font-size: 1rem !important; padding: 0 0 0.4rem 0; }
.st-key-card_tips li { font-size: 0.86rem; color: #3A3E45; }
</style>
"""


def _styles() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def steps() -> None:
    """Los cuatro pasos, como tarjetas numeradas de igual altura en una fila."""
    _styles()
    cards = "".join(f'<div class="step"><div class="num"><span>PASO</span>{number:02d}</div>'
                    f'<div class="title">{title}</div>'
                    f'<div class="text">{text}</div></div>' for number, (title, text) in enumerate(STEPS, 1))
    st.markdown(f'<div class="steps">{cards}</div>', unsafe_allow_html=True)


def states_legend() -> None:
    _styles()
    st.markdown("".join(f'<div class="state"><span class="dot" style="background:{color}"></span>'
                        f'<span><b>{name}</b> <span class="desc">· {desc}</span></span></div>'
                        for color, name, desc in STATES), unsafe_allow_html=True)


def _how_to_html(title: str, items: list) -> str:
    return (f'<div class="howto"><div class="title">{title}</div><ol>'
            + "".join(f"<li>{item}</li>" for item in items) + "</ol></div>")


def how_to() -> None:
    """Cada acción del usuario: primero las que tienen imagen de ejemplo, tres por fila; el resto abajo."""
    _styles()
    with_image = [h for h in HOW_TO if h[2]]
    without = [h for h in HOW_TO if not h[2]]
    cols = st.columns(len(with_image), gap="small")
    for number, (col, (title, items, image)) in enumerate(zip(cols, with_image)):
        with col.container(border=True, key=f"card_howto_{number}"):
            st.image(EXAMPLE[image], width="stretch")
            st.markdown(_how_to_html(title, items), unsafe_allow_html=True)
    for start in range(0, len(without), 3):
        cols = st.columns(3, gap="small")
        for number, (col, (title, items, _image)) in enumerate(zip(cols, without[start:start + 3]), start):
            with col.container(border=True, key=f"card_howto_more_{number}"):
                st.markdown(_how_to_html(title, items), unsafe_allow_html=True)


def example_preview() -> None:
    """Ejemplo compacto para la página de análisis vacía: A, B y el resultado marcado lado a lado."""
    cols = st.columns(3, gap="small")
    cols[0].image(EXAMPLE["a"], caption="Imagen A", width="stretch")
    cols[1].image(EXAMPLE["b"], caption="Imagen B", width="stretch")
    cols[2].image(EXAMPLE["resultado"], caption="Resultado · faro roto nuevo", width="stretch")


def guide_page() -> None:
    _styles()
    st.markdown('<div class="eyebrow">Guía de uso</div>', unsafe_allow_html=True)
    st.title("Cómo usar")
    st.markdown('<div class="subtitle">Compara la foto de un vehículo al entregarlo (A) con la de su devolución '
                '(B) y señala los daños que aparecieron en ese tiempo.</div>', unsafe_allow_html=True)

    with st.container(key="guide_steps"):
        st.subheader("Pasos para analizar un par")
        steps()

    st.subheader("Ejemplo: así se ve un análisis")
    with st.container(border=True, key="card_example"):
        cols = st.columns([1, 1, 1.3], gap="medium", vertical_alignment="center")
        cols[0].image(EXAMPLE["a"], caption="Imagen A", width="stretch")
        cols[1].image(EXAMPLE["b"], caption="Imagen B", width="stretch")
        with cols[2]:
            st.caption("Par real de la evaluación: parte trasera de un SEAT Ibiza. En la devolución el faro derecho "
                       "está roto.")
            st.markdown('<div class="verdict new"><b>1 daño(s) nuevo(s) en la devolución.</b><br>'
                        'Además: 0 preexistente(s) y 0 no visible(s) en B. Así se ve el aviso que resume el '
                        'análisis.</div>', unsafe_allow_html=True)

    st.subheader("Qué puedes hacer con el resultado")
    how_to()

    cols = st.columns(2, gap="large")
    with cols[0].container(border=True, key="card_states"):
        st.subheader("Estados de un daño")
        states_legend()
    with cols[1].container(border=True, key="card_tips"):
        st.subheader("Para obtener buenas fotos")
        st.markdown("\n".join(f"- {tip}" for tip in TIPS))
