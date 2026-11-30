"""Instructions shown in the web interface: what the user can do and what a result looks like.

The example images are a real pair of the evaluation (``p06_ibiza-back``: a broken
tail light that appears in B), cropped and reduced from
``docs/presentacion/orquestation/p06_ibiza-back`` into ``src/app/assets/guia``.
"""

import os

import streamlit as st

ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "guia")

#: Example images, by role.
EXAMPLE = {name: os.path.join(ASSETS, f"ejemplo_{name}.jpg")
           for name in ("a", "b", "resultado", "danos", "partes")}

#: (title, text) of each step, in order.
STEPS = [
    ("Toma las dos fotos",
     "La foto <b>A</b> al entregar el vehículo y la <b>B</b> al recibirlo, desde la misma posición y con el "
     "vehículo completo en el cuadro."),
    ("Súbelas",
     "En la página <b>Análisis</b>, A a la izquierda y B a la derecha, con «Seleccionar archivo» o "
     "arrastrándolas. JPG o PNG de al menos 1920 × 1080 (o 1080 × 1920 si es vertical). Debajo de "
     "cada campo aparece una miniatura de la foto cargada."),
    ("Pulsa «Analizar»",
     "El sistema detecta las partes y los daños de las dos fotos y los compara. Tarda unos segundos."),
    ("Revisa el resultado",
     "Un aviso dice si hay daños nuevos; la foto B los marca y una tabla los lista por tipo y parte."),
]

#: What the user can do after an analysis: (title, numbered steps, example image or None).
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
      "Regresa a «Análisis»: la foto B y la tabla se actualizan sin volver a analizar."],
     None),
    ("Ver el mapa de cambios completo",
     ["En la pestaña <b>«Resultado»</b>, abre <b>«Mapa de cambios completo»</b> debajo de la tabla.",
      "Muestra los tres estados a la vez con su color."],
     None),
    ("Ver el detalle de cada daño",
     ["Abre la pestaña <b>«Detalle por daño»</b>.",
      "Hay una fila por daño con su estado, su posición en A y en B, y si conviene revisarlo a mano."],
     None),
    ("Descargar los resultados",
     ["En «Resultado»: <b>«Descargar imagen B marcada»</b> o <b>«Descargar mapa de cambios»</b> (PNG).",
      "En la pestaña <b>«JSON»</b>: <b>«Descargar reporte JSON»</b> con el análisis completo."],
     None),
    ("Comparar aunque las fotos no coincidan",
     ["Si A y B no parecen la misma vista, aparece un aviso amarillo y no se compara.",
      "Revisa que sean el mismo vehículo y el mismo lado; si lo son, pulsa <b>«Comparar de todos modos»</b>.",
      "El resultado lleva una advertencia: revisa todos los daños."],
     None),
    ("Cambiar la sensibilidad del análisis",
     ["En <b>«Ajustes»</b>, mueve la <b>confianza mínima de un daño</b>: más alta, menos detecciones falsas; "
      "más baja, se encuentran daños menos evidentes.",
      "Vuelve a «Análisis» y pulsa <b>«Analizar»</b> para aplicarlo.",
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
.step .num { display: inline-flex; align-items: center; justify-content: center; width: 1.7rem; height: 1.7rem;
  border-radius: 999px; background: #6c1d45; color: #ffffff; font-weight: 600; font-size: 0.9rem;
  margin-bottom: 0.4rem; }
.step .title, .howto .title { font-weight: 600; font-size: 1rem; margin-bottom: 0.35rem; color: #1f2328; }
.step .text { color: #4a4f57; font-size: 0.9rem; line-height: 1.5; }
.howto ol { margin: 0; padding-left: 1.2rem; color: #33373d; font-size: 0.92rem; line-height: 1.55; }
.howto li { margin-bottom: 0.25rem; color: #33373d; }
.howto b, .step b { color: #1f2328; }
.state { display: flex; gap: 0.6rem; align-items: baseline; margin-bottom: 0.45rem; font-size: 0.92rem;
  color: #1f2328; }
.state .dot { flex: none; width: 0.8rem; height: 0.8rem; border-radius: 3px; transform: translateY(0.1rem); }
.state .desc { color: #4a4f57; }
</style>
"""


def _styles() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def steps() -> None:
    """The four steps, as numbered cards in a row."""
    _styles()
    for col, (number, (title, text)) in zip(st.columns(len(STEPS), gap="small"), enumerate(STEPS, 1)):
        with col.container(border=True):
            st.markdown(f'<div class="step"><div class="num">{number}</div><div class="title">{title}</div>'
                        f'<div class="text">{text}</div></div>', unsafe_allow_html=True)


def states_legend() -> None:
    _styles()
    st.markdown("".join(f'<div class="state"><span class="dot" style="background:{color}"></span>'
                        f'<span><b>{name}</b> <span class="desc">· {desc}</span></span></div>'
                        for color, name, desc in STATES), unsafe_allow_html=True)


def _how_to_html(title: str, items: list) -> str:
    return (f'<div class="howto"><div class="title">{title}</div><ol>'
            + "".join(f"<li>{item}</li>" for item in items) + "</ol></div>")


def how_to() -> None:
    """Each thing the user can do: the ones with an example image first, the rest in a two-column grid."""
    _styles()
    with_image = [h for h in HOW_TO if h[2]]
    without = [h for h in HOW_TO if not h[2]]
    for title, items, image in with_image:
        with st.container(border=True):
            cols = st.columns([2, 3], gap="large", vertical_alignment="center")
            cols[0].image(EXAMPLE[image], width="stretch")
            cols[1].markdown(_how_to_html(title, items), unsafe_allow_html=True)
    for start in range(0, len(without), 2):
        cols = st.columns(2, gap="small")
        for col, (title, items, _image) in zip(cols, without[start:start + 2]):
            with col.container(border=True):
                st.markdown(_how_to_html(title, items), unsafe_allow_html=True)


def example_preview() -> None:
    """Compact example for the empty analysis page: A, B and the marked result side by side."""
    cols = st.columns(3, gap="small")
    cols[0].image(EXAMPLE["a"], caption="A · entrega", width="stretch")
    cols[1].image(EXAMPLE["b"], caption="B · devolución", width="stretch")
    cols[2].image(EXAMPLE["resultado"], caption="Resultado · faro roto nuevo", width="stretch")


def guide_page() -> None:
    st.title("Cómo usar el sistema")
    st.markdown('<div class="subtitle">Compara la foto de un vehículo al entregarlo (A) con la de su devolución '
                '(B) y señala los daños que aparecieron en ese tiempo.</div>', unsafe_allow_html=True)

    st.subheader("Pasos para analizar un par")
    steps()

    st.subheader("Ejemplo: así se ve un análisis")
    st.caption("Par real de la evaluación: parte trasera de un SEAT Ibiza. En la devolución el faro derecho "
               "está roto.")
    with st.container(border=True):
        cols = st.columns(2, gap="medium")
        cols[0].image(EXAMPLE["a"], caption="Foto A · antes (entrega)", width="stretch")
        cols[1].image(EXAMPLE["b"], caption="Foto B · después (devolución)", width="stretch")
        st.markdown('<div class="verdict new"><b>1 daño(s) nuevo(s) en la devolución.</b><br>'
                    'Además: 0 preexistente(s) y 0 no visible(s) en B. Así se ve el aviso que resume el '
                    'análisis.</div>', unsafe_allow_html=True)

    st.subheader("Qué puedes hacer con el resultado")
    how_to()

    cols = st.columns(2, gap="large")
    with cols[0]:
        st.subheader("Estados de un daño")
        states_legend()
    with cols[1]:
        st.subheader("Para obtener buenas fotos")
        st.markdown("\n".join(f"- {tip}" for tip in TIPS))
