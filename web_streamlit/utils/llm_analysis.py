# utils/llm_analysis.py
import logging
import os
from typing import Any

from groq import Groq

logger = logging.getLogger(__name__)

# Selección del Modelo
MODEL_NAME = "llama-3.3-70b-versatile"


def _obtener_groq_api_key() -> str | None:
    """
    Recupera la API Key de Groq desde el entorno o desde Streamlit secrets.
    Retorna None si no está configurada o si es una cadena vacía.
    """
    # 1. Variables de entorno directas
    api_key = os.environ.get("GROQ_API_KEY")
    if api_key and api_key.strip():
        return api_key.strip()

    # 2. Streamlit secrets (soporta secrets planos o anidados bajo [groq])
    try:
        import streamlit as st

        if hasattr(st, "secrets"):
            if "GROQ_API_KEY" in st.secrets and str(st.secrets["GROQ_API_KEY"]).strip():
                return str(st.secrets["GROQ_API_KEY"]).strip()
            if (
                "groq" in st.secrets
                and isinstance(st.secrets["groq"], dict)
                and "api_key" in st.secrets["groq"]
            ):
                candidate = str(st.secrets["groq"]["api_key"]).strip()
                if candidate:
                    return candidate
    except Exception:
        pass

    return None


def generar_analisis_ia(
    nombre: str,
    posicion: str,
    edad: Any,
    riesgo_etiqueta: str,
    probabilidad: float,
    factores_clave: list[dict[str, Any]],
) -> str:
    """
    Genera un análisis narrativo utilizando la API ultra-rápida de Groq.
    Si la API Key no está configurada, retorna un mensaje explicativo sin levantar errores.
    """
    api_key = _obtener_groq_api_key()
    if not api_key:
        logger.info(
            "GROQ_API_KEY no configurada en entorno ni secrets. Omitiendo generación LLM."
        )
        return (
            "El informe técnico narrativo con IA no está disponible en este momento "
            "(GROQ_API_KEY no detectada en las variables de entorno ni en Streamlit secrets)."
        )

    try:
        # --- 1. INICIALIZAR CLIENTE CON LA KEY DETECTADA ---
        client = Groq(api_key=api_key)

        # --- 2. PREPARACIÓN DE DATOS ---
        lista_factores_texto = ""
        for f in factores_clave:
            lista_factores_texto += f"- {f['nombre']}: {f['valor']} ({f['impacto']})\n"

        # --- 3. CONSTRUCCIÓN DEL PROMPT ---
        # Prompt del Sistema (La Personalidad)
        system_prompt = (
            "Eres un Director Deportivo de élite especializado en Scouting de fútbol. "
            "Tu trabajo es redactar informes técnicos breves, persuasivos y profesionales."
        )

        # Prompt del Usuario (Los Datos)
        user_prompt = f"""
        Redacta un análisis sobre este posible fichaje:

        DATOS DEL JUGADOR:
        - Nombre: {nombre} ({edad} años)
        - Posición Evaluada: {posicion}
        
        RESULTADO DEL ALGORITMO:
        - Riesgo: {riesgo_etiqueta} ({probabilidad:.1f}%)
        
        FACTORES CLAVE (Matemáticos):
        {lista_factores_texto}

        INSTRUCCIONES:
        1. Escribe en dos párrafos fluidos (6 líneas por párrafo).
        2. NO uses listas ni viñetas.
        3. NO menciones términos técnicos crudos (ej: 'p/90'). Tradúcelos a cualidades (ej: 'gran visión', 'falta de gol').
        4. Justifica el riesgo ({riesgo_etiqueta}) conectándolo con los factores.
        5. Sé directo y profesional.
        """

        # --- 4. LLAMADA A LA API ---
        chat_completion = client.chat.completions.create(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            model=MODEL_NAME,
            temperature=0.6,  # Creatividad moderada para ser preciso
            max_tokens=500,
        )

        # Retornar el contenido
        return (
            chat_completion.choices[0].message.content
            or "No se pudo generar el texto de respuesta."
        )

    except Exception as e:
        logger.warning(f"Aviso en Groq API: {e}")
        return f"El análisis narrativo no está disponible temporalmente. (Detalle técnico: {e!s})"
