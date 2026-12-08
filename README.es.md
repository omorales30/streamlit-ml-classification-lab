# Interactive ML Classification Lab

Compara regresión logística, SVM, bosque aleatorio y gradient boosting con datos binarios sintéticos o CSV numéricos. Examina validación cruzada en entrenamiento, métricas independientes y curvas ROC y precisión-sensibilidad.

**Prototipo educativo. No desplegado.**

![Captura real local con datos sintéticos](assets/demo.png)

## Arquitectura y aprendizaje

Streamlit proporciona la interfaz y el estado de sesión; `src/` contiene validación y lógica; `tests/` reúne pruebas unitarias y AppTest. Consulta la [guía educativa](docs/LEARNING.md) para conocer el flujo, limitaciones y un ejercicio.

## Instalación local

Utiliza Python 3.12 en un entorno virtual nuevo. Instala con `python -m pip install -r requirements-dev.txt` y ejecuta `python -m streamlit run app.py` desde esta carpeta. Ejecuta `python -m pytest -q tests` para probar. Las versiones directas están fijadas; la instantánea transitiva para Windows/Python 3.12 no tiene hashes y se verificó una instalación limpia en Linux. No es un archivo de bloqueo multiplataforma.

## Ejemplo

Selecciona datos sintéticos → elige semilla y particiones → Entrenar y comparar → revisa las curvas ROC y precisión-sensibilidad.

## Privacidad y limitaciones

La aplicación funciona localmente sin credenciales. Usa solo datos sintéticos o autorizados. Evita información confidencial; ejemplos relacionados o casi duplicados pueden producir métricas optimistas.

## Validación y procedencia

Resultados locales en Windows/Python 3.12 del 8 de diciembre de 2026: 18 passed; core 95%, complete code 90%. La cobertura completa incluye `app.py` y `src`. Una instalación limpia en Linux/Python 3.12 también aprobó 18 pruebas con 90 % de cobertura de aplicación y núcleo; no se ejecutó GitHub Actions. El código nuevo y los ejemplos sintéticos se desarrollaron para este portafolio en diciembre de 2026. El propietario confirmó los derechos del código original y de las capturas sintéticas; las dependencias conservan sus propias licencias.

## Próximos pasos

Mejorar la accesibilidad y las traducciones.

Omar Morales — Paraguay.

Third-party dependency inventory / Inventario de dependencias: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
