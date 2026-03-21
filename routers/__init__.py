# routers/__init__.py
# Intentionally empty — do not re-export from submodules here.
# Eager imports (e.g. `from routers.chat import router`) force the entire
# dependency graph (FastAPI, qdrant-client, redis, …) to load whenever any
# symbol from this package is imported, breaking test isolation for modules
# that only need lightweight utilities like routers/image_handler.py.
# Import directly from the submodule instead:
#   from routers.chat import router
