from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from rs_project.api.routes import recommend, users, videos


def create_app() -> FastAPI:
    app = FastAPI(title="RS Project API", version="0.1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(videos.router)
    app.include_router(users.router)
    app.include_router(recommend.router)

    @app.get("/health")
    def health():
        return {"status": "ok"}

    return app


app = create_app()

