import uvicorn
from . import config

cfg = config.load()
if __name__ == "__main__":
    uvicorn.run("orchestrator.server:app", host=cfg.host, port=cfg.port, log_level="info")
