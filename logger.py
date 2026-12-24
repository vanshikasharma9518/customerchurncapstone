
import logging
import os

os.makedirs("logs", exist_ok=True)

logging.basicConfig(
    filename="logs/project.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    force=True
)

logger = logging.getLogger("CustomerChurn")

def log_info(message):
    logger.info(message)

def log_error(message):
    logger.error(message)
