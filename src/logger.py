import logging
import os
from datetime import datetime

# ------------------------------------------------------------
# Ek hi log file poore pipeline run ke liye (timestamped)
# Industry mein har run ka alag log file hota hai taaki
# purane run ka log overwrite na ho, aur debug karte waqt
# exact run ka trace mile.
# ------------------------------------------------------------

LOG_FILE = f"{datetime.now().strftime('%m_%d_%Y_%H_%M_%S')}.log"

logs_path = os.path.join(os.getcwd(), "logs")
os.makedirs(logs_path, exist_ok=True)

LOG_FILE_PATH = os.path.join(logs_path, LOG_FILE)

logging.basicConfig(
    filename=LOG_FILE_PATH,
    format="[ %(asctime)s ] %(lineno)d %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)

logger = logging.getLogger(__name__)


if __name__ == "__main__":
    logging.info("Logging has started.")
