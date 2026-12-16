"""One independent scheduler process per installation, separate from HTTP workers."""
import logging
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from . import actuator
from .mpc import STEP, key, latest, publish, Unavailable

log = logging.getLogger("mpc")


def update(hp):
    try:
        try:
            if "summary" not in latest(hp):
                raise Unavailable("Refresh prior API version")
            return
        except (Unavailable, ValueError):
            pass
        result = publish(hp)
        log.info("HP %d advisory valid until %s", hp, result["valid_until"])
    except Unavailable as exc:
        log.warning("HP %d unavailable: %s", hp, exc)
    except Exception as exc:
        log.error("HP %d update failed: %s", hp, type(exc).__name__)


def main():
    logging.basicConfig(level=logging.INFO)
    key()
    with ThreadPoolExecutor(max_workers=3) as pool:
        while True:
            list(pool.map(update, (2, 3, 4)))
            actuator.run_all()
            now = pd.Timestamp.now(tz="UTC")
            # Retry missing slots and late meter publications without repeating successful work.
            slot = now.floor("15min")
            retry = 15. if (now-slot).total_seconds() < 90 else 120.
            time.sleep(min(retry, (slot+STEP-now).total_seconds()+1))


if __name__ == "__main__":
    main()
