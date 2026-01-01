"""
Logging Configuration
Setup logging for the application.
"""
import logging
import sys
from pathlib import Path
from datetime import datetime


def setup_logging(log_dir: str = None, level: int = logging.INFO) -> logging.Logger:
    """
    Setup application logging.

    Args:
        log_dir: Directory for log files. Uses current directory if None.
        level: Logging level.

    Returns:
        Root logger instance.
    """
    # Create logger
    logger = logging.getLogger("asr_dashboard")
    logger.setLevel(level)

    # Avoid duplicate handlers
    if logger.handlers:
        return logger

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_format = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%H:%M:%S'
    )
    console_handler.setFormatter(console_format)
    logger.addHandler(console_handler)

    # File handler (optional)
    if log_dir:
        log_path = Path(log_dir)
        log_path.mkdir(parents=True, exist_ok=True)

        log_file = log_path / f"asr_dashboard_{datetime.now().strftime('%Y%m%d')}.log"
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(logging.DEBUG)
        file_format = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s'
        )
        file_handler.setFormatter(file_format)
        logger.addHandler(file_handler)

    return logger


def get_logger(name: str = None) -> logging.Logger:
    """
    Get a logger instance.

    Args:
        name: Logger name. Uses module name if None.

    Returns:
        Logger instance.
    """
    if name:
        return logging.getLogger(f"asr_dashboard.{name}")
    return logging.getLogger("asr_dashboard")

