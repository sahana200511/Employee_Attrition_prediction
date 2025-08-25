import logging

def setup_logger():
    """Set up a basic logger for the application."""
    logger = logging.getLogger('employee_attrition')
    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler()
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    return logger
