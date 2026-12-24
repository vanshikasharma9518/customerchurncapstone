
import os
import logging
from logger import log_info, log_error

def test_log_info():
    log_info("Test information message")
    assert os.path.exists("logs/project.log")

def test_log_error():
    log_error("Test error message")
    assert os.path.exists("logs/project.log")
