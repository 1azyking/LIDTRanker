import os
import logging

def resolve_path(file_path: str, file_name: str =None) -> str:
    """
    Resolve and validate a file path for saving or loading files.

    This function ensures that the provided path is valid and, if a directory
    is given, appends the provided file name to it. It also validates that
    the directory exists or can be resolved properly.

    Args:
        file_path: str
            Either a full file path or a directory path.
        file_name: str, optional
            File name to append if `file_path` is a directory.

    Returns:
        str:
            The resolved absolute file path.

    Raises:
        ValueError:
            - If `file_path` is a directory but `file_name` is not provided.
            - If the parent directory of `file_path` does not exist.
    """
    if os.path.isdir(file_path):
        if not file_name:
            error_msg = "file_name must be provided"
            logging.error(error_msg)
            raise ValueError(error_msg)
        return os.path.join(file_path, file_name)

    parent_dir = os.path.dirname(file_path)
    if parent_dir == "" or os.path.isdir(parent_dir):
        return file_path

    error_msg = f"invalid path {file_path}"
    logging.error(error_msg)
    raise ValueError(error_msg)

def setup_logger(log_path: str | None = None):
    """
    Configure the global logging settings for the training or evaluation script.

    This function sets up both console and optional file logging.
    It ensures that all log messages are displayed in a consistent,
    readable format.

    Args:
        log_path: str | None, optional
            Path to the directory where the log file should be saved.
            If provided, a file named 'train.log' will be created or appended.

    Behavior:
        - Always logs to console (stdout).
        - Logs to file if `log_path` is provided.
        - Overwrites any existing logging configuration (`force=True`).
    """
    handlers = [logging.StreamHandler()]

    if log_path:
        log_file = resolve_path(log_path, "train.log")
        handlers.append(logging.FileHandler(log_file, mode="a"))

    logging.basicConfig(
        level=logging.INFO,
        format="[%(levelname)s] %(message)s",
        handlers=handlers,
        force=True,
    )