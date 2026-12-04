"""Install and verify the frozen model files used by LIDTRanker."""
import hashlib
from importlib.resources import files
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tarfile
from tempfile import TemporaryDirectory
from urllib.parse import urlparse
from urllib.request import urlopen


def default_model_dir():
    override = os.environ.get("LIDTRANKER_MODEL_DIR")
    if override:
        return Path(override).expanduser()
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return cache / "lidtranker" / "v0.1.0"


def _manifest():
    return json.loads(files("lidtranker").joinpath("model_manifest.json").read_text())


def _check_file(path, digest, algorithm="sha256"):
    if not path.is_file():
        raise ValueError(f"Missing model file: {path}")
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, algorithm).hexdigest()
    if actual != digest:
        raise ValueError(f"Checksum mismatch: {path}")


def _download(url, destination):
    if urlparse(url).scheme != "https":
        raise ValueError("Model downloads require an HTTPS URL.")
    with urlopen(url, timeout=60) as response, destination.open("wb") as stream:
        shutil.copyfileobj(response, stream)


def _copy_checkpoints(source, destination, checkpoints):
    destination.mkdir()
    if source.is_dir():
        directory = source / "weights" / "ensemble"
        for name in checkpoints:
            path = directory / name
            if not path.is_file():
                raise ValueError(f"Missing checkpoint in archive: {path}")
            shutil.copyfile(path, destination / name)
        return
    with tarfile.open(source, "r:*") as archive:
        copied = set()
        for member in archive:
            path = PurePosixPath(member.name)
            if path.parts[-3:-1] != ("weights", "ensemble") or path.name not in checkpoints:
                continue
            if not member.isfile() or path.name in copied:
                raise ValueError(f"Unexpected checkpoint member: {member.name}")
            with archive.extractfile(member) as stream, (destination / path.name).open("wb") as target:
                shutil.copyfileobj(stream, target)
            copied.add(path.name)
        if copied != set(checkpoints):
            raise ValueError("The archive does not contain the complete paper ensemble.")


def install_models(model_dir, archive=None, encoder=True):
    """Populate a model directory from a data archive and the public ALIGNN model."""
    model_dir = Path(model_dir).expanduser()
    model_dir.mkdir(parents=True, exist_ok=True)
    manifest = _manifest()
    checkpoints = {entry["file"]: entry["sha256"] for entry in manifest["ensemble_checkpoints"]}
    stored_ensemble = model_dir / "ensemble"
    stored_encoder = model_dir / "encoder.zip"

    with TemporaryDirectory(prefix="download-", dir=model_dir) as directory:
        work = Path(directory)
        if stored_ensemble.exists():
            for name, digest in checkpoints.items():
                _check_file(stored_ensemble / name, digest)
        else:
            if archive is None:
                raise ValueError("Use --archive with the LIDTRanker data-and-weights archive.")
            if urlparse(str(archive)).scheme == "https":
                source = work / "archive.tar.gz"
                _download(archive, source)
            else:
                source = Path(archive).expanduser()
            pending = work / "ensemble"
            _copy_checkpoints(source, pending, checkpoints)
            for name, digest in checkpoints.items():
                _check_file(pending / name, digest)
            pending.rename(stored_ensemble)

        if encoder:
            specification = manifest["alignn_encoder"]
            digest = specification["sha256"]
            if stored_encoder.exists():
                _check_file(stored_encoder, digest)
            else:
                pending = work / "encoder.zip"
                errors = []
                for url in specification["urls"]:
                    try:
                        _download(url, pending)
                        _check_file(pending, digest)
                        pending.rename(stored_encoder)
                        break
                    except (OSError, ValueError) as exc:
                        errors.append(f"{url}: {exc}")
                else:
                    raise ValueError("Could not install the verified ALIGNN model. " + "; ".join(errors))
    return model_dir


def model_files(model_dir, *, encoder):
    """Return installed paths or give the setup command."""
    model_dir = Path(model_dir).expanduser()
    ensemble = model_dir / "ensemble"
    encoder_zip = model_dir / "encoder.zip"
    if not ensemble.is_dir() or (encoder and not encoder_zip.is_file()):
        raise ValueError(f"Model files are missing in {model_dir}. Run lidtranker download-models first.")
    return ensemble, encoder_zip
