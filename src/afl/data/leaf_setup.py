"""Bootstrap automatique des datasets LEAF."""
from __future__ import annotations

import os
import shutil
import subprocess
import zipfile
from typing import Optional


LEAF_REPO_URL = "https://github.com/TalwalkarLab/leaf.git"


def _run(cmd: list[str], cwd: Optional[str] = None) -> None:
    subprocess.run(cmd, cwd=cwd, check=True)


def _workspace_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


def _default_leaf_repo_root(cfg: dict) -> str:
    data_root = os.path.abspath(str(cfg["data"].get("root", "./data")))
    return os.path.join(data_root, "leaf_repo")


def _dataset_dir(repo_root: str, dataset_name: str) -> str:
    return os.path.join(repo_root, "data", dataset_name)


def _leaf_data_dir(repo_root: str, dataset_name: str) -> str:
    return os.path.join(_dataset_dir(repo_root, dataset_name), "data")


def _split_has_json(split_dir: str) -> bool:
    if not os.path.isdir(split_dir):
        return False
    return any(name.endswith(".json") for name in os.listdir(split_dir))


def _has_ready_leaf_split(repo_root: str, dataset_name: str) -> bool:
    data_dir = _leaf_data_dir(repo_root, dataset_name)
    return (
        _split_has_json(os.path.join(data_dir, "train"))
        and _split_has_json(os.path.join(data_dir, "test"))
    )


def _clone_leaf_repo(repo_root: str) -> None:
    parent = os.path.dirname(repo_root)
    os.makedirs(parent, exist_ok=True)
    if os.path.isdir(os.path.join(repo_root, ".git")):
        return
    if os.path.exists(repo_root) and not os.listdir(repo_root):
        os.rmdir(repo_root)
    _run(["git", "clone", LEAF_REPO_URL, repo_root])


def _patch_leaf_femnist_pillow_compat(repo_root: str) -> None:
    target = os.path.join(
        _dataset_dir(repo_root, "femnist"),
        "preprocess",
        "data_to_json.py",
    )
    if not os.path.isfile(target):
        return

    with open(target, "r", encoding="utf-8") as f:
        content = f.read()

    if "Image.ANTIALIAS" not in content:
        return

    patched = content.replace(
        "Image.ANTIALIAS",
        "getattr(getattr(Image, 'Resampling', Image), 'LANCZOS')",
    )
    with open(target, "w", encoding="utf-8") as f:
        f.write(patched)


def _celeba_raw_files_present(repo_root: str) -> bool:
    raw_dir = os.path.join(_dataset_dir(repo_root, "celeba"), "data", "raw")
    return (
        os.path.isdir(os.path.join(raw_dir, "img_align_celeba"))
        and os.path.isfile(os.path.join(raw_dir, "list_attr_celeba.txt"))
        and os.path.isfile(os.path.join(raw_dir, "identity_CelebA.txt"))
    )


def _femnist_raw_ready(repo_root: str) -> bool:
    raw_dir = os.path.join(_dataset_dir(repo_root, "femnist"), "data", "raw_data")
    return (
        os.path.isdir(os.path.join(raw_dir, "by_class"))
        and os.path.isdir(os.path.join(raw_dir, "by_write"))
    )


def _reset_leaf_dataset_data(repo_root: str, dataset_name: str, keep_raw_data: bool = False) -> None:
    data_dir = _leaf_data_dir(repo_root, dataset_name)
    targets = [
        "raw_data",
        "intermediate",
        "all_data",
        "sampled_data",
        "rem_user_data",
        "train",
        "test",
        "meta",
    ]
    if keep_raw_data:
        targets = [name for name in targets if name != "raw_data"]
    for name in targets:
        path = os.path.join(data_dir, name)
        if os.path.isdir(path):
            shutil.rmtree(path)


def _download_file_resumable(url: str, dest_path: str, retries: int) -> None:
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)

    curl = shutil.which("curl")
    if curl is not None:
        cmd = [
            curl,
            "-L",
            "--fail",
            "--retry",
            str(max(1, retries)),
            "--retry-all-errors",
            "--retry-delay",
            "5",
            "-C",
            "-",
            "-o",
            dest_path,
            url,
        ]
        _run(cmd)
    else:
        wget = shutil.which("wget")
        if wget is None:
            raise RuntimeError("`curl` ou `wget` est requis pour télécharger FEMNIST LEAF.")
        cmd = [
            wget,
            "-c",
            "--tries",
            str(max(1, retries)),
            "-O",
            dest_path,
            url,
        ]
        _run(cmd)

    if not os.path.isfile(dest_path) or os.path.getsize(dest_path) == 0:
        raise RuntimeError(f"Téléchargement incomplet ou vide: {dest_path}")


def _extract_zip(zip_path: str, target_dir: str) -> None:
    if os.path.isdir(target_dir):
        return

    unzip = shutil.which("unzip")
    if unzip is not None:
        _run([unzip, "-o", zip_path], cwd=os.path.dirname(zip_path))
    else:
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(os.path.dirname(zip_path))

    if not os.path.isdir(target_dir):
        raise RuntimeError(
            f"Extraction terminée mais dossier attendu introuvable: {target_dir}"
        )


def _prepare_femnist_raw_data(repo_root: str, cfg: dict) -> None:
    if _femnist_raw_ready(repo_root):
        return

    dc = cfg["data"]
    retries = int(dc.get("leaf_download_retries", 5))
    raw_dir = os.path.join(_dataset_dir(repo_root, "femnist"), "data", "raw_data")
    os.makedirs(raw_dir, exist_ok=True)

    downloads = {
        "by_class": "https://s3.amazonaws.com/nist-srd/SD19/by_class.zip",
        "by_write": "https://s3.amazonaws.com/nist-srd/SD19/by_write.zip",
    }

    for folder_name, url in downloads.items():
        target_dir = os.path.join(raw_dir, folder_name)
        if os.path.isdir(target_dir):
            continue

        zip_path = os.path.join(raw_dir, f"{folder_name}.zip")
        _download_file_resumable(url, zip_path, retries=retries)
        _extract_zip(zip_path, target_dir)

    if not _femnist_raw_ready(repo_root):
        raise RuntimeError(
            "FEMNIST brut incomplet après téléchargement/extraction. "
            "Les dossiers 'by_class' et 'by_write' sont requis."
        )


def _run_leaf_preprocess(repo_root: str, dataset_name: str, cfg: dict) -> None:
    dc = cfg["data"]
    sample_mode = "niid" if bool(dc.get("non_iid", True)) else "iid"
    sample_fraction = str(dc.get("leaf_sample_fraction", 1.0))
    min_samples_default = 0 if dataset_name == "femnist" else 5
    min_samples = str(dc.get("leaf_min_samples", min_samples_default))
    train_mode = str(dc.get("leaf_train_mode", "sample"))
    train_fraction = str(dc.get("leaf_train_fraction", 0.8))
    sample_seed = str(dc.get("leaf_sample_seed", cfg["simulation"].get("seed", 42)))
    split_seed = str(dc.get("leaf_split_seed", cfg["simulation"].get("seed", 42) + 1))
    iid_user_fraction = str(dc.get("leaf_iid_user_fraction", 1.0))

    preprocess_cmd = [
        "bash",
        "./preprocess.sh",
        "-s",
        sample_mode,
        "--sf",
        sample_fraction,
        "-k",
        min_samples,
        "-t",
        train_mode,
        "--tf",
        train_fraction,
        "--smplseed",
        sample_seed,
        "--spltseed",
        split_seed,
    ]
    if sample_mode == "iid":
        preprocess_cmd.extend(["--iu", iid_user_fraction])

    _run(preprocess_cmd, cwd=_dataset_dir(repo_root, dataset_name))


def ensure_leaf_dataset(cfg: dict, dataset_name: str) -> str:
    """Prépare les données LEAF si absentes et retourne le dossier data du dataset."""
    dc = cfg["data"]
    repo_root = os.path.abspath(str(dc.get("leaf_repo_root", _default_leaf_repo_root(cfg))))

    if _has_ready_leaf_split(repo_root, dataset_name):
        return _leaf_data_dir(repo_root, dataset_name)

    if shutil.which("git") is None:
        raise RuntimeError("`git` est requis pour télécharger automatiquement LEAF.")

    _clone_leaf_repo(repo_root)

    if dataset_name == "femnist":
        _patch_leaf_femnist_pillow_compat(repo_root)

    if dataset_name == "celeba" and not _celeba_raw_files_present(repo_root):
        raw_dir = os.path.join(_dataset_dir(repo_root, "celeba"), "data", "raw")
        raise FileNotFoundError(
            "Téléchargement automatique impossible pour CelebA sans les fichiers bruts requis par LEAF. "
            f"Placez `img_align_celeba/`, `list_attr_celeba.txt` et `identity_CelebA.txt` dans {raw_dir} "
            "puis relancez."
        )

    attempts = 2 if dataset_name == "femnist" else 1
    last_error = None
    for attempt in range(1, attempts + 1):
        try:
            if dataset_name == "femnist" and attempt > 1:
                _reset_leaf_dataset_data(repo_root, dataset_name, keep_raw_data=True)

            if dataset_name == "femnist":
                _prepare_femnist_raw_data(repo_root, cfg)

            _run_leaf_preprocess(repo_root, dataset_name, cfg)

            if dataset_name == "femnist" and not _femnist_raw_ready(repo_root):
                raise RuntimeError(
                    "LEAF FEMNIST n'a pas récupéré les répertoires 'by_class' et 'by_write' "
                    "dans raw_data (téléchargement incomplet probable)."
                )

            if _has_ready_leaf_split(repo_root, dataset_name):
                return _leaf_data_dir(repo_root, dataset_name)

            raise RuntimeError(
                "LEAF a terminé sans générer de JSON utilisables dans train/test."
            )
        except Exception as exc:
            last_error = exc

    raise RuntimeError(
        f"Échec de préparation LEAF pour '{dataset_name}' après {attempts} tentative(s). "
        f"Cause: {last_error}"
    )
