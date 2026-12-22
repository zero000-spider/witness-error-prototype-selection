"""Load frozen project data and UCI archives without allowing data-set substitution."""

import hashlib
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
from sklearn.model_selection import GroupShuffleSplit


ROOT = Path(__file__).resolve().parent
FORMAL = ROOT.parent / "C1_Formal"
sys.path.insert(0, str(FORMAL))
from runner import SEEDS, prepared, same_rows

E1 = ("optdigits", "satimage", "letter", "segment", "avila", "spambase", "drybean")
E2 = ("har", "htru2")
DOWNLOADS = {
    "har": "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip",
    "htru2": "https://archive.ics.uci.edu/static/public/372/htru2.zip",
}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def numpy_scalar(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Not JSON serializable: {type(value).__name__}")


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=numpy_scalar) + "\n", encoding="utf-8")
    temporary.replace(path)


def source_file(name):
    return ROOT / "data" / (name + ".zip")


def har_source(path):
    with ZipFile(path) as downloaded:
        inner = [n for n in downloaded.namelist() if n.lower().endswith(".zip")]
        if inner:
            with ZipFile(io.BytesIO(downloaded.read(inner[0]))) as zipped:
                return read_har(zipped)
        return read_har(downloaded)


def read_har(zipped):
    def array(relative, dtype):
        suffix = [name for name in zipped.namelist() if name == relative or name.endswith("/" + relative)]
        if len(suffix) != 1:
            raise ValueError(f"Missing or ambiguous HAR member: {relative}")
        return np.loadtxt(zipped.open(suffix[0]), dtype=dtype)

    train = array("train/X_train.txt", float)
    test = array("test/X_test.txt", float)
    y = array("train/y_train.txt", int).astype(str)
    truth = array("test/y_test.txt", int).astype(str)
    subject = array("train/subject_train.txt", int)
    test_subject = array("test/subject_test.txt", int)
    assert train.shape == (7352, 561) and test.shape == (2947, 561)
    assert len(np.unique(np.r_[subject, test_subject])) == 30
    assert len(np.unique(y)) == len(np.unique(truth)) == 6
    assert not np.intersect1d(subject, test_subject).size
    return train, y, test, truth, subject, test_subject, np.arange(len(train)), np.arange(len(test))


def htru_source(path):
    with ZipFile(path) as zipped:
        csvs = [n for n in zipped.namelist() if n.lower().endswith("htru_2.csv")]
        if len(csvs) != 1:
            raise ValueError("Unexpected HTRU2 archive")
        # UCI's HTRU2 release uses carriage returns without line feeds.
        matrix = np.loadtxt(zipped.read(csvs[0]).splitlines(), delimiter=",")
    assert matrix.shape == (17898, 9) and (matrix[:, -1] == 1).sum() == 1639
    x, y = matrix[:, :-1], matrix[:, -1].astype(int).astype(str)
    groups = np.unique(x, axis=0, return_inverse=True)[1]
    outer_train, outer_test = next(GroupShuffleSplit(
        n_splits=1, test_size=.30, random_state=372
    ).split(x, groups=groups))
    return x[outer_train], y[outer_train], x[outer_test], y[outer_test], +        groups[outer_train], groups[outer_test], outer_train, outer_test


def new_outer(name):
    path = source_file(name)
    loader = {"har": har_source, "htru2": htru_source}[name]
    x, y, test, truth, groups, test_groups, train_ids, test_ids = loader(path)
    assert np.isfinite(x).all() and np.isfinite(test).all()
    assert not same_rows(x, test)
    assert not np.intersect1d(groups, test_groups).size
    assert np.array_equal(np.unique(y), np.unique(truth))
    return x, y, test, truth, groups, test_groups, train_ids, test_ids


def prepare_new(output):
    partitions = output / "splits"
    partitions.mkdir(parents=True, exist_ok=True)
    manifest = {"archive": {}, "splits": {}}
    for name in E2:
        outer = new_outer(name)
        x, y, test, truth, groups, test_groups, train_ids, test_ids = outer
        file = source_file(name)
        manifest["archive"][name] = {
            "source_url": DOWNLOADS[name], "file": file.name, "bytes": file.stat().st_size,
            "sha256": sha(file), "train_shape": x.shape, "test_shape": test.shape,
            "train_groups": len(np.unique(groups)), "test_groups": len(np.unique(test_groups)),
        }
        for seed in SEEDS:
            pool, witness = next(GroupShuffleSplit(
                n_splits=1, test_size=.25, random_state=seed
            ).split(x, groups=groups))
            assert not np.intersect1d(groups[pool], groups[witness]).size
            assert not same_rows(x[pool], x[witness])
            assert np.array_equal(np.unique(y[pool]), np.unique(y))
            assert np.array_equal(np.unique(y[witness]), np.unique(y))
            key = f"{name}_{seed}"
            path = partitions / (key + ".npz")
            np.savez_compressed(path, pool=pool, witness=witness,
                                train_ids=train_ids, test_ids=test_ids)
            manifest["splits"][key] = {
                "file_hash": sha(path), "pool_rows": len(pool), "witness_rows": len(witness),
                "pool_groups": len(np.unique(groups[pool])), "witness_groups": len(np.unique(groups[witness])),
            }
    return manifest


def read_case(name, seed, output):
    if name in E1:
        x, y, test, truth, _ = prepared(name)
        with np.load(FORMAL / "results/splits" / f"{name}_{seed}.npz") as lock:
            digest = hashlib.sha256(test.tobytes() + truth.tobytes()).hexdigest()
            assert digest == str(lock["test_key"])
            return x, y, test, truth, lock["pool_ids"], lock["witness_ids"]
    x, y, test, truth, _, _, train_ids, test_ids = new_outer(name)
    with np.load(output / "splits" / f"{name}_{seed}.npz") as lock:
        assert np.array_equal(train_ids, lock["train_ids"]) and np.array_equal(test_ids, lock["test_ids"])
        return x, y, test, truth, lock["pool"], lock["witness"]
