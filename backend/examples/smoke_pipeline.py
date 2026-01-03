from __future__ import annotations

import json
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.main import storage, train_model
from app.models.schemas import TrainRequest


def main() -> None:
    here = Path(__file__).resolve().parent
    df = pd.read_csv(here / "sample_student.csv")
    dictionary = json.loads((here / "sample_dictionary.json").read_text(encoding="utf-8"))

    ds_id = storage.new_id("ds")
    storage.save_dataset_df(ds_id, df)
    storage.save_dictionary(ds_id, dictionary)

    req = TrainRequest(
        dataset_id=ds_id,
        selected_features=["METACOG", "READMOT", "ANXTEST"],
    )
    resp = train_model(req)
    print("model_id:", resp.model_id)
    print("k:", resp.k)
    print("counts:", resp.counts_by_cluster)


if __name__ == "__main__":
    main()

