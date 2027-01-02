"""Declarative ensemble inputs. Importable on a scoring node without torch."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, PositiveInt, model_validator


class Section(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class DataSelection(Section):
    name: str
    split: str
    train: str
    validation: str
    test: str
    labels: Literal["direct", "propagated"]
    vocabulary: Literal["paper"]
    ontology: str
    relations: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def distinct(self):
        if len({self.train, self.validation, self.test}) != 3:
            raise ValueError("Training, validation and test folds must differ")
        return self


class Network(Section):
    featurizer: dict[str, Any]
    encoder: dict[str, Any]
    scorer: dict[str, Any]
    loss: dict[str, Any]
    regularizer_weight: float = Field(ge=0)
    trainer: dict[str, Any]

    @model_validator(mode="after")
    def validate_parts(self):
        for name in ("featurizer", "encoder", "scorer", "loss"):
            if not isinstance(getattr(self, name).get("name"), str):
                raise ValueError(f"Missing registered {name} name")
        trainer = self.trainer
        if "regularizer_weight" in trainer:
            raise ValueError("Set regularizer_weight on network, not trainer")
        if "seed" in trainer or trainer.get("valid_fraction", 0) != 0:
            raise ValueError("Use the ensemble seeds and explicit validation fold")
        if (
            not isinstance(trainer.get("early_stopping"), dict)
            or trainer["early_stopping"].get("metric") != "val_loss"
        ):
            raise ValueError("Member selection needs val_loss")
        if any(type(trainer.get(k)) is not int or trainer[k] < 1 for k in ("epochs", "batch_size")):
            raise ValueError("Positive batch size and epoch count required")
        return self


class Ensemble(Section):
    seeds: list[NonNegativeInt] = Field(min_length=1)
    select: Literal["lowest_validation_loss"]
    keep: PositiveInt
    combine: Literal["mean", "min", "max"]
    propagation: Literal["max_per_member", "max_after_combination", "none"]

    @model_validator(mode="after")
    def validate_members(self):
        if self.keep > len(self.seeds) or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("Specify distinct seeds and select at most the number trained")
        return self


class Evaluation(Section):
    metrics: list[Literal["fmax", "smin", "aupr", "auc"]] = Field(min_length=1)
    score_floor: float = Field(ge=0, le=1)
    batch_size: PositiveInt

    @model_validator(mode="after")
    def unique_metrics(self):
        if len(set(self.metrics)) != len(self.metrics):
            raise ValueError("DeepGO-SE evaluation metrics must be unique")
        return self
