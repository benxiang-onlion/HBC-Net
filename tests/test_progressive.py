from __future__ import annotations

from torch import nn

from hbcnet.progressive import (
    DEFAULT_PROGRESSIVE_ENV,
    ProgressiveOptimizerController,
    manuscript_schedule,
    parse_progressive_schedule,
    stage_for_epoch,
)


class DummyHierarchyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        for name in (
            "encoder",
            "foreground_decoder",
            "foreground_head",
            "group_modulations",
            "group_decoder",
            "group_head",
            "leaf_modulations",
            "leaf_decoder",
            "leaf_head",
        ):
            setattr(self, name, nn.Linear(2, 2))


def module_is_trainable(module: nn.Module) -> bool:
    return all(parameter.requires_grad for parameter in module.parameters())


def test_schedule_matches_manuscript() -> None:
    schedule = manuscript_schedule()
    assert parse_progressive_schedule(DEFAULT_PROGRESSIVE_ENV) == schedule
    assert stage_for_epoch(1).name == "foreground"
    assert stage_for_epoch(11).name == "group"
    assert stage_for_epoch(41).name == "leaf"
    assert stage_for_epoch(51).name == "joint"
    assert stage_for_epoch(1000).learning_rate == 5e-5


def test_optimizer_is_rebuilt_at_stage_boundary() -> None:
    model = DummyHierarchyModel()
    controller = ProgressiveOptimizerController(model)
    stage1, optimizer1, rebuilt1 = controller.set_epoch(1)
    _, optimizer2, rebuilt2 = controller.set_epoch(2)
    stage2, optimizer3, rebuilt3 = controller.set_epoch(11)
    assert rebuilt1 is True
    assert rebuilt2 is False
    assert optimizer1 is optimizer2
    assert rebuilt3 is True
    assert optimizer3 is not optimizer1
    assert stage1.name == "foreground"
    assert stage2.name == "group"
    assert module_is_trainable(model.group_decoder)
    assert not module_is_trainable(model.leaf_decoder)
    assert optimizer3.param_groups[0]["weight_decay"] == 3e-5
