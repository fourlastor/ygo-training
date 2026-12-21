import pytest

from ygo_training.config import (
    BOARD_REPRESENTATIONS,
    GAE_UNIT,
    GOLDEN_TRAINING_PROTOCOL,
    TrainerConfig,
)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("workers", 0),
        ("workers", 65),
        ("duels", 0),
        ("duels", 4097),
        ("learning_rate", 0.0),
        ("rollout_temperature", 0.0),
        ("duel_gae_lambda", -0.1),
        ("duel_gae_lambda", 1.1),
        ("board_representation", "unknown"),
        ("board_representation", "legacy-mean-pool"),
        ("entropy_coefficient", -0.1),
        ("target_kl", 0.0),
        ("learner_deck", ""),
        ("opponent_decks", []),
        ("imitation_only_updates", -1),
        ("teacher_imitation_decay_updates", -1),
        ("pool_threads", 0),
    ],
)
def test_trainer_config_rejects_invalid_values(field, value):
    with pytest.raises(ValueError):
        TrainerConfig(**{field: value})


def test_outcome_only_credit_assignment_defaults_to_full_trace():
    assert TrainerConfig().duel_gae_lambda == 1.0


def test_transactions_are_the_only_gae_unit():
    assert GAE_UNIT == "transactions"
    with pytest.raises(TypeError):
        TrainerConfig(gae_unit="causal-transaction")


def test_every_board_representation_is_explicit():
    assert BOARD_REPRESENTATIONS == ("mean-pool", "individual-tokens", "attended-mean")
    assert TrainerConfig().board_representation == "mean-pool"
    for representation in BOARD_REPRESENTATIONS:
        assert TrainerConfig(board_representation=representation).board_representation == (
            representation
        )


def test_duel_count_must_cover_every_worker():
    with pytest.raises(ValueError, match="duels must be at least workers"):
        TrainerConfig(workers=4, duels=3)
    assert TrainerConfig(workers=4, duels=4).duels == 4


def test_an_update_may_play_more_than_a_thousand_duels():
    # Twice the batches' 520, for whether several machines could share a run.
    assert TrainerConfig(duels=1040).duels == 1040
    assert TrainerConfig(duels=4096).duels == 4096


def test_the_cli_defaults_are_recorded():
    assert GOLDEN_TRAINING_PROTOCOL.workers == 16
    assert GOLDEN_TRAINING_PROTOCOL.duels == 512
    assert GOLDEN_TRAINING_PROTOCOL.ppo_epochs == 1
    assert GOLDEN_TRAINING_PROTOCOL.minibatch == 256
    assert GOLDEN_TRAINING_PROTOCOL.learning_rate == pytest.approx(3e-4)
    assert GOLDEN_TRAINING_PROTOCOL.duel_gae_lambda == pytest.approx(0.95)


def test_the_learner_meets_every_other_deck_unless_told():
    assert TrainerConfig().opponent_decks is None
    assert TrainerConfig(opponent_decks=["monarch"]).opponent_decks == ["monarch"]


def test_imitation_only_updates_and_teacher_imitation_are_mutually_exclusive():
    with pytest.raises(ValueError, match="mutually exclusive"):
        TrainerConfig(imitation_only_updates=2, teacher_imitation_weight=0.1)
    assert TrainerConfig(imitation_only_updates=2).imitation_only_updates == 2
    assert TrainerConfig(teacher_imitation_weight=0.1).teacher_imitation_weight == 0.1


def test_a_zero_policy_weight_needs_teacher_labels():
    with pytest.raises(ValueError, match="requires teacher imitation or distillation"):
        TrainerConfig(policy_loss_weight=0.0)
    dagger = TrainerConfig(policy_loss_weight=0.0, teacher_imitation_weight=1.0)
    assert dagger.policy_loss_weight == 0.0


def test_a_zero_policy_weight_may_distil_alone():
    distilled = TrainerConfig(
        policy_loss_weight=0.0,
        learner_decks=["blackwing", "lightsworn"],
        opponent_decks=["blackwing", "lightsworn"],
        distill_reference="start.pt",
        distill_weight=1.0,
        distill_decks=["blackwing", "lightsworn"],
        distill_teachers=["champion.pt"],
        distill_teacher_decks=[["blackwing"]],
    )
    assert distilled.policy_loss_weight == 0.0 and distilled.distill_weight == 1.0


def test_thinned_labels_need_teacher_imitation():
    with pytest.raises(ValueError, match="requires teacher imitation"):
        TrainerConfig(teacher_label_fraction=0.5)
    with pytest.raises(ValueError, match="above 0"):
        TrainerConfig(teacher_imitation_weight=0.1, teacher_label_fraction=0.0)
    thinned = TrainerConfig(teacher_imitation_weight=0.1, teacher_label_fraction=0.5)
    assert thinned.teacher_label_fraction == 0.5


def test_imitation_value_weight_needs_imitation_only_updates():
    with pytest.raises(ValueError, match="imitation-only"):
        TrainerConfig(imitation_value_weight=0.5)
    with pytest.raises(ValueError, match="non-negative"):
        TrainerConfig(imitation_only_updates=1, imitation_value_weight=-1.0)
    assert TrainerConfig(imitation_only_updates=1, imitation_value_weight=0.5)


def test_a_checkpoint_is_imitated_only_in_imitation_updates():
    with pytest.raises(ValueError, match="requires imitation-only updates"):
        TrainerConfig(imitation_teacher="model.pt", pool_threads=1)
    with pytest.raises(ValueError, match="choice"):
        TrainerConfig(
            imitation_only_updates=1,
            imitation_teacher="model.pt",
            imitation_teacher_targets="logits",
            pool_threads=1,
        )
    with pytest.raises(ValueError, match="requires an imitation_teacher"):
        TrainerConfig(imitation_only_updates=1, imitation_teacher_targets="distribution")
    config = TrainerConfig(imitation_only_updates=1, imitation_teacher="model.pt", pool_threads=1)
    assert config.imitation_teacher_targets == "choice"
    assert TrainerConfig().imitation_teacher is None


def test_a_learner_of_several_decks_imitates_a_checkpoint_for_each_of_them():
    several = {
        "opponent_decks": ["burn"],
        "learner_decks": ["blackwing", "cyber"],
        "imitation_only_updates": 1,
        "pool_threads": 1,
    }
    teachers = {"blackwing": "a.pt", "cyber": "b.pt"}
    config = TrainerConfig(imitation_teachers=teachers, **several)
    assert (config.imitation_teacher, config.teachers) == (None, teachers)
    for wrong in ({"blackwing": "a.pt"}, {**teachers, "burn": "c.pt"}, {**teachers, "cyber": ""}):
        with pytest.raises(ValueError, match="for each learner deck"):
            TrainerConfig(imitation_teachers=wrong, **several)
    # One checkpoint teaches every deck of a learner of several.
    one = TrainerConfig(imitation_teacher="a.pt", **several)
    assert one.teachers == {"blackwing": "a.pt", "cyber": "a.pt"}
    with pytest.raises(ValueError, match="requires imitation-only updates"):
        TrainerConfig(imitation_teachers=teachers, **{**several, "imitation_only_updates": 0})
    # A learner of one deck names its teacher either way, and not both.
    alone = {"imitation_only_updates": 1, "pool_threads": 1}
    assert TrainerConfig(imitation_teacher="a.pt", **alone).teachers == {"blackwing": "a.pt"}
    assert TrainerConfig(imitation_teachers={"blackwing": "a.pt"}, **alone).teachers == {
        "blackwing": "a.pt"
    }
    with pytest.raises(ValueError, match="mutually exclusive"):
        TrainerConfig(imitation_teacher="a.pt", imitation_teachers={"blackwing": "a.pt"}, **alone)
    assert TrainerConfig().teachers == {}


def test_the_weights_of_duels_against_itself_name_pairs_of_the_learners_decks():
    several = {
        "duels": 8,
        "self_play_duels": 4,
        "pool_threads": 1,
        "opponent_decks": ["burn"],
        "learner_decks": ["blackwing", "cyber"],
    }
    weights = {"blackwing>cyber": 2.0, "cyber>cyber": 0.0}
    config = TrainerConfig(self_play_weights=weights, **several)
    assert config.pair_weights == {("blackwing", "cyber"): 2.0, ("cyber", "cyber"): 0.0}
    assert TrainerConfig(**several).pair_weights is None
    for wrong, told in (
        ({"blackwing>burn": 1.0}, "pairs of the learner's decks"),
        ({"blackwing-cyber": 1.0}, "pairs of the learner's decks"),
        ({"blackwing>cyber": -1.0}, "not below zero"),
        ({"blackwing>cyber": 0.0}, "not all zero"),
    ):
        with pytest.raises(ValueError, match=told):
            TrainerConfig(self_play_weights=wrong, **several)
    with pytest.raises(ValueError, match="one or the other"):
        TrainerConfig(self_play_weights=weights, self_play_pairs="mirrors", **several)
    with pytest.raises(ValueError, match="duels against itself of several decks"):
        TrainerConfig(self_play_weights=weights, **{**several, "self_play_duels": 0})


def test_a_learner_of_several_decks_plays_against_named_opponents():
    several = {"learner_decks": ["blackwing", "monarch"]}
    with pytest.raises(ValueError, match="require opponent_decks"):
        TrainerConfig(pool_threads=1, **several)
    with pytest.raises(ValueError, match="first of learner_decks"):
        TrainerConfig(pool_threads=1, opponent_decks=["burn"], learner_decks=["monarch", "burn"])
    with pytest.raises(ValueError, match="each once"):
        TrainerConfig(learner_decks=["blackwing", "blackwing"])
    with pytest.raises(ValueError, match="each once"):
        TrainerConfig(learner_decks=[])
    taught = TrainerConfig(
        pool_threads=1,
        opponent_decks=["burn"],
        imitation_only_updates=1,
        imitation_teacher="model.pt",
        **several,
    )
    assert taught.teachers == {"blackwing": "model.pt", "monarch": "model.pt"}
    config = TrainerConfig(pool_threads=1, opponent_decks=["burn"], **several)
    assert config.learners == ["blackwing", "monarch"]
    assert TrainerConfig(learner_deck="monarch").learners == ["monarch"]
    assert TrainerConfig(learner_decks=["blackwing"]).learners == ["blackwing"]


def test_a_network_in_the_other_seat_plays_some_of_an_updates_duels():
    """Duels against itself and against a held checkpoint are of an update's
    duels.  A held checkpoint plays one deck; against itself a learner plays
    as many as it has."""
    with pytest.raises(ValueError, match="requires an opponent_checkpoint"):
        TrainerConfig(duels=8, opponent_checkpoint_duels=4, pool_threads=1)
    with pytest.raises(ValueError, match="at most duels"):
        TrainerConfig(duels=8, self_play_duels=9, pool_threads=1)
    with pytest.raises(ValueError, match="at most duels"):
        TrainerConfig(
            duels=8,
            self_play_duels=5,
            opponent_checkpoint="model.pt",
            opponent_checkpoint_duels=4,
            pool_threads=1,
        )
    with pytest.raises(ValueError, match="must not be negative"):
        TrainerConfig(duels=8, self_play_duels=-1, pool_threads=1)
    several = {"opponent_decks": ["burn"], "learner_decks": ["blackwing", "monarch"]}
    with pytest.raises(ValueError, match="a checkpoint in the other seat plays one learner deck"):
        TrainerConfig(duels=8, opponent_checkpoint="model.pt", pool_threads=1, **several)
    with pytest.raises(ValueError, match="a checkpoint in the other seat plays one learner deck"):
        TrainerConfig(
            duels=8,
            self_play_duels=4,
            opponent_checkpoint="model.pt",
            opponent_checkpoint_duels=2,
            pool_threads=1,
            **several,
        )
    itself = TrainerConfig(duels=8, self_play_duels=4, pool_threads=1, **several)
    assert (itself.self_play_duels, itself.learners) == (4, ["blackwing", "monarch"])
    # Any two of its decks meet, each deck itself alone, or two different
    # decks alone, which a learner of one deck does not have.
    assert itself.self_play_pairs == "all"
    mirrored = TrainerConfig(
        duels=8, self_play_duels=4, self_play_pairs="mirrors", pool_threads=1, **several
    )
    assert mirrored.self_play_pairs == "mirrors"
    crossed = TrainerConfig(
        duels=8, self_play_duels=4, self_play_pairs="cross", pool_threads=1, **several
    )
    assert crossed.self_play_pairs == "cross"
    with pytest.raises(ValueError, match="two different decks"):
        TrainerConfig(duels=8, self_play_duels=4, self_play_pairs="cross", pool_threads=1)
    with pytest.raises(ValueError, match="self_play_pairs must be one of"):
        TrainerConfig(duels=8, self_play_duels=4, self_play_pairs="rings", pool_threads=1)
    with pytest.raises(ValueError, match="duels against itself: self_play_duels"):
        TrainerConfig(duels=8, self_play_pairs="mirrors", pool_threads=1, **several)
    # Every duel of an update may be against a network, and a checkpoint may
    # be held for the suite alone.
    whole = TrainerConfig(
        duels=8, opponent_checkpoint="model.pt", opponent_checkpoint_duels=8, pool_threads=1
    )
    assert (whole.self_play_duels, whole.opponent_checkpoint_duels) == (0, 8)
    assert (
        TrainerConfig(opponent_checkpoint="model.pt", pool_threads=1).opponent_checkpoint_duels == 0
    )
    plain = TrainerConfig()
    assert (plain.self_play_duels, plain.opponent_checkpoint, plain.opponent_checkpoint_duels) == (
        0,
        None,
        0,
    )


def test_a_held_network_in_the_duels_against_itself_needs_the_network_and_the_duels():
    with pytest.raises(ValueError, match="self_play_held"):
        TrainerConfig(device="cpu", self_play_held=True, self_play_duels=4)
    with pytest.raises(ValueError, match="self_play_held"):
        TrainerConfig(device="cpu", self_play_held=True, opponent_checkpoint="x.pt")


def test_searched_games_are_taught_beside_a_teachers_distribution_in_some_of_its_duels():
    """The searched games of a branch of an imitation (experiments/2026-12-19-search-taught-start.md):
    a teacher's distribution is their target, they are some of an update's duels and not all,
    each of them a duel against itself."""
    taught = {
        "learner_decks": ["blackwing", "monarch"],
        "opponent_decks": ["burn"],
        "imitation_only_updates": 10,
        "imitation_teacher": "model.pt",
        "imitation_teacher_targets": "distribution",
        "duels": 12,
        "self_play_duels": 12,
        "pool_threads": 1,
    }
    config = TrainerConfig(searched_games=["chunk-0.json"], searched_duels=2, **taught)
    assert (config.searched_weight, config.searched_lead) == (0.5, 0.02)
    with pytest.raises(ValueError, match="names the search's outputs"):
        TrainerConfig(searched_games=[], searched_duels=2, **taught)
    with pytest.raises(ValueError, match="distribution"):
        TrainerConfig(
            searched_games=["chunk-0.json"],
            searched_duels=2,
            **{**taught, "imitation_teacher_targets": "choice"},
        )
    for duels in (0, 12):
        with pytest.raises(ValueError, match="some of an update's duels"):
            TrainerConfig(searched_games=["chunk-0.json"], searched_duels=duels, **taught)
    with pytest.raises(ValueError, match="every duel is one"):
        TrainerConfig(
            searched_games=["chunk-0.json"], searched_duels=2, **{**taught, "self_play_duels": 6}
        )
    for weight in (0.0, 1.5):
        with pytest.raises(ValueError, match="searched_weight"):
            TrainerConfig(
                searched_games=["chunk-0.json"], searched_duels=2, searched_weight=weight, **taught
            )
    with pytest.raises(ValueError, match="searched_lead"):
        TrainerConfig(
            searched_games=["chunk-0.json"], searched_duels=2, searched_lead=-0.01, **taught
        )
    with pytest.raises(ValueError, match="requires searched_games"):
        TrainerConfig(searched_duels=2, **taught)
    # Gone through more than once, never less than once, and only where there are some.
    assert config.searched_passes == 1
    assert (
        TrainerConfig(
            searched_games=["chunk-0.json"], searched_duels=2, searched_passes=32, **taught
        ).searched_passes
        == 32
    )
    with pytest.raises(ValueError, match="searched_passes must be 1 or more"):
        TrainerConfig(searched_games=["chunk-0.json"], searched_duels=2, searched_passes=0, **taught)
    with pytest.raises(ValueError, match="searched_passes requires searched_games"):
        TrainerConfig(searched_passes=2, **taught)
