"""The twelve rules of `blackwing.py` that are arithmetic of the Battle Phase, alone: the damage
that ends the duel, the battle that cannot be won, and Kalut's 1,400 in both."""

import runpy
from pathlib import Path

_ALL = runpy.run_path(str(Path(__file__).with_name("blackwing.py")))
_KEPT = (
    "rule_0_notes",
    "rule_no_attack_that_can_only_lose",
    "rule_no_target_the_attacker_loses_to",
    "rule_attack_that_ends_the_duel",
    "rule_target_that_ends_the_duel",
    "rule_kalut_for_lethal",
    "rule_kalut_to_survive",
    "rule_answer_an_attack_that_ends_the_duel",
    "rule_kalut_kept",
    "rule_kalut_not_for_a_lost_battle",
    "rule_no_trap_on_an_attack_i_win",
    "rule_no_attack_again_into_stronger_monsters",
    "rule_shura_attacks_first",
)
# A ban's other answer is the likeliest that no ban refuses: here only these two bans stand.
_ALL["BANS"][:] = [
    refuses
    for refuses in _ALL["BANS"]
    if refuses.__name__ in ("_attack_that_can_only_lose", "_target_the_attacker_loses_to")
]
assert len(_ALL["BANS"]) == 2
# In the order blackwing.py asks them.
globals().update({name: rule for name, rule in _ALL.items() if name in _KEPT})
assert all(name in globals() for name in _KEPT)
