"""Networks kept off the card and brought to it in turns (`ygo_training.rotation`):
the same numbers and the same answers as networks the card keeps, nothing copied
back, and every one given back in the end."""

from __future__ import annotations

import copy

import pytest
import torch

from ygo_training.rotation import in_turns, kept_off_card, on_card

CARD = pytest.mark.skipif(not torch.cuda.is_available(), reason="networks are brought to a card")


class Small(torch.nn.Module):
    """A network with what a model holds: an LSTM, whose weights cuDNN lays out
    anew on a card, a weight two modules share, and buffers, one of them held
    by two modules."""

    def __init__(self, seed: int) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.cells = torch.nn.LSTM(6, 8, batch_first=True)
        self.first = torch.nn.Linear(8, 8)
        self.second = torch.nn.Linear(8, 8)
        self.second.weight = self.first.weight
        self.register_buffer("scale", torch.rand(8))
        self.register_buffer("hidden", torch.zeros(3, dtype=torch.bool), persistent=False)
        self.inner = torch.nn.Module()
        self.inner.register_buffer("scale", self.scale)

    def forward(self, steps: torch.Tensor) -> torch.Tensor:
        out, _ = self.cells(steps)
        last = out[:, -1]
        return self.second(torch.relu(self.first(last))) * self.inner.scale


def homes(network: torch.nn.Module) -> list[int]:
    return [value.data_ptr() for value in [*network.parameters(), *network.buffers()]]


def steps(device: str) -> torch.Tensor:
    torch.manual_seed(7)
    return torch.randn(5, 4, 6, device=device)


@CARD
def test_a_network_kept_off_the_card_is_one_buffer_of_pinned_memory():
    network = Small(1)
    before = copy.deepcopy(network.state_dict())
    kept = kept_off_card(network)
    assert kept is network
    tensors = [*network.parameters(), *network.buffers()]
    assert all(value.is_pinned() for value in tensors)
    assert len({value.untyped_storage().data_ptr() for value in tensors}) == 1
    # The shared weight and the shared buffer stay shared.
    assert network.second.weight is network.first.weight
    assert network.inner.scale.data_ptr() == network.scale.data_ptr()
    after = network.state_dict()
    assert after.keys() == before.keys()
    assert all(torch.equal(after[name], before[name]) for name in before)


@CARD
def test_a_network_brought_to_the_card_answers_there_and_is_given_back_without_a_copy():
    network = kept_off_card(Small(2))
    resident = copy.deepcopy(network).cuda()
    kept = homes(network)
    with on_card(network, "cuda"), torch.no_grad():
        assert all(value.is_cuda for value in [*network.parameters(), *network.buffers()])
        answered = network(steps("cuda"))
        expected = resident(steps("cuda"))
    assert torch.equal(answered, expected)
    assert homes(network) == kept
    assert all(value.is_pinned() for value in network.parameters())
    # A network the card keeps is not moved.
    with on_card(resident, "cuda"):
        pass
    assert all(value.is_cuda for value in resident.parameters())


@CARD
def test_networks_brought_in_turns_answer_as_those_the_card_keeps():
    kept = [kept_off_card(Small(seed)) for seed in (3, 4, 5)]
    resident = Small(6).cuda()
    listed = [kept[0], resident, None, kept[1], kept[2]]
    expected = [
        None if network is None else copy.deepcopy(network).cuda()(steps("cuda")).detach()
        for network in listed
    ]
    before = [homes(network) for network in kept]
    seen = []
    with torch.no_grad():
        for place, network in enumerate(in_turns(listed, "cuda")):
            assert network is listed[place]
            if network is None:
                seen.append(None)
                continue
            assert all(value.is_cuda for value in network.parameters())
            seen.append(network(steps("cuda")))
            # Two at most kept off the card are on it at once: this one and the next.
            if place == 0:
                assert not next(kept[2].parameters()).is_cuda
    for answered, wanted in zip(seen, expected, strict=True):
        assert (answered is None and wanted is None) or torch.equal(answered, wanted)
    assert [homes(network) for network in kept] == before
    assert all(value.is_cuda for value in resident.parameters())


@CARD
def test_a_turn_not_taken_leaves_no_network_on_the_card():
    kept = [kept_off_card(Small(seed)) for seed in (7, 8, 9)]
    before = [homes(network) for network in kept]
    turns = in_turns(kept, "cuda")
    first = next(turns)
    assert next(first.parameters()).is_cuda
    turns.close()
    assert [homes(network) for network in kept] == before


@CARD
def test_a_network_kept_off_the_card_takes_one_turn():
    network = kept_off_card(Small(10))
    with pytest.raises(ValueError, match="one turn"):
        next(in_turns([network, network], "cuda"))


def test_on_the_processor_networks_are_given_as_they_are():
    networks = [Small(11), None, Small(12)]
    before = [None if network is None else homes(network) for network in networks]
    for place, network in enumerate(in_turns(networks, "cpu")):
        assert network is networks[place]
    assert [None if network is None else homes(network) for network in networks] == before
