"""Ask a released network for its choice, with ONNX Runtime alone (docs/using-a-network.md).

    pip install numpy onnxruntime
    python ask_network.py gen-3-preview-2.onnx decisions.json

Nothing of this repository is needed: the file of decisions holds the network's inputs, and
what should come out, so that a program of your own can be held to the same numbers.
"""

import json
import sys

import numpy as np
import onnxruntime


def ask(session, inputs):
    """Each choice's chance, and the chance the seat gives itself of winning the duel."""
    logits, value = session.run(["logits", "value"], inputs)
    weights = np.exp(logits[0] - logits[0].max())
    return logits[0], weights / weights.sum(), float(value[0]), (float(value[0]) + 1) / 2


def main():
    network, decisions = sys.argv[1:3]
    session = onnxruntime.InferenceSession(network, providers=["CPUExecutionProvider"])
    with open(decisions, encoding="utf-8") as file:
        examples = json.load(file)["decisions"]
    for example in examples:
        inputs = {
            name: np.array(array["values"], dtype=array["type"]).reshape(array["shape"])
            for name, array in example["inputs"].items()
        }
        logits, chances, value, winning = ask(session, inputs)
        print(f"{example['about']} (it gives itself {winning:.0%} to win)")
        for said, chance in sorted(zip(example["choices"], chances), key=lambda pair: -pair[1]):
            print(f"  {chance:6.1%}  {said}")
        close = np.allclose(logits, example["logits"], atol=1e-3)
        assert close and abs(value - example["value"]) < 1e-3, "not what the network answers"
    print("all as the network answers them")


if __name__ == "__main__":
    main()
