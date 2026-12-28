"""DeepSeek's routed experts alone, on public inputs (SPLIT.md). A toy on top of functions/exact, 27 Dec 2026.

A row is one use of an expert: an input n, the expert's number, its weight w, and the claimed output y.
    gate = min(W1 n, 10),  up = clamp(W3 n),  h = RN(w silu(gate) up),  y = RN(W2 h)
All sums are exact. n, the number, w and y are the stack "public", which the checker makes again from the values.
The gate is held to 10 from above, up to both sides of 10, as in DeepSeek.
ponytail: h isn't rounded to FP8 yet; that is one more kind of cell.
"""

from functions.exact.rules import *
import split.model  # its kinds of entries
from plan.tensors import flat, size

CARRY = 16  # the expert's number is 16 high + low, since a bf16 number has 8 bits


class Split(Exact):
    readers = READERS | {"y": ""}
    def describe(self):
        self.F.program.header["model"] = f"DeepSeek's routed experts, framed as {self.shape}"

    def rows(self, layer):
        d, n = self.D, self.N
        own = lambda x: (self.owner, self.E[1], x)
        experts = self.declare(f"experts{layer}", {f"layer{layer}/{key}": shape for key, shape in {
            "gate": (own(d), n), "up": (own(d), n), "down": (own(n), d)}.items()})
        public = self.declare(f"public{layer}", {f"public{layer}/{key}": shape for key, shape in {
            "n": (self.T, d), "y": (self.T, d), "small": (self.T, self.small)}.items()})
        return ({key.split("/")[-1]: w for key, w in stack.items()} for stack in (experts, public))

    def expert(self, layer):
        F, T, D, N, E = self.F, self.T, self.D, self.N, self.E
        w, p = self.rows(layer)
        F.fetch(w), F.fetch(p), F.wait(w), F.wait(p)
        p["small"].grid = split.model.W_GRID  # the checker refuses other numbers
        small = lambda i: p["small"].at({self.small: i})
        n = F.stored(self.prefix + "n", p["n"], (T, D), "bf16")
        F.call("split_copy", {}, {"in": p["n"]}, {"out": n})

        chosen = F.table(self.prefix + "chosen", T[1:3], E, T[3], {"on": 1}, hashed=True)
        self.sites.unhashed.append(chosen)
        F.exact(chosen.on.sum(E) - 1)
        F.exact((chosen.on * F.public(E, range(size(E)))).sum(E) - small(0) * CARRY - small(1))
        choice = F.buffer(self.prefix + "choice", "list", T)
        F.call("split_choice", {}, {"small": p["small"]}, {"choice": choice})
        F.call("ends_onehot", {"divisor": 1, "size": size(E)}, {"tokens": choice},
               {"table": chosen, "list": (where := F.buffer(self.prefix + "chosen_list", "list", T))})
        hot = chosen.on.hot(E, where).at({E[0]: self.owner})

        *signs, gate, neuron = self.table("neurons", ["split_either"] * 3 + ["split_gate", "split_neuron"], N, slots=0)
        ups = Sums(F, self.prefix + "ups", (T, N), "split_sums")
        G, U = ((n * hot * w[key]).sum(D, self.owner, E[1]) for key in ("gate", "up"))
        gates = Sums(F, self.prefix + "gates", (T, N), "split_sums")
        gate.equals(G)
        scale = sum(small(2 + i) for i in range(3))  # three bf16 numbers hold a float32
        over, high, low = signs
        up, ten = ups.equals(U, kept=True), split.model.LIMIT
        gate_sum = gates.equals(G, kept=True)
        for site, S in zip(signs, (ten - gate_sum, ten - up, ten + up)):
            site.equals(S)
        silu = gate.value * (1 - over.masked) + over.masked * split.model.top() * two(split.model.SILU_GRID)
        held = up * (1 - high.masked - low.masked) + ten * (high.masked - low.masked)
        h = self.stored(neuron, silu * held * scale)
        F.call("split_neurons", {}, {"in": n, "gate": w["gate"], "up": w["up"], "choice": choice, "small": p["small"]},
               gate.roles("gate_") | neuron.roles() | {role: x for i, site in enumerate(signs) for role, x in site.roles(f"sign{i}_").items()}
               | {"gate_sums": gates.buffers["distances"]} | {"up_sums": ups.buffers["distances"], "out": h})

        [out] = self.table("y", ["long_stream"], D)
        y = self.stored(out, (h * hot * w["down"]).sum(N, self.owner, E[1]))
        F.call("split_down", {}, {"in": h, "down": w["down"], "choice": choice}, out.roles() | {"out": y})
        F.exact(out.value - p["y"])
        self.due[1] += [chosen, w, p]  # after the copy of the neurons
        self.tick()

    def run(self):
        self.small = axes(small=8)
        for layer in range(self.config["layers"]):
            self.prefix = f"layer{layer}/"
            with self.F.tag(f"layer{layer}"):
                self.expert(layer)
        self.tick()
        return self.F
