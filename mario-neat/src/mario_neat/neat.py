"""Port fiel a Python del algoritmo NEAT del script MarI/O de SethBling.

Estructura idéntica al Lua original: genes con innovación global, especiación
por distancia (disjuntos + pesos), mutaciones (punto, enlace, nodo, enable /
disable) y tasas de mutación adaptativas.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from . import config as C


# --------------------------------------------------------------------- datos
@dataclass
class Gene:
    into: int = 0
    out: int = 0
    weight: float = 0.0
    enabled: bool = True
    innovation: int = 0

    def copy(self) -> "Gene":
        return Gene(self.into, self.out, self.weight, self.enabled, self.innovation)


@dataclass
class Network:
    """Red compilada para evaluación rápida.

    `plan` es una lista ordenada de (neurona_salida, [(neurona_entrada, peso)]),
    con índices compactos 0..size-1 (las entradas ocupan 0..Inputs-1).
    """

    plan: List[Tuple[int, List[Tuple[int, float]]]] = field(default_factory=list)
    outputs: List[int] = field(default_factory=list)
    size: int = 0


@dataclass
class Genome:
    genes: List[Gene] = field(default_factory=list)
    fitness: float = 0.0
    adjusted_fitness: float = 0.0
    maxneuron: int = 0
    global_rank: int = 0
    mutation_rates: Dict[str, float] = field(default_factory=dict)
    network: Optional[Network] = None
    # estadísticas del último episodio (no forman parte del algoritmo)
    rightmost: int = 0
    frames: int = 0
    cleared: bool = False

    def __post_init__(self) -> None:
        if not self.mutation_rates:
            self.mutation_rates = {
                "connections": C.MutateConnectionsChance,
                "link": C.LinkMutationChance,
                "bias": C.BiasMutationChance,
                "node": C.NodeMutationChance,
                "enable": C.EnableMutationChance,
                "disable": C.DisableMutationChance,
                "step": C.StepSize,
            }

    def __getstate__(self):
        state = self.__dict__.copy()
        state["network"] = None  # no hace falta guardar la red compilada
        return state


@dataclass
class Species:
    top_fitness: float = 0.0
    staleness: int = 0
    genomes: List[Genome] = field(default_factory=list)
    average_fitness: float = 0.0


@dataclass
class Pool:
    species: List[Species] = field(default_factory=list)
    generation: int = 0
    innovation: int = C.Outputs
    max_fitness: float = 0.0
    best_ever: Optional[Genome] = None
    population: int = C.Population
    # histórico para las gráficas
    history: List[Dict[str, float]] = field(default_factory=list)


def new_innovation(pool: Pool) -> int:
    pool.innovation += 1
    return pool.innovation


# --------------------------------------------------------------- ciclo de vida
def basic_genome(pool: Pool) -> Genome:
    genome = Genome()
    genome.maxneuron = C.Inputs
    mutate(genome, pool)
    return genome


def copy_genome(genome: Genome) -> Genome:
    return Genome(
        genes=[g.copy() for g in genome.genes],
        maxneuron=genome.maxneuron,
        mutation_rates=dict(genome.mutation_rates),
    )


def crossover(g1: Genome, g2: Genome) -> Genome:
    if g2.fitness > g1.fitness:
        g1, g2 = g2, g1

    child = Genome()

    innovations2 = {g.innovation: g for g in g2.genes}
    for gene1 in g1.genes:
        gene2 = innovations2.get(gene1.innovation)
        if gene2 is not None and random.random() < 0.5 and gene2.enabled:
            child.genes.append(gene2.copy())
        else:
            child.genes.append(gene1.copy())

    child.maxneuron = max(g1.maxneuron, g2.maxneuron)
    child.mutation_rates = dict(g1.mutation_rates)
    return child


def add_to_species(pool: Pool, child: Genome) -> None:
    for species in pool.species:
        if same_species(child, species.genomes[0]):
            species.genomes.append(child)
            return
    new_species = Species(genomes=[child])
    pool.species.append(new_species)


def new_generation(pool: Pool) -> None:
    cull_species(pool, cut_to_one=False)
    rank_globally(pool)
    remove_stale_species(pool)
    rank_globally(pool)
    for species in pool.species:
        calculate_average_fitness(species)
    remove_weak_species(pool)

    total = total_average_fitness(pool)
    children: List[Genome] = []
    for species in pool.species:
        breed = math.floor(species.average_fitness / total * pool.population) - 1
        for _ in range(max(0, breed)):
            children.append(breed_child(species, pool))

    cull_species(pool, cut_to_one=True)
    while len(children) + len(pool.species) < pool.population:
        species = random.choice(pool.species)
        children.append(breed_child(species, pool))

    for child in children:
        add_to_species(pool, child)

    pool.generation += 1


def breed_child(species: Species, pool: Pool) -> Genome:
    if random.random() < C.CrossoverChance:
        g1 = random.choice(species.genomes)
        g2 = random.choice(species.genomes)
        child = crossover(g1, g2)
    else:
        child = copy_genome(random.choice(species.genomes))
    mutate(child, pool)
    return child


# ------------------------------------------------------------------ mutaciones
def mutate(genome: Genome, pool: Pool) -> None:
    for mutation, rate in list(genome.mutation_rates.items()):
        if random.random() < 0.5:
            genome.mutation_rates[mutation] = 0.95 * rate
        else:
            genome.mutation_rates[mutation] = 1.05263 * rate

    if random.random() < genome.mutation_rates["connections"]:
        point_mutate(genome)

    _probabilistic(genome.mutation_rates["link"], lambda: link_mutate(genome, pool, False))
    _probabilistic(genome.mutation_rates["bias"], lambda: link_mutate(genome, pool, True))
    _probabilistic(genome.mutation_rates["node"], lambda: node_mutate(genome, pool))
    _probabilistic(genome.mutation_rates["enable"], lambda: enable_disable_mutate(genome, True))
    _probabilistic(genome.mutation_rates["disable"], lambda: enable_disable_mutate(genome, False))


def _probabilistic(p: float, fn) -> None:
    while p > 0:
        if random.random() < p:
            fn()
        p -= 1


def point_mutate(genome: Genome) -> None:
    step = genome.mutation_rates["step"]
    for gene in genome.genes:
        if random.random() < C.PerturbChance:
            gene.weight += random.random() * step * 2 - step
        else:
            gene.weight = random.random() * 4 - 2


def random_neuron(genes: List[Gene], non_input: bool) -> int:
    neurons = set()
    if not non_input:
        neurons.update(range(1, C.Inputs + 1))
    neurons.update(range(C.MaxNodes + 1, C.MaxNodes + C.Outputs + 1))
    for gene in genes:
        if (not non_input) or gene.into > C.Inputs:
            neurons.add(gene.into)
        if (not non_input) or gene.out > C.Inputs:
            neurons.add(gene.out)
    return random.choice(tuple(neurons))


def contains_link(genes: List[Gene], link: Gene) -> bool:
    return any(g.into == link.into and g.out == link.out for g in genes)


def link_mutate(genome: Genome, pool: Pool, force_bias: bool) -> None:
    neuron1 = random_neuron(genome.genes, False)
    neuron2 = random_neuron(genome.genes, True)

    new_link = Gene()
    if neuron1 <= C.Inputs and neuron2 <= C.Inputs:
        return
    if neuron2 <= C.Inputs:
        neuron1, neuron2 = neuron2, neuron1

    new_link.into = neuron1
    new_link.out = neuron2
    if force_bias:
        new_link.into = C.Inputs

    if contains_link(genome.genes, new_link):
        return
    new_link.innovation = new_innovation(pool)
    new_link.weight = random.random() * 4 - 2
    genome.genes.append(new_link)


def node_mutate(genome: Genome, pool: Pool) -> None:
    if not genome.genes:
        return
    genome.maxneuron += 1
    gene = random.choice(genome.genes)
    if not gene.enabled:
        return
    gene.enabled = False

    gene1 = gene.copy()
    gene1.out = genome.maxneuron
    gene1.weight = 1.0
    gene1.innovation = new_innovation(pool)
    gene1.enabled = True
    genome.genes.append(gene1)

    gene2 = gene.copy()
    gene2.into = genome.maxneuron
    gene2.innovation = new_innovation(pool)
    gene2.enabled = True
    genome.genes.append(gene2)


def enable_disable_mutate(genome: Genome, enable: bool) -> None:
    candidates = [g for g in genome.genes if g.enabled == (not enable)]
    if not candidates:
        return
    gene = random.choice(candidates)
    gene.enabled = not gene.enabled


# ---------------------------------------------------------------- especiación
def disjoint(genes1: List[Gene], genes2: List[Gene]) -> float:
    i1 = {g.innovation for g in genes1}
    i2 = {g.innovation for g in genes2}
    n = max(len(genes1), len(genes2))
    if n == 0:
        return 0.0
    d = sum(1 for g in genes1 if g.innovation not in i2)
    d += sum(1 for g in genes2 if g.innovation not in i1)
    return d / n


def weights(genes1: List[Gene], genes2: List[Gene]) -> float:
    i2 = {g.innovation: g for g in genes2}
    total = 0.0
    coincident = 0
    for gene in genes1:
        gene2 = i2.get(gene.innovation)
        if gene2 is not None:
            total += abs(gene.weight - gene2.weight)
            coincident += 1
    if coincident == 0:
        return 0.0
    return total / coincident


def same_species(genome1: Genome, genome2: Genome) -> bool:
    dd = C.DeltaDisjoint * disjoint(genome1.genes, genome2.genes)
    dw = C.DeltaWeights * weights(genome1.genes, genome2.genes)
    return dd + dw < C.DeltaThreshold


def rank_globally(pool: Pool) -> None:
    global_rank: List[Genome] = []
    for species in pool.species:
        global_rank.extend(species.genomes)
    global_rank.sort(key=lambda g: g.fitness)
    for i, genome in enumerate(global_rank, start=1):
        genome.global_rank = i


def calculate_average_fitness(species: Species) -> None:
    total = sum(g.global_rank for g in species.genomes)
    species.average_fitness = total / len(species.genomes) if species.genomes else 0.0


def total_average_fitness(pool: Pool) -> float:
    return sum(s.average_fitness for s in pool.species)


def cull_species(pool: Pool, cut_to_one: bool) -> None:
    for species in pool.species:
        species.genomes.sort(key=lambda g: g.fitness, reverse=True)
        remaining = 1 if cut_to_one else math.ceil(len(species.genomes) / 2)
        del species.genomes[remaining:]


def remove_stale_species(pool: Pool) -> None:
    survived = []
    for species in pool.species:
        species.genomes.sort(key=lambda g: g.fitness, reverse=True)
        if species.genomes[0].fitness > species.top_fitness:
            species.top_fitness = species.genomes[0].fitness
            species.staleness = 0
        else:
            species.staleness += 1
        if species.staleness < C.StaleSpecies or species.top_fitness >= pool.max_fitness:
            survived.append(species)
    pool.species = survived


def remove_weak_species(pool: Pool) -> None:
    survived = []
    total = total_average_fitness(pool)
    for species in pool.species:
        breed = math.floor(species.average_fitness / total * pool.population)
        if breed >= 1:
            survived.append(species)
    pool.species = survived


# --------------------------------------------------------------------- red NEAT
def sigmoid(x: float) -> float:
    # sin overflow: exp() con argumentos grandes explota en Python
    if x < -60.0:
        return -1.0
    if x > 60.0:
        return 1.0
    return 2.0 / (1.0 + math.exp(-4.9 * x)) - 1.0


def generate_network(genome: Genome) -> Network:
    """Compila el genoma a índices compactos para evaluar rápido."""
    genome.genes.sort(key=lambda g: g.out)

    index: Dict[int, int] = {i: i - 1 for i in range(1, C.Inputs + 1)}
    original: List[int] = [i for i in range(1, C.Inputs + 1)]
    incoming: Dict[int, List[Tuple[int, float]]] = {}
    size = C.Inputs

    for gene in genome.genes:
        if not gene.enabled:
            continue
        src = index.get(gene.into)
        if src is None:
            src = index[gene.into] = size
            original.append(gene.into)
            size += 1
        dst = index.get(gene.out)
        if dst is None:
            dst = index[gene.out] = size
            original.append(gene.out)
            size += 1
        incoming.setdefault(dst, []).append((src, gene.weight))

    order = sorted(incoming, key=lambda c: original[c])
    plan = [(c, incoming[c]) for c in order]
    outputs = [index[C.MaxNodes + o] if (C.MaxNodes + o) in index else -1
               for o in range(1, C.Outputs + 1)]

    network = Network(plan=plan, outputs=outputs, size=size)
    genome.network = network
    return network


def evaluate_network(network: Network, inputs: List[float]) -> List[bool]:
    """Devuelve 6 booleanos (A, B, Up, Down, Left, Right)."""
    values = inputs.tolist() if hasattr(inputs, "tolist") else list(inputs)
    if len(values) < network.size:
        values.extend([0.0] * (network.size - len(values)))

    for dst, inc in network.plan:
        total = 0.0
        for src, weight in inc:
            total += weight * values[src]
        if total < -60.0:
            values[dst] = -1.0
        elif total > 60.0:
            values[dst] = 1.0
        else:
            values[dst] = 2.0 / (1.0 + math.exp(-4.9 * total)) - 1.0

    return [values[i] > 0.0 if i >= 0 else False for i in network.outputs]
