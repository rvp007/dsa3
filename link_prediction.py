"""
link_prediction.py
===================

Laboratory Examination 3 -- Link Prediction
Chanakya University

WHAT THIS PROGRAM DOES
-----------------------
Given an undirected, unweighted graph G(V, E) (we read a weighted edge
list but ignore the weight, as instructed), this program ranks every
NONEXISTENT edge (every pair of nodes that is in U - E, where U is the
set of all possible pairs) using two classic link-prediction heuristics:

    1. Jaccard's Coefficient (JC)   -- purely "local": how much do the
       two nodes' friend-circles overlap?
    2. Katz's Score (KS_beta)       -- more "global": how many short
       walks of length 2..6 connect the two nodes, discounted by how
       long the walk is (beta^length)?

It then writes the top-K highest scoring nonexistent edges (plus their
score) to Jaccard.txt and Katz.txt.

DESIGN / DATA STRUCTURES (see DESIGN.md for the full write-up)
----------------------------------------------------------------
* The graph is stored as an ADJACENCY LIST: a Python dict that maps
  each node -> a set() of its neighbors. A dict gives O(1) average
  lookup of "does node x exist", and a set gives O(1) average
  membership/intersection-friendly operations for neighbor lookups.
  This is far more memory-efficient than an adjacency MATRIX for a
  sparse-ish graph like this one (327 nodes but only 5818 of the
  ~53,301 possible edges exist).

* U - E (nonexistent edges) is never stored as one giant explicit set;
  it is produced lazily, pair-by-pair, by nonexistent_edge_pairs().
  This keeps memory low and is the "two nested loops over V, skip if
  the pair is an edge" pattern you will see in most graph textbooks.

* Katz's score needs the number of WALKS of each exact length l
  (2 <= l <= 6) between two nodes. Enumerating all *simple paths*
  (no repeated nodes) of length 6 is exponential and is NOT what is
  used in practice (and would be far too slow on a graph where the
  average node has ~36 friends). Instead we do what the handout
  hints at with "you may use BFS": a BFS-style, LEVEL-BY-LEVEL
  propagation of walk counts, which is exactly equivalent to
  repeatedly multiplying a vector by the adjacency matrix. This is
  the standard, efficient way every real implementation of Katz's
  measure is actually computed. See walk_counts_from_source() for the
  full explanation -- this is the part most worth understanding for
  the exam, since it is the "harder" DSA idea in this assignment
  (graph traversal + dynamic programming over levels).

HOW TO RUN
----------
    python3 link_prediction.py [input_file] [K]

    input_file : defaults to "contact-high-school-proj-graph.txt"
    K          : how many top-ranked nonexistent edges to print;
                 defaults to K_DEFAULT below.

Output: Jaccard.txt and Katz.txt are written to the current directory.
"""

import sys

# You can also just edit this constant directly instead of passing K
# on the command line -- useful when you are adding features in the
# exam and don't want to keep retyping the command.
K_DEFAULT = 10

# Katz parameters, as specified in the handout.
BETA = 0.1
MAX_WALK_LENGTH = 6  # sum is taken over l = 2 .. 6 inclusive


# ---------------------------------------------------------------------
# PART 1: Read the graph and store it as an adjacency list
# ---------------------------------------------------------------------
def read_graph(filename):
    """
    Reads an undirected, unweighted graph from `filename`.

    Each line of the file looks like:   i  j  w
    where i, j are node ids (integers) and w is a weight we IGNORE
    (the handout says to treat every edge as weight 1 / "it exists or
    it doesn't").

    Returns a triple:
        adj   : dict  node -> set(neighbors)      [the adjacency list]
        nodes : sorted list of every node id seen in the file
        edges : set of frozenset({i, j})           [the existing edges E,
                 stored as frozensets so that {i, j} and {j, i} hash the
                 same way -- this gives O(1) average "is this pair an
                 edge?" lookups later on]
    """
    adj = {}
    edges = set()

    # encoding="utf-8-sig": transparently strips a leading UTF-8 BOM
    # (byte-order-mark) if the file has one -- a few invisible bytes
    # some tools (often on Windows) prepend to text files. Without
    # this, the very first number in the file would come out as the
    # string "\ufeff1" instead of "1", and int() on it would crash.
    # If the file has no BOM, this encoding behaves exactly like plain
    # utf-8, so it's always safe to use.
    with open(filename, "r", encoding="utf-8-sig") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue  # skip blank lines, just in case

            parts = line.split()
            i, j = int(parts[0]), int(parts[1])
            # parts[2] is the weight -- intentionally unused.

            if i == j:
                continue  # the handout guarantees no self-edges, but
                           # we guard against it defensively anyway

            # Undirected graph => add the edge in both directions.
            adj.setdefault(i, set()).add(j)
            adj.setdefault(j, set()).add(i)
            edges.add(frozenset((i, j)))

    nodes = sorted(adj.keys())
    return adj, nodes, edges


# ---------------------------------------------------------------------
# PART 2a: Enumerate U - E  (every nonexistent, unordered pair)
# ---------------------------------------------------------------------
def nonexistent_edge_pairs(nodes, edges):
    """
    Generator that yields every unordered pair (v1, v2) with v1 < v2
    such that {v1, v2} is NOT already an edge in `edges`.

    This is literally "for every pair of nodes, skip it if it's a real
    edge" -- the two-nested-loop pattern for generating all C(|V|, 2)
    candidate pairs, filtered down to U - E.
    """
    n = len(nodes)
    for a in range(n):
        v1 = nodes[a]
        for b in range(a + 1, n):
            v2 = nodes[b]
            if frozenset((v1, v2)) not in edges:
                yield v1, v2


# ---------------------------------------------------------------------
# PART 2b: Jaccard's Coefficient
# ---------------------------------------------------------------------
def jaccard_scores(adj, nodes, edges):
    """
    Computes Jaccard's Coefficient

        JC(v1, v2) = | N(v1) ∩ N(v2) | / | N(v1) ∪ N(v2) |

    for every (v1, v2) in U - E, where N(v) is the neighbor SET of v
    (this is exactly adj[v]).

    Returns a list of (score, v1, v2) tuples, unsorted.
    """
    results = []
    for v1, v2 in nonexistent_edge_pairs(nodes, edges):
        n1 = adj.get(v1, set())
        n2 = adj.get(v2, set())

        union = n1 | n2          # set union        -- O(len(n1)+len(n2))
        if not union:
            # Both nodes have zero neighbors (fully isolated) --
            # define the coefficient as 0 to avoid a divide-by-zero.
            score = 0.0
        else:
            intersection = n1 & n2   # set intersection -- O(min(len(n1),len(n2)))
            score = len(intersection) / len(union)

        results.append((score, v1, v2))
    return results


# ---------------------------------------------------------------------
# PART 2c: Katz's Score
# ---------------------------------------------------------------------
def walk_counts_from_source(adj, source, max_length):
    """
    THIS is the key graph-traversal routine. It computes, for a single
    `source` node, the number of WALKS of each exact length
    l = 1, 2, ..., max_length that start at `source` and end at every
    other node.

    A "walk" is allowed to revisit nodes/edges (unlike a "simple path").
    We count walks rather than simple paths because:
      (a) the handout's formula, summed via BFS layers, is exactly how
          Katz's measure is computed in every real system / paper
          (it is equivalent to the (v1, v2) entry of the matrix A^l,
          where A is the graph's adjacency matrix), and
      (b) truly enumerating simple paths of length up to 6 in a graph
          where the average node has ~36 friends would be
          computationally explosive -- nowhere near feasible.

    HOW THE PROPAGATION WORKS (this is the part to really understand):
      - level[0] = {source: 1}            ("1 walk of length 0: stand still")
      - level[l] is built from level[l-1] by: for every node u that had
        `count` walks of length l-1 ending at it, every neighbor w of u
        gets `count` MORE walks of length l ending at it (because you
        can extend each of those walks by exactly one more edge, u->w).
      - This is precisely a breadth-first, level-by-level expansion of
        the graph starting at `source` -- the only difference from
        "textbook" BFS is that instead of just marking nodes
        visited/unvisited, we keep a running COUNT at each node (this
        combination of BFS + accumulating counts level-by-level is a
        simple form of dynamic programming over the graph's levels).

    Returns:
        levels : a list where levels[l] is a dict {node: walk_count}
                 giving, for every node reached, the number of walks
                 of EXACT length l from `source` to that node.
                 levels[0] is just {source: 1} and is not otherwise used.
    """
    levels = [None] * (max_length + 1)
    levels[0] = {source: 1}

    current = levels[0]
    for l in range(1, max_length + 1):
        nxt = {}
        for u, count in current.items():
            for w in adj.get(u, ()):
                nxt[w] = nxt.get(w, 0) + count
        levels[l] = nxt
        current = nxt

    return levels


def katz_scores(adj, nodes, edges, beta=BETA, max_length=MAX_WALK_LENGTH):
    """
    Computes the (truncated) Katz score

        KS_beta(v1, v2) = sum_{l=2}^{max_length} beta^l * |paths_l(v1, v2)|

    for every (v1, v2) in U - E, where |paths_l(v1, v2)| is the number
    of walks of exact length l between v1 and v2 (see the big comment
    above walk_counts_from_source for why "walks" is the right/standard
    notion to count here).

    Returns a list of (score, v1, v2) tuples, unsorted.
    """
    # score[(v1, v2)] accumulates the running sum over l = 2..max_length.
    # We only ever store the pair with v1 < v2, so each unordered pair
    # is represented exactly once.
    score = {}

    for v1 in nodes:
        levels = walk_counts_from_source(adj, v1, max_length)

        for l in range(2, max_length + 1):
            weight = beta ** l
            for v2, count in levels[l].items():
                if v2 <= v1:
                    # Either v2 == v1 (a walk back to the start -- not
                    # an edge, skip), or v2 < v1, in which case this
                    # exact contribution was already added when we
                    # iterated with v1 and v2 swapped (the graph is
                    # undirected, so walk counts are symmetric:
                    # walks(v1 -> v2) == walks(v2 -> v1)). Skipping
                    # here avoids double-counting every pair.
                    continue
                if frozenset((v1, v2)) in edges:
                    continue  # we only care about U - E

                score[(v1, v2)] = score.get((v1, v2), 0.0) + weight * count

    # Any pair that is in U - E but was never reached by any walk of
    # length <= max_length (e.g. the two nodes are in different
    # connected components, or just far apart) still needs to appear
    # in the output, with a score of 0.
    for v1, v2 in nonexistent_edge_pairs(nodes, edges):
        score.setdefault((v1, v2), 0.0)

    return [(s, v1, v2) for (v1, v2), s in score.items()]


# ---------------------------------------------------------------------
# Output helper
# ---------------------------------------------------------------------
def write_top_k(results, filename, k, score_name):
    """
    results : list of (score, v1, v2)
    Sorts by score descending (ties broken by node ids, just so the
    output is deterministic/reproducible) and writes the top `k` to
    `filename`, one edge per line: "v1 v2 score".
    """
    # Python's built-in sort is Timsort: O(n log n) worst case, and
    # very fast in practice -- more than good enough for ~47,000 pairs.
    results_sorted = sorted(results, key=lambda t: (-t[0], t[1], t[2]))
    top_k = results_sorted[:k]

    with open(filename, "w") as f:
        f.write(f"# Top {k} predicted (nonexistent) edges by {score_name}\n")
        f.write("# node1 node2 score\n")
        for s, v1, v2 in top_k:
            f.write(f"{v1} {v2} {s:.6f}\n")


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------
def main():
    input_file = sys.argv[1] if len(sys.argv) > 1 else "contact-high-school-proj-graph.txt"
    k = int(sys.argv[2]) if len(sys.argv) > 2 else K_DEFAULT

    print(f"Reading graph from '{input_file}' ...")
    adj, nodes, edges = read_graph(input_file)
    print(f"|V| = {len(nodes)}, |E| = {len(edges)}")

    print("Computing Jaccard's Coefficient for all pairs in U - E ...")
    jc_results = jaccard_scores(adj, nodes, edges)
    write_top_k(jc_results, "Jaccard.txt", k, "Jaccard's Coefficient")
    print(f"-> wrote top {k} edges to Jaccard.txt")

    print(f"Computing Katz's Score (beta={BETA}, l=2..{MAX_WALK_LENGTH}) for all pairs in U - E ...")
    ks_results = katz_scores(adj, nodes, edges, beta=BETA, max_length=MAX_WALK_LENGTH)
    write_top_k(ks_results, "Katz.txt", k, f"Katz's Score (beta={BETA})")
    print(f"-> wrote top {k} edges to Katz.txt")


if __name__ == "__main__":
    main()
