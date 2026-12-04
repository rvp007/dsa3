# Design Description — Link Prediction (Lab Exam 3)

## 1. Graph representation
`G(V, E)` is stored as an **adjacency list**: a Python `dict` mapping each
node id to a `set()` of its neighbors (`read_graph` in `link_prediction.py`).
A dict gives average O(1) lookup of a node's neighbor set, and a `set`
gives average O(1) membership tests and fast intersection/union, which
Jaccard's coefficient needs directly. The weight column in the input
file is read but discarded, as the handout specifies every edge counts
as weight 1 ("exists" or "doesn't").

Existing edges `E` are additionally stored as a `set` of `frozenset({i, j})`
objects, so "is `{v1, v2}` an edge?" is an O(1)-average hash lookup instead
of scanning adjacency lists.

## 2. Enumerating U − E
`nonexistent_edge_pairs()` uses the standard two-nested-loop pattern over
the sorted node list (`v1 < v2`) and yields a pair only if it is **not**
in `E`. For |V| = 327 this is C(327,2) = 53,301 candidate pairs, of which
53,301 − 5,818 = 47,483 are nonexistent — small enough to hold and sort
in memory directly (no need for external sorting or a heap).

## 3. Jaccard's Coefficient
For each pair `(v1, v2) ∈ U − E`:

```
JC(v1, v2) = |N(v1) ∩ N(v2)| / |N(v1) ∪ N(v2)|
```

computed directly from the two neighbor sets (`adj[v1]`, `adj[v2]`).
If both sets are empty the coefficient is defined as 0 (instead of
dividing by zero).

## 4. Katz's Score
```
KS_beta(v1, v2) = sum_{l=2}^{6} beta^l * |paths_l(v1, v2)|
```

`|paths_l(v1, v2)|` is approximated by the number of **walks** (not
necessarily simple paths — walks may revisit nodes/edges) of exact
length `l`. This is the standard way Katz's measure is computed in
practice, because:

* it is mathematically equivalent to entry `(v1, v2)` of the matrix
  power `A^l`, where `A` is the adjacency matrix, and
* genuinely enumerating simple paths up to length 6 is exponential and
  infeasible once node degrees get large (average degree here is
  2·5818/327 ≈ 35.6).

To compute these counts without ever building an explicit matrix, we
use a **BFS-style level-by-level propagation** (`walk_counts_from_source`):

1. `level[0] = {source: 1}`.
2. To build `level[l]` from `level[l-1]`: every node `u` with
   `count` walks ending at it (length `l-1`) contributes `count`
   additional walks to each of `u`'s neighbors (length `l`).
3. Repeat for `l = 1 .. 6`. This is breadth-first in spirit (it expands
   outward from `source` one edge at a time) combined with the
   dynamic-programming idea of accumulating counts per level instead of
   re-deriving them from scratch.

We run this once per node as `source` (327 times), and when
accumulating `KS_beta(v1, v2)` only add the contribution once, when
`v1 < v2` (the graph is undirected, so walk counts are symmetric and
adding from both directions would double-count).

Running time on a graph of this size (327 nodes, 5,818 edges) is
about 1–2 seconds in pure Python.

## 5. Output
`write_top_k()` sorts the `(score, v1, v2)` list once with Python's
built-in Timsort (O(n log n)) and writes the first `K` rows to
`Jaccard.txt` / `Katz.txt` in the format:

```
# Top K predicted (nonexistent) edges by <method name>
# node1 node2 score
v1 v2 score
...
```

`K` is read from the command line (`python3 link_prediction.py <file> <K>`)
or defaults to `K_DEFAULT` at the top of the script.

## 6. Testing
`test_link_prediction.py` hand-derives Jaccard and (truncated) Katz
scores on one small, fully-worked-out 5-node graph and checks the code
reproduces them exactly (see the docstring in that file for the worked
arithmetic). It also checks `read_graph` parses a file correctly and
ignores the weight column.

`sample_graph.txt` contains that same 5-node graph so you can sanity
check the full pipeline end-to-end before running it on the real
327-node dataset:

```
python3 link_prediction.py sample_graph.txt 5
```

## 7. Known simplification to revisit before the exam
"Walks" vs. true "simple paths" (see §4) is the one modeling choice in
this submission worth being able to explain or change live — e.g. you
could be asked to restrict `l = 2` (paths of length 2 only, which do
not need the walk/path distinction since repeats aren't possible at
length 2) or to add an explicit simple-path-only mode.
