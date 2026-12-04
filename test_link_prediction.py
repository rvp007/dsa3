"""
test_link_prediction.py
========================

Unit tests for link_prediction.py, built around one small, fully
hand-checkable graph so you can verify (and later re-derive, during
the exam) exactly what each function should output.

Test graph:

        2
       / \
      1---3---4
       \
        5

Edges (E):  (1,2) (2,3) (1,3) (3,4) (1,5)
Nodes (V):  1, 2, 3, 4, 5
|V| = 5, so |U| = C(5,2) = 10 total possible pairs, of which 5 exist
=> U - E has exactly 5 pairs: (1,4) (2,4) (2,5) (3,5) (4,5)

Run with:   python3 -m unittest test_link_prediction.py -v
       or:  python3 test_link_prediction.py
"""

import unittest

from link_prediction import (
    jaccard_scores,
    katz_scores,
    walk_counts_from_source,
    nonexistent_edge_pairs,
    read_graph,
)


def build_sample_graph():
    adj = {
        1: {2, 3, 5},
        2: {1, 3},
        3: {1, 2, 4},
        4: {3},
        5: {1},
    }
    nodes = [1, 2, 3, 4, 5]
    edges = {frozenset(e) for e in [(1, 2), (2, 3), (1, 3), (3, 4), (1, 5)]}
    return adj, nodes, edges


class TestNonexistentEdges(unittest.TestCase):
    def test_u_minus_e(self):
        adj, nodes, edges = build_sample_graph()
        pairs = set(nonexistent_edge_pairs(nodes, edges))
        expected = {(1, 4), (2, 4), (2, 5), (3, 5), (4, 5)}
        self.assertEqual(pairs, expected)


class TestJaccard(unittest.TestCase):
    def setUp(self):
        self.adj, self.nodes, self.edges = build_sample_graph()

    def test_scores(self):
        scores = {
            (v1, v2): s
            for s, v1, v2 in jaccard_scores(self.adj, self.nodes, self.edges)
        }
        # Hand-derived values -- see DESIGN.md for the full derivation.
        self.assertAlmostEqual(scores[(1, 4)], 1 / 3)
        self.assertAlmostEqual(scores[(2, 4)], 0.5)
        self.assertAlmostEqual(scores[(2, 5)], 0.5)
        self.assertAlmostEqual(scores[(3, 5)], 1 / 3)
        self.assertAlmostEqual(scores[(4, 5)], 0.0)


class TestWalkCounts(unittest.TestCase):
    def setUp(self):
        self.adj, self.nodes, self.edges = build_sample_graph()

    def test_walks_from_node_1(self):
        levels = walk_counts_from_source(self.adj, 1, max_length=3)
        # length-2 walks from node 1:
        #   1-2-1, 1-3-1, 1-5-1  -> back to 1: 3 walks
        #   1-2-3                -> to 3: 1 walk
        #   1-3-2                -> to 2: 1 walk
        #   1-3-4                -> to 4: 1 walk
        self.assertEqual(levels[2], {1: 3, 2: 1, 3: 1, 4: 1})
        # length-3 walks from node 1 (hand-derived in DESIGN.md)
        self.assertEqual(levels[3], {1: 2, 2: 4, 3: 5, 4: 1, 5: 3})


class TestKatz(unittest.TestCase):
    def setUp(self):
        self.adj, self.nodes, self.edges = build_sample_graph()

    def test_katz_truncated_at_length_3(self):
        # Using max_length=3 (instead of the real assignment's 6) keeps
        # the by-hand arithmetic short enough to check: only l=2 and
        # l=3 terms are summed, beta = 0.1.
        scores = {
            (v1, v2): s
            for s, v1, v2 in katz_scores(
                self.adj, self.nodes, self.edges, beta=0.1, max_length=3
            )
        }
        # KS(v1,v2) = 0.1^2 * walks2 + 0.1^3 * walks3
        self.assertAlmostEqual(scores[(1, 4)], 0.1**2 * 1 + 0.1**3 * 1)   # 0.011
        self.assertAlmostEqual(scores[(2, 4)], 0.1**2 * 1 + 0.1**3 * 1)   # 0.011
        self.assertAlmostEqual(scores[(2, 5)], 0.1**2 * 1 + 0.1**3 * 1)   # 0.011
        self.assertAlmostEqual(scores[(3, 5)], 0.1**2 * 1 + 0.1**3 * 1)   # 0.011
        self.assertAlmostEqual(scores[(4, 5)], 0.1**2 * 0 + 0.1**3 * 1)   # 0.001

    def test_katz_all_pairs_present(self):
        # Every pair in U - E must appear in the output, even if its
        # score is 0 (e.g. unreachable within max_length).
        scores = katz_scores(self.adj, self.nodes, self.edges, max_length=2)
        pairs_seen = {(v1, v2) for _, v1, v2 in scores}
        expected = {(1, 4), (2, 4), (2, 5), (3, 5), (4, 5)}
        self.assertEqual(pairs_seen, expected)


class TestReadGraph(unittest.TestCase):
    def test_read_graph_from_file(self, tmp_name="._tmp_test_graph.txt"):
        # Confirms the file-reading / adjacency-list-building logic,
        # including that the weight column is correctly ignored and
        # that edges are stored in both directions.
        with open(tmp_name, "w") as f:
            f.write("1 2 7\n")
            f.write("2 3 1\n")
            f.write("1 3 99\n")

        try:
            adj, nodes, edges = read_graph(tmp_name)
            self.assertEqual(nodes, [1, 2, 3])
            self.assertEqual(adj[1], {2, 3})
            self.assertEqual(adj[2], {1, 3})
            self.assertEqual(adj[3], {1, 2})
            self.assertEqual(
                edges, {frozenset((1, 2)), frozenset((2, 3)), frozenset((1, 3))}
            )
        finally:
            import os
            os.remove(tmp_name)


if __name__ == "__main__":
    unittest.main()
