"""Check the 'forced first-root guard' against exhaustive enumeration.

Objective (paper, Eq. 1): a rooted directed tree T hanging from the query q with at most
B entities maximizing the sum of its edge weights.  Edges: q->r (root scores) and
entity edges u->v.  A feasible tree is an arborescence from q, so every chosen
vertex has a chosen parent (or q) and contributes the weight of its incoming tree edge.

We enumerate every vertex subset of size <= B that can be arranged as an arborescence,
take the best incoming edge from {q} + subset per vertex only if the result is an
arborescence (parents resolved over all choices by brute force), and report:
  - the set of optimal sets for each B,
  - whether the 'forced first-root' test passes (an optimal set contains the top root),
  - whether optimal sets are nested across budgets (some chain of optimal sets).
"""
import itertools, sys


def best_tree_value(subset, roots, edges):
    """Max total weight of an arborescence on `subset` rooted at q, or None."""
    subset = list(subset)
    if not subset:
        return 0.0
    # choose a parent in {q} U subset for each vertex; keep acyclic choices only
    options = []
    for v in subset:
        opts = []
        if v in roots:
            opts.append(("q", roots[v]))
        for (u, x), w in edges.items():
            if x == v and u in subset and u != v:
                opts.append((u, w))
        if not opts:
            return None
        options.append(opts)
    best = None
    for choice in itertools.product(*options):
        parent = {v: c[0] for v, c in zip(subset, choice)}
        ok = True
        for v in subset:
            seen, cur = set(), v
            while cur != "q":
                if cur in seen:
                    ok = False
                    break
                seen.add(cur)
                cur = parent[cur]
            if not ok:
                break
        if ok:
            val = sum(c[1] for c in choice)
            if best is None or val > best:
                best = val
    return best


def optimal_sets(vertices, roots, edges, B, eps=1e-9):
    best, sets = None, []
    for r in range(1, B + 1):
        for sub in itertools.combinations(vertices, r):
            val = best_tree_value(sub, roots, edges)
            if val is None:
                continue
            if best is None or val > best + eps:
                best, sets = val, [set(sub)]
            elif abs(val - best) <= eps:
                sets.append(set(sub))
    return best, sets


def main():
    roots = {"a": 0.8, "b": 0.7, "c": 0.2}
    edges = {("c", "d"): 0.9}
    vertices = ["a", "b", "c", "d"]
    top_root = max(roots, key=roots.get)
    print("top root:", top_root)
    prev = None
    nested = True
    for B in (1, 2, 3):
        val, sets = optimal_sets(vertices, roots, edges, B)
        contains_top = all(top_root in s for s in sets)
        print(f"B={B}: optimal value {val:.2f}, optimal sets {[sorted(s) for s in sets]}, "
              f"all contain top root: {contains_top}")
        if prev is not None and not any(prev <= s for s in sets):
            nested = False
        prev = sets[0]
    print("nested across budgets:", nested)


if __name__ == "__main__":
    main()
