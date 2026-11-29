# Outer Input Wrapper and On-Demand Strict Margin (`tau`)

Status: accepted

We encode the input Similarity Region as a tight outer wrapper (closing strict `<` to `<=` and wrapping `L2` balls in flat tangent planes) rather than shrinking the input region inward, and we apply the strict margin `x_i <= c - tau` only on demand when a candidate counterexample lands on `c`.

## Why Shrinking the Input Region Up Front Is Unsound

Task 1 awards `+1` for a correct verdict, `0` for saying `not verified`, and `-2.5` for a wrong `verified`.
To avoid a wrong `verified`, Gurobi must search **every** valid input `x'` allowed by the formula:
- **Shrinking the input region** (for example, encoding `x_i < c` as `x_i <= c - tau` from the start, or placing an inner polygon inside the `L2` ball) deletes valid inputs near the boundary from Gurobi's search.
  If the true counterexample sits in that deleted strip `[c - tau, c)`, Gurobi misses it and falsely reports `verified` (`-2.5` points).
- **Wrapping the input region from the outside** (`x_i <= c` and outer `L2` tangent planes) tests every valid input plus a hair-thin boundary layer.
  If Gurobi proves that zero escapes exist over this slightly larger input set, then the true input set is 100% guaranteed safe.
  An outer input wrapper can never cause a wrong `verified`.

## Sources in Design History

- `reference/region-design.html` ("Why outer, never inner" and Finding R7).
- `lessons/0002-region-compiler.html` ("Strict comparisons: the sound recipe", correcting the earlier Lesson 0001 draft).
