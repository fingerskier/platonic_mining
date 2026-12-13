# Thing 0

## Initial Environment
* Space - a 2D grid of automata
* Automata - a 2D grid
* Simple rules
  * inter-cellular rules
  * intra-cellular rules
  * inter-automata rules
    * edge-cell I/O
    * broadcast (all other cells)
    * directed (one cell, automata have spatial relativity)
   

## Implementation
The `thing0` preset of the [petri dish](../petri/README.md) implements the edge-cell I/O variant:
`uv run petri run thing0`. Broadcast and directed messaging are not built.
