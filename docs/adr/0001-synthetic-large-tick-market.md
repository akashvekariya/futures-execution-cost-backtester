# ADR 0001: A synthetic, large-tick market instead of downloaded data

- Status: accepted
- Context: the platform's claim is that edges die from execution, so the data must carry
  the things execution depends on: top of book, displayed depth, aggressor-signed volume,
  rolls. Real tick data with depth is licensed, large and cannot be shipped in a public
  repo. Bar data from free sources has none of the microstructure.
- Decision: generate the market. Seeded and deterministic, parquet on disk, a manifest
  that ties each file to its config, and a `truth` table with the latent state so the
  generator itself can be tested. The contract is large-tick (1 point, about 2 bp, with
  deep queues), because in a small-tick market every resting order is traded through
  within a bar and queue position stops mattering.
- Consequences: every result is a statement about this generator, and the report says
  so. In exchange the edge is *known* (a planted order-flow signal of known strength),
  which makes the validation layer testable: it must find the planted edge and must not
  find edges in strategies that have none.
