# ADR 0005: Model sub-bar latency by mixing two bars' quotes

- Status: accepted
- Context: latency is milliseconds; bars are ten seconds. Rounding latency up to a whole
  bar overstates it by orders of magnitude; ignoring it hides the alpha that decays while
  the order travels.
- Decision: write latency as `k` whole bars plus a fraction `f`. A marketable order meets
  the quotes of bar `t + k` with probability `1 - f` and of bar `t + k + 1` with
  probability `f` (seeded), so the drift charged is linear in latency in expectation and
  prices stay on the tick grid. Resting orders are handled differently: the target path is
  delayed, so an order joins the queue at its arrival bar and only *later* bars can fill
  it (an earlier version let prints from the arrival bar fill it, which the cost curves
  exposed).
- Consequences: latency effects below a bar are approximations; queue races and quote
  fading at the microsecond level are out of scope. The cost curves show latency matters
  little at 50 ms for these minute-scale signals and a lot at seconds, which is the
  realistic shape.
