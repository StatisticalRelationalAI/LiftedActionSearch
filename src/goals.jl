"""
	Goal

Abstract supertype for goals a goal-directed causal query tries to achieve.
A goal is a predicate over the value returned by lifted causal inference for a
given number of treated individuals (see `lifted_ci.jl`).
"""
abstract type Goal end

"""
	ThresholdGoal

A goal that is achieved once a scalar metric reaches a threshold. The `metric`
is either `:probability` (interpret the value as `P(Q = target | do(.))`) or
`:expectation` (interpret it as `E[Q | do(.)]` / an average causal effect). The
goal is achieved iff `value >= threshold`.
"""
struct ThresholdGoal <: Goal
	metric::Symbol            # :probability or :expectation
	target::Any               # the queried value q (for :probability)
	threshold::Float64
end

ThresholdGoal(target, threshold::Real) =
	ThresholdGoal(:probability, target, Float64(threshold))

"""
	achieved(g::ThresholdGoal, value::Real)::Bool

Return whether the metric `value` (as returned by lifted causal inference for a
fixed number of treated individuals) achieves the goal `g`.
"""
achieved(g::ThresholdGoal, value::Real)::Bool = value >= g.threshold

function Base.show(io::IO, g::ThresholdGoal)
	sym = g.metric == :probability ? "P(Q=$(g.target) | do(.))" : "E[Q | do(.)]"
	print(io, "$sym >= $(g.threshold)")
end
