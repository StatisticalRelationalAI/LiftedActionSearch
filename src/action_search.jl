@isdefined(Goal)        || include(string(@__DIR__, "/goals.jl"))
@isdefined(CausalModel) || include(string(@__DIR__, "/lifted_ci.jl"))

using Combinatorics: combinations

"""
	lifted_action_search(model::CausalModel, goal::Goal; monotone::Bool=false)

Algorithm 1 (`LiftedActionSearch`). Enumerate the value histograms `h` in
non-decreasing action count `|h| = sum(h)` and return the first one with
`Eval(h)` achieving `goal`, which is a cardinality-minimal value histogram
(Proposition "Correctness and Complexity"), or `nothing` if no action set
achieves `goal`. This uses at most `binomial(N + m, m)` LiftedCI calls
(`N + 1` in the single-value case).

If `monotone` is `true` (single action value and `f(n)` monotone in the number of
treated individuals, Corollary "Monotone Goals"), a binary search over `0..N`
replaces the scan, using `O(log N)` LiftedCI calls. Monotonicity is *not* checked
(use `is_monotone` to verify it on a model). If `f` is not monotone, the binary
search may return a non-minimal or no histogram.

Assumes that the candidate space of `model` is exchangeable for the query
(Definition "Exchangeable Candidate Space"), so that `Eval(h)` does not depend on
which individuals realise `h`; otherwise the result is not guaranteed to be
cardinality-minimal.
"""
function lifted_action_search(model::CausalModel, goal::Goal; monotone::Bool=false)
	N, m = num_candidates(model), num_values(model)
	if monotone
		@assert m == 1 "the binary search (Corollary \"Monotone Goals\") assumes a single action value"
		# Feasibility: if treating everyone is not enough, no n works.
		achieved(goal, evaluate(model, [N])) || return nothing
		lo, hi, best = 0, N, nothing
		while lo <= hi
			mid = (lo + hi) ÷ 2
			if achieved(goal, evaluate(model, [mid]))
				best = [mid]
				hi = mid - 1
			else
				lo = mid + 1
			end
		end
		return best
	end
	for c in 0:N, h in histograms(c, m)
		achieved(goal, evaluate(model, h)) && return h
	end
	return nothing
end

"""
	ground_action_search(model::CausalModel, goal::Goal)

Propositional baseline. Enumerate the action sets (each candidate individual is
set to one of the `m` action values or left untreated) in order of increasing
size and return the first that achieves `goal` as a map from individual to value,
or `nothing`. In the worst case this evaluates all `(m + 1)^N` action sets, in
contrast to the `binomial(N + m, m)` evaluations of `lifted_action_search`.
"""
function ground_action_search(model::CausalModel, goal::Goal)
	N, V = num_candidates(model), action_values(model)
	for k in 0:N, S in combinations(1:N, k), vals in Iterators.product(fill(V, k)...)
		A = Dict{Int, Any}(zip(S, vals))
		achieved(goal, evaluate_subset(model, A)) && return A
	end
	return nothing
end
