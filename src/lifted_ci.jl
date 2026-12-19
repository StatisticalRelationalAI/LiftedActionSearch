# The CausalModel interface over which goal-directed queries are posed, its
# realisation on an actual (PD-)PCFG via the lifted inference engine, and a
# self-contained analytic fallback model.

@isdefined(lifted_ci) || include(string(@__DIR__, "/lifted_inference.jl"))

using Random

"""
	CausalModel

Interface to a lifted causal model with an exchangeable candidate space
(Definition "Exchangeable Candidate Space"): `N` candidate individuals whose groundings of the intervention PRV
can each be set to one of `m` action values `V` or left untreated. A concrete
model provides:

  * `num_candidates(model)::Int` --- the number `N` of candidate individuals.
  * `action_values(model)::Vector` --- the action values `V` (so `m = length(V)`).
  * `evaluate_actions(model, A)::Float64` --- the value returned by lifted causal
	inference for the concrete action set `A`, given as a map from candidate
	individual (`1..N`) to its assigned value, i.e., `P(Q = q | do(A))`.

By Theorem "Search-Space Collapse", the result depends on `A` only through its
value histogram, so `evaluate(model, h)` (the `Eval` function of Algorithm 1)
realises the histogram `h` as a concrete action set and evaluates it.
Implementations increment `model.neval` on every inference call so the
experiments can count LiftedCI calls.
"""
abstract type CausalModel end

num_candidates(model::CausalModel)::Int = model.N
action_values(model::CausalModel)::Vector = [1]
num_values(model::CausalModel)::Int = length(action_values(model))
reset_evals!(model::CausalModel) = (model.neval = 0; model)

"""
	realise(model, h) -> Dict{Int, Any}

The action set `A_h` of Algorithm 1: with the candidates in a fixed order, set the
first `h[1]` individuals to the first action value, the next `h[2]` to the
second, and so on, leaving the remaining `N - sum(h)` individuals untreated.
"""
function realise(model::CausalModel, h::AbstractVector{<:Integer})::Dict{Int, Any}
	V = action_values(model)
	@assert length(h) == length(V) && all(>=(0), h) && sum(h) <= num_candidates(model)
	A = Dict{Int, Any}()
	i = 0
	for (v, nv) in zip(V, h), _ in 1:nv
		A[i += 1] = v
	end
	return A
end

"""`Eval(h)` of Algorithm 1: one LiftedCI call on the action set realising `h`."""
evaluate(model::CausalModel, h::AbstractVector{<:Integer})::Float64 =
	evaluate_actions(model, realise(model, h))

"""Single-value shorthand: `f(n)`, i.e., `n` candidates set to the single action value."""
function evaluate(model::CausalModel, n::Integer)::Float64
	@assert num_values(model) == 1 "f(n) is only defined for a single action value"
	return evaluate(model, [n])
end

"""
	evaluate_subset(model, A)::Float64

Value of the goal metric for the concrete action set `A` (individual => value).
The default is the lifted evaluation; the PCFG model overrides it with a genuine
ground (propositional) inference for the baseline.
"""
evaluate_subset(model::CausalModel, A::AbstractDict)::Float64 = evaluate_actions(model, A)

# ---------------------------------------------------------------------------
# PCFGModel: goal-directed queries backed by an actual (PD-)PCFG.
# ---------------------------------------------------------------------------

"""
	PCFGModel <: CausalModel

Wraps a `PCFG` together with the candidate PRV, the action values `V`, and the
goal target. `evaluate_actions` calls the lifted inference engine (`lifted_ci`);
`evaluate_subset` grounds the model in full and runs variable elimination
(`query_do`), which is the propositional baseline the paper compares against. Set
`pd = true` to treat the candidate--target edge as undirected (PD-PCFG);
`evaluate_actions` then reports one representative value of the resulting set of
effects (configurable via `pd_select`).
"""
mutable struct PCFGModel <: CausalModel
	pcfg::PCFG
	cand::String
	avals::Vector{Any}
	query::String
	qval::Any
	N::Int
	pd::Bool
	pd_select::Function   # combine the set of PD effects into one value (e.g. maximum)
	neval::Int
end

function PCFGModel(pcfg::PCFG, cand::String, avals::AbstractVector, query::String, qval;
				   pd::Bool = false, pd_select::Function = maximum)
	N = length(pcfg.logvars[first(p.logvars for p in pcfg.prvs if p.name == cand)[1]].domain)
	PCFGModel(pcfg, cand, collect(Any, avals), query, qval, N, pd, pd_select, 0)
end

action_values(model::PCFGModel)::Vector = model.avals

# Candidate individual i (1..N) is the i-th constant of the candidate logvar.
_constants(model::PCFGModel) =
	model.pcfg.logvars[first(p.logvars for p in model.pcfg.prvs if p.name == model.cand)[1]].domain

function evaluate_actions(model::PCFGModel, A::AbstractDict)::Float64
	model.neval += 1
	if model.pd
		return model.pd_select(lifted_ci_pd(model.pcfg, model.cand, A,
											model.query, model.qval, model.N))
	end
	return lifted_ci(model.pcfg, model.cand, A, model.query, model.qval, model.N)
end

# Ground (propositional) evaluation used by the baseline: no lifting.
function evaluate_subset(model::PCFGModel, A::AbstractDict)::Float64
	model.neval += 1
	consts = _constants(model)
	dovars = Dict{GRV, Any}((model.cand, (consts[i],)) => v for (i, v) in A)
	return query_do(model.pcfg, (model.query, ()), model.qval, dovars)
end

# ---------------------------------------------------------------------------
# Concrete employee/revenue (PD-)PCFG: Comp(E) -> Rev, Rev/Comp(E) -> Sal(E).
# ---------------------------------------------------------------------------

"""
	employee_revenue_pcfg(N; seed=1, undirected=false, levels=1) -> PCFG

Build the running-example model with `N` employees. The causal story: competence
requires training, so an untrained employee has low competence (`Comp = 0`), which
is neutral for revenue; training an employee (`do(Comp = l)` for a level
`l ∈ 1..levels`) raises `P(Rev = 1)`, with higher levels giving a larger boost;
and salary rises with competence and revenue (`Comp -> Sal`, `Rev -> Sal`). With `levels = 1` all PRVs are
binary (a single action value, `m = 1`); with `levels = 2` employees can receive a
basic (`Comp = 1`) or an advanced (`Comp = 2`) training (`m = 2`). Potentials are
randomised by `seed`.

The parfactors are locally normalised conditional distributions:

  * `P(Comp(E))`: an untrained employee has low competence except for a weight of
    1e-6 on each trained level;
  * `P(Rev | #_E[Comp(E)])`: the competences enter count-converted, so `Rev` is the
    child of a *single* ground factor; each employee at level `l` multiplies the
    odds of `Rev = 1` by `w[l]`;
  * `P(Sal(E) | Comp(E), Rev)`.

The ground model is thus a causal Bayesian network, for which factor surgery
coincides with the truncated product formula. As untrained employees are almost, but
not exactly, neutral for the revenue, f(n) changes only marginally with N, and the
minimal number of employees to train is essentially independent of N.

With `undirected = true`, the competence--revenue edge is undirected (a PD-PCFG).
Orienting it towards `Comp(E)` requires one factor per employee, so this variant uses
a parfactor over `(Comp(E), Rev)` together with a prior for `Rev`; its ground model is
not a causal Bayesian network. It is not used in the experiments.
"""
function employee_revenue_pcfg(N::Int; seed::Int = 1, undirected::Bool = false,
							   levels::Int = 1)::PCFG
	@assert levels >= 1
	rng = MersenneTwister(seed)
	E = LogVar("E", collect(1:N))
	Comp = PRV("Comp", ["E"], collect(0:levels))
	Rev  = PRV("Rev", String[], [0, 1])
	Sal  = PRV("Sal", ["E"], [0, 1])

	# Untrained competence is (almost surely) low; do(Comp=l) overrides this prior.
	prior = [l == 0 ? 1.0 : 1e-6 for l in 0:levels]
	prior ./= sum(prior)
	g_cprior = Parfactor([Comp], Dict((l,) => prior[l + 1] for l in 0:levels), 1)

	pr = round(0.15 + 0.20 * rand(rng); digits = 3)      # P(Rev=1) without trained employees

	# A trained employee's boost per competence level (increasing in the level).
	w = [round(1.4 + 0.5 * rand(rng); digits = 3)]
	for _ in 2:levels
		push!(w, round(w[end] + 0.2 + 0.4 * rand(rng); digits = 3))
	end

	# Salary rises with own competence and revenue (downstream; barren for the revenue query).
	sh = round(1.5 + rand(rng); digits = 3)
	sr = round(1.2 + 0.5 * rand(rng); digits = 3)
	sal = Dict{Tuple, Float64}()
	for l in 0:levels, r in 0:1
		odds = sh^l * sr^r
		sal[(l, r, 1)] = odds / (1 + odds)
		sal[(l, r, 0)] = 1 / (1 + odds)
	end
	g_sal = Parfactor([Comp, Rev, Sal], sal, 3)

	if undirected
		g_rprior = Parfactor([Rev], Dict((0,) => 1 - pr, (1,) => pr), 1)
		link = Dict{Tuple, Float64}((l, r) => (l > 0 && r == 1 ? w[l] : 1.0) for l in 0:levels, r in 0:1)
		return PCFG([Comp, Rev, Sal], [g_cprior, g_rprior, Parfactor([Comp, Rev], link, 0), g_sal],
					Dict("E" => E))
	end

	rev = Dict{Tuple, Float64}()
	for h in histograms(N, levels + 1)                   # h[l + 1] employees at level l
		logodds = log(pr / (1 - pr)) + sum(h[l + 1] * log(w[l]) for l in 1:levels)
		rev[(Tuple(h), 1)] = 1 / (1 + exp(-logodds))
		rev[(Tuple(h), 0)] = 1 / (1 + exp(logodds))
	end
	g_rev = Parfactor([Comp, Rev], rev, 2, true)

	PCFG([Comp, Rev, Sal], [g_cprior, g_rev, g_sal], Dict("E" => E))
end

"""
Employee/revenue `PCFGModel` querying `P(Rev = 1 | do(A))`, where an action sets
`Comp(e)` to a training level in `V = 1..levels`.
"""
function employee_revenue_model(N::Int; seed::Int = 1, undirected::Bool = false,
								levels::Int = 1, pd_select::Function = maximum)::PCFGModel
	pcfg = employee_revenue_pcfg(N; seed = seed, undirected = undirected, levels = levels)
	PCFGModel(pcfg, "Comp", collect(1:levels), "Rev", 1; pd = undirected, pd_select = pd_select)
end

"""
Whether `f(n)` is monotone non-decreasing in `n` (so binary search is valid);
single action value only.
"""
function is_monotone(model::CausalModel)::Bool
	vals = [evaluate(model, n) for n in 0:num_candidates(model)]
	reset_evals!(model)
	all(vals[i] <= vals[i + 1] + 1e-12 for i in 1:length(vals) - 1)
end

# ---------------------------------------------------------------------------
# Analytic fallback model (no inference engine required), kept for quick demos.
# ---------------------------------------------------------------------------

"""Noisy-or exchangeable model with `f(n) = 1 - (1 - p0)(1 - p)^n`."""
mutable struct NoisyOrModel <: CausalModel
	N::Int
	p0::Float64
	p::Float64
	neval::Int
end

NoisyOrModel(N::Int, p0::Real, p::Real) = NoisyOrModel(N, Float64(p0), Float64(p), 0)

function evaluate_actions(model::NoisyOrModel, A::AbstractDict)::Float64
	n = length(A)
	@assert 0 <= n <= model.N "n must be in 0..N"
	model.neval += 1
	return 1.0 - (1.0 - model.p0) * (1.0 - model.p)^n
end
