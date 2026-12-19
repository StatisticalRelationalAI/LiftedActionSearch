# Lifted causal inference: compute P(Q = q | do(A)) for an action set A that sets
# groundings of the candidate PRV A(E) to values in V, *without* grounding the
# whole model. The groundings of A(E) are exchangeable and interact with the rest
# of the model only through the shared (non-E) variables S and through
# count-converted parfactors phi(#_E[A(E)], S), which depend on the groundings only
# via their histogram. LiftedCI therefore splits the candidate individuals by the
# value they receive (one group per value v in V plus one untreated group) and uses
# a single representative per group:
#
#   P(Q = q | do(A))  ∝  Σ_S base(S) · ∏_v m_v(S)^{n_v}
#                        · Σ_e multinomial(e) · ∏_l u(l, S)^{e_l} · phi(e + n, S),
#
# where n_v is the number of individuals that A sets to v, m_v is the message of a
# representative set to v, u(l, S) is the message of an untreated representative
# with A = l, and e ranges over the histograms of the N - Σ_v n_v untreated
# individuals over range(A). Without count-converted parfactors, the inner sum
# simplifies to (Σ_l u(l, S))^{N - Σ_v n_v}. A call thus operates on at most m + 1
# representatives; its cost is polynomial in N for a fixed range of A.
#
# Assumptions. This is a prototype for the model class of the paper's running
# example, not a general LiftedCI implementation. The computation is exact if
#
#   (A1) the candidate PRV has a single logvar E (e.g. Comp(E)), and all
#        individuals of E are candidates, i.e., N = |dom(E)|;
#   (A2) every parfactor that contains an E-local PRV (one with logvar E, e.g.
#        Sal(E)) also contains the candidate PRV, and only the candidate PRV
#        occurs count-converted;
#   (A3) all other parfactors (the "shared" part) contain only parameterless
#        PRVs (e.g. Rev), which form the interface S between the individuals
#        and are grounded exactly once;
#   (A4) the query variable is parameterless.
#
# These assumptions are not checked: a parfactor over an E-local PRV without the
# candidate (e.g. one over Sal(E) alone) or a PRV with a second logvar would be
# grounded only once instead of once per individual, silently giving a wrong
# result. The ground engine (`query_do` in inference.jl) has no such restriction
# and is used to validate the lifted results in run_eval.jl.
#
# Numerics. All products are accumulated in log space.
#
# Semantics. Interventions are applied by factor surgery, exactly as in the
# ground engine: the factor whose child is an intervened variable is removed,
# the variable is fixed to its value, and the remaining product is renormalised.

@isdefined(ve_query) || include(string(@__DIR__, "/inference.jl"))

const REP = 1   # constant used to instantiate the representative individual

"""
	rep_message(cand, gadget, treated, aval) -> WFactor

Message a single representative of the candidate logvar sends to the rest of the
model: ground the candidate's `gadget` (all parfactors mentioning `cand` other than
count-converted ones) for one representative individual, apply `do(cand = aval)`
(surgery + fix) when `treated`, and eliminate the representative's other (E-local)
variables. If not `treated`, the message still depends on the value of `cand`.
"""
function rep_message(cand::String, gadget::Vector{Parfactor}, treated::Bool, aval)::WFactor
	candrv::GRV = (cand, (REP,))
	working = WFactor[]
	for pf in gadget
		# Under do(cand=aval) the factor defining cand (its child) is removed.
		if treated && pf.child != 0
			childvar::GRV = _scope(pf, REP)[pf.child]
			childvar == candrv && continue
		end
		push!(working, (_scope(pf, REP), copy(pf.potential)))
	end
	treated && (working = WFactor[restrict_factor(wf, candrv, aval) for wf in working])
	# Eliminate every other E-local variable (those carrying the representative constant).
	elim = GRV[]
	for wf in working, v in wf[1]
		(v[2] == (REP,) && v != candrv && !(v in elim)) && push!(elim, v)
	end
	for v in elim
		involved = WFactor[wf for wf in working if v in wf[1]]
		working = WFactor[wf for wf in working if !(v in wf[1])]
		push!(working, sumout(multiply(involved), v))
	end
	return multiply(working)   # scope ⊆ shared interface (∪ {cand} if not treated)
end

# Ground a parfactor's scope for a single representative constant.
_scope(pf::Parfactor, c::Int)::Vector{GRV} =
	GRV[(p.name, isparameterless(p) ? () : (c,)) for p in pf.prvs]

"""
	value_histogram(actions, avals) -> Vector{Int}

Value histogram `(n_v)_{v ∈ V}` of an action set given as a map from candidate
individual to its assigned value; `avals` fixes the order of the values `V`.
"""
function value_histogram(actions::AbstractDict, avals::AbstractVector)::Vector{Int}
	h = zeros(Int, length(avals))
	for v in values(actions)
		j = findfirst(==(v), avals)
		j === nothing && error("action value $v is not among the action values $avals")
		h[j] += 1
	end
	return h
end

"""
	lifted_ci(pcfg, cand, actions, query, qval, N) -> Float64

Lifted computation of `P(query = qval | do(actions))`, where `actions` maps
candidate individuals (constants of the candidate logvar, `N` in total) to the
value their grounding of `cand` is set to. The individuals are grouped by their
assigned value, so only the value histogram enters the computation, which is
valid because the candidate individuals are exchangeable (Theorem "Search-Space
Collapse"). Requires assumptions (A1)--(A4) from the top of this file, i.e., the
candidate's groundings interact only through shared parameterless variables.
"""
function lifted_ci(pcfg::PCFG, cand::String, actions::AbstractDict, query::String,
				   qval, N::Int)::Float64
	avals = unique(collect(values(actions)))
	return lifted_ci_hist(pcfg, cand, avals, value_histogram(actions, avals), query, qval, N)
end

"""
	lifted_ci_hist(pcfg, cand, avals, h, query, qval, N) -> Float64

Lifted computation of `P(query = qval | do(.))` when `h[j]` of the `N` groundings of
`cand` are set to `avals[j]` and the remaining `N - sum(h)` are untreated.
Requires assumptions (A1)--(A4) from the top of this file.
"""
function lifted_ci_hist(pcfg::PCFG, cand::String, avals::AbstractVector,
						h::AbstractVector{<:Integer}, query::String, qval, N::Int)::Float64
	@assert length(h) == length(avals) && all(>=(0), h) && sum(h) <= N
	rng = rangeof(pcfg)
	candrv::GRV = (cand, (REP,))
	vals = rng[cand]
	mentions(pf) = any(p -> p.name == cand, pf.prvs)
	gadget  = Parfactor[pf for pf in pcfg.parfactors if mentions(pf) && !pf.counted]
	counted = Parfactor[pf for pf in pcfg.parfactors if mentions(pf) && pf.counted]
	shared  = Parfactor[pf for pf in pcfg.parfactors if !mentions(pf)]

	# One representative per group: a treated one per value, plus an untreated one.
	msgs = WFactor[rep_message(cand, gadget, true, a) for a in avals]
	untreated = rep_message(cand, gadget, false, nothing)
	base = multiply(WFactor[(_scope(pf, REP), pf.potential) for pf in shared])
	cscopes = [GRV[(p.name, ()) for p in pf.prvs[2:end]] for pf in counted]

	# Histogram contributed by the treated individuals, in the order of range(cand).
	fixed = zeros(Int, length(vals))
	for (a, n) in zip(avals, h)
		fixed[findfirst(==(a), vals)] += n
	end
	rest = N - sum(h)
	logfact = cumsum(vcat(0.0, log.(1:rest)))          # logfact[k + 1] = log(k!)
	hists = isempty(counted) ? Vector{Int}[] : histograms(rest, length(vals))

	interface = setdiff(union(GRV[], base[1], (m[1] for m in msgs)..., untreated[1], cscopes...), [candrv])
	logweight = Dict{Tuple, Float64}()
	for combo in Iterators.product((rng[v[1]] for v in interface)...)
		assign = Dict{GRV, Any}(zip(interface, combo))
		value(f::WFactor, a) = get(f[2], Tuple(a[v] for v in f[1]), 0.0)
		lw = log(value(base, assign))
		for (m, n) in zip(msgs, h)
			lw += _xlogy(n, value(m, assign))
		end
		u = [value(untreated, merge(assign, Dict{GRV, Any}(candrv => l))) for l in vals]
		if isempty(counted)
			lw += _xlogy(rest, sum(u))
		else
			skeys = [Tuple(assign[v] for v in sc) for sc in cscopes]
			lw += _logsumexp([
				logfact[rest + 1] +
				sum(_xlogy(e[l], u[l]) - logfact[e[l] + 1] for l in eachindex(vals)) +
				sum(log(get(pf.potential, (Tuple(e .+ fixed), key...), 0.0))
					for (pf, key) in zip(counted, skeys))
				for e in hists])
		end
		logweight[combo] = lw
	end

	# Normalise and marginalise to the query.
	qi = findfirst(==((query, ())), interface)
	total = _logsumexp(collect(values(logweight)))
	return sum(exp(lw - total) for (combo, lw) in logweight if combo[qi] == qval; init = 0.0)
end

_xlogy(n::Integer, y::Real) = n == 0 ? 0.0 : n * log(y)

function _logsumexp(xs::Vector{Float64})::Float64
	top = maximum(xs)
	return isinf(top) ? top : top + log(sum(exp(x - top) for x in xs))
end

"""
	lifted_ci_pd(pcfg, cand, actions, query, qval, N) -> Vector{Float64}

Partially directed variant: for an undirected edge (`child = 0`) between the
candidate and a shared variable, the effect of `do(actions)` is not unique.
Following Luttermann et al., we enumerate the orientations of the undirected
candidate edges and return the *set* of resulting values (one per orientation).
Assumes that every undirected candidate parfactor has exactly two arguments, the
candidate and one other PRV (see `_other`), and that every combination of
orientations yields an acyclic model (true for the employee model, where only the
Comp--Rev edge is undirected). An undirected parfactor must not be count-converted,
as an orientation towards the candidate needs one factor per individual. Requires assumptions (A1)--(A4) as `lifted_ci`.
"""
function lifted_ci_pd(pcfg::PCFG, cand::String, actions::AbstractDict, query::String,
					  qval, N::Int)::Vector{Float64}
	undirected = findall(pf -> pf.child == 0 && any(p -> p.name == cand, pf.prvs),
						  pcfg.parfactors)
	isempty(undirected) && return [lifted_ci(pcfg, cand, actions, query, qval, N)]
	effects = Float64[]
	# Orient each undirected candidate edge either towards the candidate or away.
	for towards_cand in Iterators.product(fill((true, false), length(undirected))...)
		pfs = copy(pcfg.parfactors)
		for (j, i) in enumerate(undirected)
			pf = pfs[i]
			ci = findfirst(p -> p.name == cand, pf.prvs)
			pfs[i] = Parfactor(pf.prvs, pf.potential, towards_cand[j] ? ci : _other(pf, ci))
		end
		oriented = PCFG(pcfg.prvs, pfs, pcfg.logvars)
		push!(effects, lifted_ci(oriented, cand, actions, query, qval, N))
	end
	return unique(effects)
end

# Index of the (single) non-candidate PRV in a two-argument link parfactor.
_other(pf::Parfactor, ci::Int)::Int = ci == 1 ? 2 : 1
